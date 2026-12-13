// Common-subexpression elimination.
//
// Within an EntryDef body, this pass walks every Sequential block and:
//
//   1. Computes a stable hash for every pure Expr.
//   2. Whenever the same expression appears twice (or more) and is large
//      enough to be worth lifting, hoists the first occurrence into a
//      `Declare` and replaces both with `Var(temp)`.
//
// Conservative scoping: we only CSE within the same `Sequential` block.
// Hoisting across `If` branches needs a dominance analysis we don't have
// yet, and hoisting out of loops is correctness-sensitive.
//
// Expressions on the LHS of an l-value write are treated as opaque (we
// don't dive into LExpr indices or fields for CSE). Side-effecting
// statements between two occurrences are a barrier — if any happens
// in between, the second occurrence is left alone.

import type { Expr, Module, Stmt, Type, Var } from "../ir/index.js";
import { isPure } from "./analysis.js";
import { mapExprChildren as _mapExprChildren, mapStmtChildren } from "./transform.js";

const MIN_NODES_FOR_CSE = 3;

export function cse(module: Module): Module {
  // Storage buffers the module writes: a read of one is not a value either
  // (`a[i] = x; … a[i]` must load again).
  const buffers = new Set<string>();
  for (const v of module.values) if (v.kind === "StorageBuffer") buffers.add(v.name);
  const written = new Set<string>();
  const scan = (n: unknown): void => {
    if (Array.isArray(n)) { for (const c of n) scan(c); return; }
    if (n === null || typeof n !== "object") return;
    const o = n as { kind?: unknown; var?: { name?: unknown } };
    if (o.kind === "LVar" && typeof o.var?.name === "string" && buffers.has(o.var.name)) written.add(o.var.name);
    for (const k of Object.keys(o)) if (k !== "span" && k !== "type") scan((o as Record<string, unknown>)[k]);
  };
  if (buffers.size > 0) for (const v of module.values) if (v.kind === "Function" || v.kind === "Entry") scan(v);
  writtenStorage = written;
  try {
    const values = module.values.map((v) => {
      if (v.kind === "Function") return { ...v, body: cseStmt(v.body) };
      if (v.kind === "Entry") return { ...v, entry: { ...v.entry, body: cseStmt(v.entry.body) } };
      return v;
    });
    return { ...module, values };
  } finally { writtenStorage = NONE; }
}

const NONE: ReadonlySet<string> = new Set();
/** The storage buffers written by the module `cse` is working on. */
let writtenStorage: ReadonlySet<string> = NONE;

/**
 * Counter scope for `_cseN` temp names. Held in module-private state
 * during a single `cseStmt` call so that nested Sequential / Isolated
 * blocks within the same function body produce non-colliding names.
 *
 * Without this, a function whose body contains two same-level
 * Sequentials would emit two independent `_cse0..N` runs, and the
 * WGSL parser rejects the resulting redeclarations.
 */
let cseCounter = 0;

export function cseStmt(s: Stmt): Stmt {
  // Reset the counter at the top of every function-body call. Recursive
  // calls within (via `liftBlock`) share the same counter so nested
  // Sequentials don't collide.
  cseCounter = 0;
  // A body may already have locals named like the temps (a module that
  // was compiled, written out and read back): those names are skipped.
  declared = new Set();
  const collect = (n: unknown): void => {
    if (Array.isArray(n)) { for (const c of n) collect(c); return; }
    if (n === null || typeof n !== "object") return;
    const o = n as { kind?: unknown; var?: { name?: unknown } };
    if (o.kind === "Declare" && typeof o.var?.name === "string" && o.var.name.startsWith("_cse")) declared.add(o.var.name);
    for (const k of Object.keys(o)) if (k !== "span" && k !== "type") collect((o as Record<string, unknown>)[k]);
  };
  collect(s);
  return cseStmtInner(s);
}

let declared = new Set<string>();
function freshName(): string {
  let name = `_cse${cseCounter++}`;
  while (declared.has(name)) name = `_cse${cseCounter++}`;
  return name;
}

function cseStmtInner(s: Stmt): Stmt {
  switch (s.kind) {
    case "Sequential":
    case "Isolated": {
      const lifted = liftBlock(s.body);
      return { ...s, body: lifted };
    }
    default:
      return mapStmtChildren(s, { stmt: cseStmtInner });
  }
}

function liftBlock(body: readonly Stmt[]): readonly Stmt[] {
  // First, recurse into every child statement.
  const recursed = body.map(cseStmtInner);

  // Pass 1: count occurrences of each pure expression.
  const counts = new Map<string, { expr: Expr; count: number }>();
  const seen = (e: Expr): void => {
    if (!isPure(e)) return;
    // A read of a mutable variable is not a value: the variable may be
    // written between (or, in a loop, around) the occurrences, so lifting
    // it to the first use would read a stale value.
    if (readsMutable(e)) return;
    if (sizeOf(e) < MIN_NODES_FOR_CSE) return;
    const k = hash(e);
    const prev = counts.get(k);
    if (prev) prev.count++;
    else counts.set(k, { expr: e, count: 1 });
  };
  for (const st of recursed) walkExprs(st, seen);

  // Candidates with count > 1.
  const candidates = [...counts.values()].filter((c) => c.count > 1);
  if (candidates.length === 0) return recursed;

  // Allocate _cse temps and remember the original (un-replaced)
  // expression for each.
  const allocated = new Map<string, Var>();
  const origExprByKey = new Map<string, Expr>();
  for (const c of candidates) {
    const k = hash(c.expr);
    const tmp: Var = {
      name: freshName(),
      type: c.expr.type,
      mutable: false,
    };
    allocated.set(k, tmp);
    origExprByKey.set(k, c.expr);
  }

  // Find the first statement (by index) that references each
  // candidate. The Declare must be inserted at this index — earlier
  // would put the temp's init expression before its own inputs are
  // declared (since the subexpression may reference local lets/consts
  // declared earlier in the block).
  const firstUseIndex = new Map<string, number>();
  for (let i = 0; i < recursed.length; i++) {
    const st = recursed[i]!;
    walkExprs(st, (e) => {
      const k = hashIfPure(e);
      if (k && allocated.has(k) && !firstUseIndex.has(k)) {
        firstUseIndex.set(k, i);
      }
    });
  }

  // Replace occurrences across all statements.
  const replaced: Stmt[] = recursed.map((st) => replaceInStmt(st, allocated));

  // Build the new body by inserting Declare(_cse, init) at the first
  // use position of each candidate. Order: primarily by first-use
  // index, secondarily by expression size (smaller first) so a CSE
  // candidate that's a subexpression of another is declared first.
  const insertions = new Map<number, Stmt[]>();
  const ordered = [...allocated.entries()].sort((a, b) => {
    const ia = firstUseIndex.get(a[0]) ?? 0;
    const ib = firstUseIndex.get(b[0]) ?? 0;
    if (ia !== ib) return ia - ib;
    const sa = sizeOf(origExprByKey.get(a[0])!);
    const sb = sizeOf(origExprByKey.get(b[0])!);
    return sa - sb;
  });
  for (const [k, tmp] of ordered) {
    const idx = firstUseIndex.get(k) ?? 0;
    const origExpr = origExprByKey.get(k)!;
    // The init of the _cse temp should itself have nested CSE temps
    // substituted, in case `b` is a CSE candidate that references
    // another CSE candidate `a` (a must be declared first; the
    // ordering above ensures it).
    const initWithReplacements = replaceExprWith(origExpr, allocated);
    const decl: Stmt = {
      kind: "Declare", var: tmp,
      init: { kind: "Expr", value: initWithReplacements },
    };
    const arr = insertions.get(idx) ?? [];
    arr.push(decl);
    insertions.set(idx, arr);
  }

  const out: Stmt[] = [];
  for (let i = 0; i < replaced.length; i++) {
    const inserts = insertions.get(i);
    if (inserts) for (const d of inserts) out.push(d);
    out.push(replaced[i]!);
  }
  return out;
}

function readsMutable(e: Expr): boolean {
  let found = false;
  const walk = (x: Expr): void => {
    if (found) return;
    if (x.kind === "Var" && x.var.mutable) { found = true; return; }
    if (x.kind === "ReadInput" && writtenStorage.has(x.name)) { found = true; return; }
    _mapExprChildren(x, (c) => { walk(c); return c; });
  };
  walk(e);
  return found;
}

function replaceExprWith(e: Expr, allocated: Map<string, Var>): Expr {
  const fn = (x: Expr): Expr => {
    const k = hashIfPure(x);
    if (k) {
      const tmp = allocated.get(k);
      if (tmp) return { kind: "Var", var: tmp, type: tmp.type };
    }
    return _mapExprChildren(x, fn);
  };
  // Don't replace the outermost expression itself with its temp —
  // that'd be `let _cse0 = _cse0;`. Skip the top, recurse into kids.
  return _mapExprChildren(e, fn);
}

function replaceInStmt(s: Stmt, allocated: Map<string, Var>): Stmt {
  // Walk Exprs only (skip lvalue subtrees other than via mapStmtChildren).
  const replaceExpr = (e: Expr): Expr => {
    const k = hashIfPure(e);
    if (k) {
      const tmp = allocated.get(k);
      if (tmp) return { kind: "Var", var: tmp, type: tmp.type };
    }
    // Recurse into children.
    return mapExprChildrenLocal(e, replaceExpr);
  };
  return mapStmtChildren(s, { expr: replaceExpr });
}

function mapExprChildrenLocal(e: Expr, fn: (c: Expr) => Expr): Expr {
  return _mapExprChildren(e, fn);
}

// ─────────────────────────────────────────────────────────────────────
// Hashing — stable across runs, doesn't dedupe via reference identity
// ─────────────────────────────────────────────────────────────────────

function hashIfPure(e: Expr): string | undefined {
  return isPure(e) && !readsMutable(e) ? hash(e) : undefined;
}

/**
 * Structural hash: a canonical string. Two Exprs produce the same hash
 * iff they have the same shape, the same literal values, and the same
 * Var identities (we use Var reference equality for vars, encoded via
 * a per-walk table; passes call `hash` from one root so consistent).
 *
 * Memoised by Expr identity within a single CSE pass. Without this,
 * each call recursively `canonical()`-walks the entire subtree and
 * JSON.stringifies it — every binary-op commutative sort then
 * re-stringifies the children — giving an O(N²) per-pass cost on a
 * deep IR. With memoisation we revisit each Expr once: a few-hundred-
 * node fragment-shader compile drops from seconds to milliseconds.
 *
 * The cache is keyed on Expr OBJECT identity. CSE never mutates Expr
 * nodes in place (every pass returns fresh trees), so a stale entry is
 * impossible within the pass.
 */
const hashCache: WeakMap<Expr, string> = new WeakMap();
function hash(e: Expr): string {
  const cached = hashCache.get(e);
  if (cached !== undefined) return cached;
  const h = JSON.stringify(canonical(e));
  hashCache.set(e, h);
  return h;
}

function canonical(e: Expr): unknown {
  // Strip `span`; keep `type` (so V3f swizzle differs from f32 swizzle)
  // and `kind`. Vars are hashed by name + type — passes that rename use
  // fresh Var objects, so two distinct-but-equal-named locals would
  // collide here. Acceptable: scope is a Sequential block.
  switch (e.kind) {
    case "Var":
      return ["Var", e.var.name, typeId(e.var.type)];
    case "Const":
      return ["Const", e.value];
    case "ReadInput":
      return ["ReadInput", e.scope, e.name, e.index ? canonical(e.index) : null];
    case "Call":
      return ["Call", e.fn.id, e.args.map(canonical)];
    case "CallIntrinsic":
      return ["CallIntrinsic", e.op.name, e.args.map(canonical)];
    case "VecSwizzle":
      return ["VecSwizzle", canonical(e.value), e.comps.join("")];
    case "MatrixElement":
      return ["MatrixElement", canonical(e.matrix), canonical(e.row), canonical(e.col)];
    case "MatrixRow":
      return ["MatrixRow", canonical(e.matrix), canonical(e.row)];
    case "MatrixCol":
      return ["MatrixCol", canonical(e.matrix), canonical(e.col)];
    case "NewVector":
      return ["NewVector", e.components.map(canonical)];
    case "NewStruct":
      return ["NewStruct", e.fields.map(canonical)];
    case "NewArray":
      return ["NewArray", e.elements.map(canonical)];
    case "Bitcast":
      return ["Bitcast", canonical(e.value)];
    case "NewMatrix":
      return ["NewMatrix", e.elements.map(canonical)];
    case "MatrixFromRows":
      return ["MatrixFromRows", e.rows.map(canonical)];
    case "MatrixFromCols":
      return ["MatrixFromCols", e.cols.map(canonical)];
    case "Field":
      return ["Field", canonical(e.target), e.name];
    case "Item":
      return ["Item", canonical(e.target), canonical(e.index)];
    case "VecItem":
      return ["VecItem", canonical(e.value), canonical(e.index)];
    case "Conditional":
      return ["Conditional", canonical(e.cond), canonical(e.ifTrue), canonical(e.ifFalse)];
    case "Neg":
    case "Not":
    case "BitNot":
    case "Transpose":
    case "Inverse":
    case "Determinant":
    case "Length":
    case "VecAny":
    case "VecAll":
    case "ConvertMatrix":
    case "Convert":
      return [e.kind, canonical(e.value), typeId(e.type)];
    case "Add":
    case "Sub":
    case "Mul":
    case "Div":
    case "Mod":
    case "MulMatMat":
    case "MulMatVec":
    case "MulVecMat":
    case "Dot":
    case "Cross":
    case "And":
    case "Or":
    case "BitAnd":
    case "BitOr":
    case "BitXor":
    case "ShiftLeft":
    case "ShiftRight":
    case "Eq":
    case "Neq":
    case "Lt":
    case "Le":
    case "Gt":
    case "Ge":
    case "VecLt":
    case "VecLe":
    case "VecGt":
    case "VecGe":
    case "VecEq":
    case "VecNeq": {
      // Binary nodes — for commutative ops we sort the operand canonicals
      // so `a+b` and `b+a` hash the same.
      const lhs = canonical(e.lhs), rhs = canonical(e.rhs);
      if (isCommutative(e.kind)) {
        const [l, r] = stringify(lhs) < stringify(rhs) ? [lhs, rhs] : [rhs, lhs];
        return [e.kind, l, r];
      }
      return [e.kind, lhs, rhs];
    }
    case "DebugPrintf":
      return ["DebugPrintf", canonical(e.format), e.args.map(canonical)];
  }
}

function isCommutative(k: Expr["kind"]): boolean {
  return k === "Add" || k === "Mul" || k === "And" || k === "Or" ||
    k === "BitAnd" || k === "BitOr" || k === "BitXor" ||
    k === "Eq" || k === "Neq" ||
    k === "VecEq" || k === "VecNeq" || k === "Dot";
}

function typeId(t: Type): string {
  switch (t.kind) {
    case "Void": return "void";
    case "Bool": return "bool";
    case "Int": return t.signed ? "i32" : "u32";
    case "Float": return "f32";
    case "Vector": return `vec${t.dim}<${typeId(t.element)}>`;
    case "Matrix": return `mat${t.cols}x${t.rows}<${typeId(t.element)}>`;
    case "Array": return `array<${typeId(t.element)},${t.length}>`;
    case "Struct": return `struct:${t.name}`;
    case "Sampler": return `sampler:${t.target}:${t.sampled.kind}:${t.comparison}`;
    case "Texture": return `texture:${t.target}:${t.sampled.kind}:${t.arrayed}:${t.multisampled}`;
    case "StorageTexture": return `texture_storage:${t.target}:${t.format}:${t.access}:${t.arrayed}`;
    case "AtomicI32": return "atomic<i32>";
    case "AtomicU32": return "atomic<u32>";
    case "Intrinsic": return `intrinsic:${t.name}`;
  }
}

function stringify(x: unknown): string {
  return JSON.stringify(x);
}

function sizeOf(e: Expr): number {
  let n = 1;
  switch (e.kind) {
    case "Var":
    case "Const":
      return 1;
    case "ReadInput":
      return 1 + (e.index ? sizeOf(e.index) : 0);
    case "Call":
    case "CallIntrinsic":
      return 1 + e.args.reduce((a, b) => a + sizeOf(b), 0);
    case "Conditional":
      return 1 + sizeOf(e.cond) + sizeOf(e.ifTrue) + sizeOf(e.ifFalse);
    default: {
      // Generic recursion — count child Exprs.
      let total = n;
      _mapExprChildren(e, (c) => { total += sizeOf(c); return c; });
      return total;
    }
  }
}

function walkExprs(s: Stmt, fn: (e: Expr) => void): void {
  // Visit each Expr in the immediate Stmt, not into nested Stmt children
  // (we recurse into children separately via cseStmt at higher level).
  switch (s.kind) {
    case "Expression":
      visitExprDeep(s.value, fn);
      return;
    case "Declare":
      if (s.init?.kind === "Expr") visitExprDeep(s.init.value, fn);
      else if (s.init) for (const v of s.init.values) visitExprDeep(v, fn);
      return;
    case "Write":
      visitExprDeep(s.value, fn);
      return;
    case "WriteOutput":
      if (s.index) visitExprDeep(s.index, fn);
      if (s.value.kind === "Expr") visitExprDeep(s.value.value, fn);
      else for (const v of s.value.values) visitExprDeep(v, fn);
      return;
    case "If":
      visitExprDeep(s.cond, fn);
      return;
    case "ReturnValue":
      visitExprDeep(s.value, fn);
      return;
    case "While":
    case "DoWhile":
      visitExprDeep(s.cond, fn);
      return;
    case "Switch":
      visitExprDeep(s.value, fn);
      return;
    case "For":
      visitExprDeep(s.cond, fn);
      return;
    default:
      return;
  }
}

function visitExprDeep(e: Expr, fn: (e: Expr) => void): void {
  fn(e);
  _mapExprChildren(e, (c) => { visitExprDeep(c, fn); return c; });
}
