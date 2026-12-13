// A compute shader as a draw of points, for targets without a compute
// stage (GLSL ES 3.00).
//
// One vertex is one invocation: the body of the compute entry runs in the
// vertex stage, and what it writes decides where the point lands. The host
// keeps a storage buffer as a texture of 32-bit words, `2^widthLog2` texels
// a row (see the GLSL emitter), and a storage texture is a texture anyway:
// "write word w" is "put a point on texel w". The fragment stage only
// hands the value on.
//
// The module is rewritten once for every place it writes (a SITE:
// `buffer[i]… = v` or `textureStore(t, p, v)`): the site hands its address
// and value to the end of the vertex entry, the other sites are dropped.
// One dispatch is one draw a site, `points × runs` instances of as many
// vertices as there are invocations:
//
//   - A site writes `points` words (a vec3 three, a struct all of its
//     members'): instance j writes word j.
//   - A site inside a loop runs many times an invocation: instance k keeps
//     the k-th run. How often it may run (`runs`) is taken from the loops
//     around it (`for (let i = a; i < b; i += c)` with a, b, c from
//     constants and uniforms) or from `maxLoopWrites`.
//
// What the shader reads:
//
//   - Every load from a storage buffer becomes loads of words (WGSL's
//     layout of the element type), so the buffers of the result are arrays
//     of u32 and read-only.
//   - Reads see the state BEFORE the dispatch (the host binds a copy of
//     what is also written). What the invocation ITSELF wrote to a buffer
//     is seen: where a read of a buffer may follow a write to it, the
//     writes are kept in a log of words (module variables) and every load
//     of that buffer looks there first. Storage textures are not logged.
//   - What another invocation writes in the same dispatch is never seen
//     (in WGSL that is a data race).
//
// DEFERRED buffers. A write inside a function other than the entry is not
// a site of its own (a function is called from many places, any number of
// times). A buffer written so is drawn in two steps instead, and so are
// all its writes:
//
//   - the LOG pass: a fragment kernel over scratch textures. A fragment
//     is (invocation, page); it runs the body, which keeps every write to
//     the buffer in the log, and puts out the page's entries in its
//     colour outputs (`deferredLayout`): pairs of outputs, four addresses
//     and their four words. Where the host keeps the buffer four words a
//     texel, an entry is a TEXEL: the log merges the words written to one,
//     a header word is `texel << 4 | mask of the words written`, and an
//     output holds the texel's four words.
//   - the SCATTER pass (`scatter()`, the same module for every shader): a
//     point an entry, put on the texel its address names.
//
// The host says how many words an invocation may write to such a buffer
// (`deferredWrites`). Nothing is copied for it: the log pass reads the
// buffer itself, the scatter pass only the scratch textures.
//
// Not possible: atomics; `textureStore` in functions other than the entry.

import type {
  EntryDef, EntryParameter, Expr, FunctionRef, FunctionSignature, Module, Stmt, Type, TypeDef,
  ValueDef, Var,
} from "../ir/index.js";
import { Tbool, Tf32, Ti32, Tu32, Tvoid, Vec } from "../ir/index.js";
import { lookupIntrinsic } from "../frontend/intrinsics.js";

/* eslint-disable @typescript-eslint/no-explicit-any */
type Node = any;

export interface ComputePointsOptions {
  /** log2 of the width of the textures the host keeps storage buffers in. */
  readonly widthLog2: number;
  /**
   * The most times a site inside a loop runs an invocation, where that
   * cannot be told from the loops' bounds.
   */
  readonly maxLoopWrites?: number;
  /**
   * The most log entries an invocation writes to a buffer that is written
   * inside functions other than the entry (a deferred buffer, see above):
   * words, or texels where the host keeps the buffer four words a texel.
   * One number for all, or one a buffer; 0: this pipeline's dispatches
   * never write that buffer (it is not drawn).
   */
  readonly deferredWrites?: number | Readonly<Record<string, number>>;
  /** Name used in messages. */
  readonly label?: string;
}

export interface ComputePointSite {
  /** The storage buffer or storage texture written. */
  readonly target: string;
  readonly kind: "buffer" | "texture";
  /** Texture sites: the storage texture's format. */
  readonly format?: string;
  /** Points an invocation draws for one run of the site. */
  readonly points: number;
  /** Its writes are kept in the log (the invocation may read them back). */
  readonly logged: boolean;
  /**
   * All the writes to a deferred buffer: `module` is its log pass (a
   * triangle, the fragment stage is the kernel), `ComputePoints.scatter` puts
   * the log into the buffer. `runs`: the words an invocation may write.
   */
  readonly deferred?: boolean;
  /** How often the site may run an invocation, given the uniforms' values. */
  runs(uniform: (name: string) => unknown): number;
}

export interface ComputePoints {
  readonly sites: readonly ComputePointSite[];
  readonly workgroupSize: readonly [number, number, number];
  /** Storage buffers whose writes are logged. */
  readonly logged: readonly string[];
  /**
   * The module that draws site `site`: a vertex entry (`COMPUTE_POINTS.vertex`,
   * no attributes) and a fragment entry with one output. `logWords`: how
   * many words the log of a buffer holds (the words one invocation may
   * write to it).
   */
  module(site: number, logWords: number, layout?: DeferredTarget): Module;
  /**
   * The scatter pass of a deferred site, of a buffer with one word a texel:
   * vertex `4 * f + c` is word c of fragment f of one pair of the log
   * pass's outputs (`COMPUTE_POINTS.scatterAddr`, `.scatterVal`, textures of
   * the same size). `_cs_tgt`: xy the size of the buffer's texture.
   *
   * With `layout.wide` (four words a texel): vertex f, instance e is entry e
   * of fragment f; all the log pass's outputs are bound (`_cs_h<i>` the
   * headers, `_cs_v<i>` the values). `_cs_tgt.w`: 4 = the draw keeps the
   * entries whose four words were all written (drawn with all components
   * written); 0..3 = it keeps, of the others, those that wrote that
   * component (drawn with only that one written).
   */
  scatter(layout?: DeferredTarget): Module;
}

/** The colour outputs a log pass has, and whether its buffer has four words a texel. */
export interface DeferredTarget { readonly attachments: number; readonly wide: boolean }

/** How a log pass uses its outputs: `headers` of addresses, then `values`; `entries` a fragment. */
export function deferredLayout(t: DeferredTarget): { headers: number; values: number; entries: number } {
  if (!t.wide) { const pairs = Math.max(1, Math.floor(t.attachments / 2)); return { headers: pairs, values: pairs, entries: 4 * pairs }; }
  const headers = t.attachments > 5 ? 2 : 1;
  const values = Math.max(1, Math.min(t.attachments - headers, 4 * headers));
  return { headers, values, entries: values };
}

/** Names the host needs: the uniforms it fills in, the entries. */
export const COMPUTE_POINTS = {
  /** uniform vec4<u32>: xyz = invocations along x, y, z (workgroups × workgroup size). */
  dims: "_cs_dims",
  /**
   * uniform vec4<u32>: xy = size in texels of the texture drawn into. A log
   * pass: z = pages (fragments) an invocation. A scatter pass: see `scatter`.
   */
  target: "_cs_tgt",
  scatterAddr: "_cs_sa",
  scatterVal: "_cs_sv",
  block: "CsParams",
  vertex: "_cs_vs",
  fragment: "_cs_fs",
} as const;

// ───────────────────────────── IR helpers ─────────────────────────────

const Tv2i = Vec(Ti32, 2), Tv3u = Vec(Tu32, 3), Tv4u = Vec(Tu32, 4), Tv4f = Vec(Tf32, 4);

const ci = (v: number): Expr => ({ kind: "Const", value: { kind: "Int", signed: true, value: v }, type: Ti32 });
const cu = (v: number): Expr => ({ kind: "Const", value: { kind: "Int", signed: false, value: v }, type: Tu32 });
const cf = (v: number): Expr => ({ kind: "Const", value: { kind: "Float", value: v }, type: Tf32 });
const cb = (v: boolean): Expr => ({ kind: "Const", value: { kind: "Bool", value: v }, type: Tbool });
const rd = (v: Var): Expr => ({ kind: "Var", var: v, type: v.type });
const set = (v: Var, value: Expr): Stmt => ({ kind: "Write", target: { kind: "LVar", var: v, type: v.type }, value });
const let_ = (v: Var, value: Expr): Stmt => ({ kind: "Declare", var: v, init: { kind: "Expr", value } });
const seq = (...body: Stmt[]): Stmt => ({ kind: "Sequential", body });
const bin = (kind: "Add" | "Sub" | "Mul" | "Div" | "Mod", lhs: Expr, rhs: Expr, type: Type = lhs.type): Expr => ({ kind, lhs, rhs, type });
const cmp = (kind: "Eq" | "Lt" | "Ge", lhs: Expr, rhs: Expr): Expr => ({ kind, lhs, rhs, type: Tbool });
const and = (lhs: Expr, rhs: Expr): Expr => ({ kind: "And", lhs, rhs, type: Tbool });
const isInt = (t: Type, signed: boolean): boolean => t.kind === "Int" && t.signed === signed;
const conv = (e: Expr, type: Type): Expr =>
  e.type.kind === type.kind && (type.kind !== "Int" || isInt(e.type, type.signed)) ? e : { kind: "Convert", value: e, type };
const comp = (e: Expr, i: number): Expr =>
  ({ kind: "VecSwizzle", value: e, comps: [(["x", "y", "z", "w"] as const)[i]!], type: (e.type as Extract<Type, { kind: "Vector" }>).element });
const mvar = (name: string, type: Type): Var => ({ name, type, mutable: true });
const zero = (t: Type): Expr => {
  if (t.kind === "Vector") return { kind: "NewVector", components: [zero(t.element)], type: t };
  if (t.kind === "Float") return cf(0);
  return t.kind === "Int" && !t.signed ? cu(0) : ci(0);
};

// ────────────────────────── storage layout (WGSL) ──────────────────────────

const roundUp = (n: number, a: number): number => Math.ceil(n / a) * a;

/** WGSL's alignment and size of a type in a storage buffer. */
function storageLayout(t: Type): { align: number; size: number } {
  switch (t.kind) {
    case "Int": case "Float": return { align: 4, size: 4 };
    case "Vector": return t.dim === 2 ? { align: 8, size: 8 } : t.dim === 3 ? { align: 16, size: 12 } : { align: 16, size: 16 };
    case "Matrix": {
      const col = storageLayout(Vec(t.element, t.rows));
      return { align: col.align, size: t.cols * roundUp(col.size, col.align) };
    }
    case "Array": {
      if (t.length === "runtime") throw new Error("a runtime-sized array inside a storage buffer element");
      const e = storageLayout(t.element);
      return { align: e.align, size: t.length * roundUp(e.size, e.align) };
    }
    case "Struct": {
      let off = 0, align = 4;
      for (const f of t.fields) {
        const l = storageLayout(f.type);
        off = roundUp(off, l.align) + l.size;
        align = Math.max(align, l.align);
      }
      return { align, size: roundUp(off, align) };
    }
    default: throw new Error(`a value of kind '${t.kind}' cannot be in a storage buffer`);
  }
}
/** Words from one element of type `t` to the next. */
const strideOf = (t: Type): number => { const l = storageLayout(t); return roundUp(l.size, l.align) / 4; };

/** Word offset of member `name` of a struct. */
function fieldOffset(t: Extract<Type, { kind: "Struct" }>, name: string): { off: number; type: Type } | undefined {
  let o = 0;
  for (const f of t.fields) {
    const l = storageLayout(f.type);
    o = roundUp(o, l.align);
    if (f.name === name) return { off: o / 4, type: f.type };
    o += l.size;
  }
  return undefined;
}

// A matrix in the IR is the transpose of what the target sees (see
// reverseMatrixOps, which runs after this): the target's column c — what
// is in memory — is `MatrixRow(m, c)` here, and a matrix from the target's
// columns is `MatrixFromRows`.
const memoryColumn = (m: Expr, c: number): Expr => {
  const t = m.type as Extract<Type, { kind: "Matrix" }>;
  return { kind: "MatrixRow", matrix: m, row: ci(c), type: Vec(t.element, t.rows) };
};

/** One word of a value: its offset in words, and the expression that picks its bits out of the value. */
interface Word { readonly off: number; readonly bits: (value: Expr) => Expr }

/** The words of a value of type `t`. */
function wordsOf(t: Type, off = 0, pick: (v: Expr) => Expr = (v) => v, out: Word[] = []): Word[] {
  switch (t.kind) {
    case "Int": case "Float":
      out.push({ off, bits: (v) => { const s = pick(v); return isInt(t, false) ? s : { kind: "Bitcast", value: s, type: Tu32 }; } });
      break;
    case "Vector":
      for (let i = 0; i < t.dim; i++) wordsOf(t.element, off + i, (v) => comp(pick(v), i), out);
      break;
    case "Matrix": {
      const stride = strideOf(Vec(t.element, t.rows));
      for (let c = 0; c < t.cols; c++) wordsOf(Vec(t.element, t.rows), off + stride * c, (v) => memoryColumn(pick(v), c), out);
      break;
    }
    case "Array": {
      if (t.length === "runtime") throw new Error("a runtime-sized array inside a storage buffer element");
      const stride = strideOf(t.element);
      for (let i = 0; i < t.length; i++) wordsOf(t.element, off + stride * i, (v) => ({ kind: "Item", target: pick(v), index: ci(i), type: t.element }), out);
      break;
    }
    case "Struct":
      for (const f of t.fields) {
        const o = fieldOffset(t, f.name)!;
        wordsOf(f.type, off + o.off, (v) => ({ kind: "Field", target: pick(v), name: f.name, type: f.type }), out);
      }
      break;
    default: throw new Error(`a value of kind '${t.kind}' cannot be written to a storage buffer`);
  }
  return out;
}

/** A value of type `t` from the words at `base` (a u32 expression), each loaded by `word`. */
function loadValue(t: Type, base: Expr, word: (w: Expr) => Expr, off = 0): Expr {
  const at = (o: number): Expr => o === 0 ? base : bin("Add", base, cu(o));
  switch (t.kind) {
    case "Int": case "Float": {
      const w = word(at(off));
      return isInt(t, false) ? w : { kind: "Bitcast", value: w, type: t };
    }
    case "Vector":
      return { kind: "NewVector", components: Array.from({ length: t.dim }, (_, i) => loadValue(t.element, base, word, off + i)), type: t };
    case "Matrix": {
      const col = Vec(t.element, t.rows), stride = strideOf(col);
      return { kind: "MatrixFromRows", rows: Array.from({ length: t.cols }, (_, c) => loadValue(col, base, word, off + stride * c)), type: t };
    }
    case "Array": {
      if (t.length === "runtime") throw new Error("a runtime-sized array inside a storage buffer element");
      const stride = strideOf(t.element);
      return { kind: "NewArray", elements: Array.from({ length: t.length }, (_, i) => loadValue(t.element, base, word, off + stride * i)), type: t };
    }
    case "Struct":
      return { kind: "NewStruct", fields: t.fields.map((f) => loadValue(f.type, base, word, off + fieldOffset(t, f.name)!.off)), type: t };
    default: throw new Error(`a value of kind '${t.kind}' cannot be read from a storage buffer`);
  }
}

// ───────────────────────────── traversal ─────────────────────────────

const LOOPS = new Set(["For", "While", "DoWhile", "Loop"]);

interface Rewriter {
  /** Before a node's children: a node returned here stands for the whole subtree. */
  pre(n: Node, loops: readonly Node[], again: (n: Node) => Node): Node | undefined;
  /** After its children were rewritten. `loops`: the loops around it (as the module has them), outermost first. */
  post(n: Node, loops: readonly Node[]): Node;
}

function rewrite(n: Node, r: Rewriter, loops: readonly Node[] = []): Node {
  if (Array.isArray(n)) return n.map((c) => rewrite(c, r, loops));
  if (n === null || typeof n !== "object") return n;
  const isNode = typeof n.kind === "string";
  if (isNode) {
    const done = r.pre(n, loops, (c) => rewrite(c, r, loops));
    if (done !== undefined) return done;
  }
  const inner = isNode && LOOPS.has(n.kind) ? [...loops, n] : loops;
  const out: Record<string, unknown> = {};
  for (const k of Object.keys(n)) out[k] = k === "span" || k === "type" || k === "var" || k === "op" || k === "fn" ? n[k] : rewrite(n[k], r, inner);
  return isNode ? r.post(out, loops) : out;
}

function visit(n: Node, f: (n: Node) => void): void {
  if (Array.isArray(n)) { for (const c of n) visit(c, f); return; }
  if (n === null || typeof n !== "object") return;
  if (typeof n.kind === "string") f(n);
  for (const k of Object.keys(n)) if (k !== "span" && k !== "type") visit(n[k], f);
}

// ───────────────────────────── loop bounds ─────────────────────────────

type Uniforms = (name: string) => unknown;

/**
 * How often a loop runs, as a function of the uniforms: for
 * `for (let i = a; i < b; i += c)` whose a, b, c are made of constants,
 * uniforms and the entry's constants (`consts`). undefined: not such a loop.
 */
function tripCount(loop: Node, consts: ReadonlyMap<string, Node>): ((u: Uniforms) => number | undefined) | undefined {
  if (loop.kind !== "For") return undefined;
  const init = loop.init, cond = loop.cond, step = loop.step;
  if (init?.kind !== "Declare" || init.init?.kind !== "Expr") return undefined;
  const i = init.var.name as string;
  const isI = (e: Node): boolean => e?.kind === "Var" && e.var.name === i;
  if (!["Lt", "Le", "Gt", "Ge"].includes(cond?.kind) || !isI(cond.lhs)) return undefined;
  let c: Node, sign = 1;
  if (step?.kind === "Increment" || step?.kind === "Decrement") {
    if (step.target.kind !== "LVar" || step.target.var.name !== i) return undefined;
    c = ci(1); sign = step.kind === "Increment" ? 1 : -1;
  } else if (step?.kind === "Write" && step.target.kind === "LVar" && step.target.var.name === i
    && (step.value.kind === "Add" || step.value.kind === "Sub") && isI(step.value.lhs)) {
    c = step.value.rhs; sign = step.value.kind === "Add" ? 1 : -1;
  } else return undefined;
  // the body must leave the counter alone
  let touched = false;
  visit(loop.body, (n) => { if (n.kind === "LVar" && n.var.name === i) touched = true; });
  if (touched) return undefined;

  const num = (e: Node, u: Uniforms, depth = 0): number | undefined => {
    if (e === undefined || depth > 32) return undefined;
    const two = (a: Node, b: Node, g: (a: number, b: number) => number): number | undefined => {
      const x = num(a, u, depth + 1), y = num(b, u, depth + 1);
      return x === undefined || y === undefined ? undefined : g(x, y);
    };
    const int = e.type?.kind === "Int";
    switch (e.kind) {
      case "Const": return typeof e.value?.value === "number" ? e.value.value : undefined;
      case "Var": return e.var.mutable === false && consts.has(e.var.name) ? num(consts.get(e.var.name), u, depth + 1) : undefined;
      case "ReadInput": { const v = e.scope === "Uniform" ? u(e.name) : undefined; return typeof v === "number" ? v : undefined; }
      case "Convert": { const v = num(e.value, u, depth + 1); return v === undefined ? undefined : int ? Math.trunc(v) : v; }
      case "Neg": { const v = num(e.value, u, depth + 1); return v === undefined ? undefined : -v; }
      case "Add": return two(e.lhs, e.rhs, (a, b) => a + b);
      case "Sub": return two(e.lhs, e.rhs, (a, b) => a - b);
      case "Mul": return two(e.lhs, e.rhs, (a, b) => a * b);
      case "Div": return two(e.lhs, e.rhs, (a, b) => int ? Math.trunc(a / b) : a / b);
      case "CallIntrinsic": {
        const g = e.op?.name === "min" ? Math.min : e.op?.name === "max" ? Math.max : undefined;
        return g === undefined || e.args.length !== 2 ? undefined : two(e.args[0], e.args[1], g);
      }
      default: return undefined;
    }
  };
  return (u) => {
    const a = num(init.init.value, u), b = num(cond.rhs, u), s0 = num(c, u);
    if (a === undefined || b === undefined || s0 === undefined || !(s0 > 0)) return undefined;
    const up = sign > 0;
    if (up !== (cond.kind === "Lt" || cond.kind === "Le")) return undefined;
    const d = up ? b - a : a - b;
    const n = cond.kind === "Lt" || cond.kind === "Gt" ? Math.ceil(d / s0) : Math.floor(d / s0) + 1;
    return Number.isFinite(n) ? Math.max(0, n) : undefined;
  };
}

// ───────────────────────────── the pass ─────────────────────────────

interface Site {
  readonly target: string;
  readonly kind: "buffer" | "texture";
  /** Type of the value written. */
  readonly type: Type;
  readonly loops: readonly Node[];
  /** Buffer sites: the words written (offsets from the place the write names). */
  readonly words: readonly Word[];
}

/** A place in a storage buffer that a write names. Offsets and strides are in words. */
interface Place {
  readonly name: string;
  readonly index: Expr;
  readonly stride: number;
  readonly type: Type;
  readonly off: number;
  readonly dyn: readonly { index: Expr; stride: number }[];
  readonly words: readonly Word[];
}

const sampledOf = (format: string): Type =>
  /uint$/.test(format) ? Tu32 : /sint$/.test(format) ? Ti32 : Tf32;

export function computeAsPoints(module: Module, opts: ComputePointsOptions): ComputePoints {
  const name = opts.label ?? "compute";
  const values = module.values;
  const buffers = new Map<string, Extract<ValueDef, { kind: "StorageBuffer" }>>();
  const stexs = new Map<string, Extract<ValueDef, { kind: "Sampler" }>>();
  for (const v of values) {
    if (v.kind === "StorageBuffer") buffers.set(v.name, v);
    else if (v.kind === "Sampler" && v.type.kind === "StorageTexture") stexs.set(v.name, v);
  }
  const elementOf = (buffer: string): Type => {
    const l = buffers.get(buffer)!.layout;
    if (l.kind !== "Array") throw new Error(`${name}: storage buffer "${buffer}" is not an array`);
    return l.element;
  };
  const entryDef = values.find((v) => v.kind === "Entry" && v.entry.stage === "compute") as Extract<ValueDef, { kind: "Entry" }> | undefined;
  if (entryDef === undefined) throw new Error(`${name}: no compute entry`);
  const entry = entryDef.entry;
  const wgd = entry.decorations.find((d) => d.kind === "WorkgroupSize") as { x: number; y?: number; z?: number } | undefined;
  const wg: [number, number, number] = [wgd?.x ?? 1, wgd?.y ?? 1, wgd?.z ?? 1];

  // module variables every variant has
  const builtins: Record<string, Var> = {
    global_invocation_id: mvar("_cs_gid", Tv3u),
    local_invocation_id: mvar("_cs_lid", Tv3u),
    workgroup_id: mvar("_cs_wid", Tv3u),
    num_workgroups: mvar("_cs_nwg", Tv3u),
    local_invocation_index: mvar("_cs_lidx", Tu32),
  };
  const vOn = mvar("_cs_on", Tbool), vN = mvar("_cs_n", Ti32), vK = mvar("_cs_k", Ti32);
  const logVars = (b: string, cap: number): { at: Var; val: Var; n: Var } => ({
    at: mvar(`_cs_lw_${b}`, { kind: "Array", element: Tu32, length: cap }),
    val: mvar(`_cs_lv_${b}`, { kind: "Array", element: Tu32, length: cap }),
    n: mvar(`_cs_ln_${b}`, Ti32),
  });
  const Twords: Type = { kind: "Array", element: Tu32, length: "runtime" };
  const loadRef = (b: string): FunctionRef => {
    const signature: FunctionSignature = { name: `_cs_load_${b}`, returnType: Tu32, parameters: [{ name: "w", type: Tu32, modifier: "in" }] };
    return { id: signature.name, signature, pure: false };
  };
  const putRef = (b: string): FunctionRef => {
    const signature: FunctionSignature = { name: `_cs_put_${b}`, returnType: Tvoid, parameters: [{ name: "w", type: Tu32, modifier: "in" }, { name: "bits", type: Tu32, modifier: "in" }] };
    return { id: signature.name, signature, pure: false };
  };
  const logRef = (i: number, type: Type): FunctionRef => {
    const signature: FunctionSignature = {
      name: `_cs_log${i}`, returnType: Tvoid,
      parameters: [{ name: "at", type: Ti32, modifier: "in" }, { name: "v", type, modifier: "in" }],
    };
    return { id: signature.name, signature, pure: false };
  };

  // A write's place.
  const constOf = (e: Node): number | undefined => e.kind === "Const" && typeof e.value?.value === "number" ? e.value.value : undefined;
  const placeOf = (t: Node): Place | undefined => {
    // a buffer that is one value (a struct, not an array): the whole of it
    if (t.kind === "LVar" && buffers.has(t.var.name)) {
      const l = buffers.get(t.var.name)!.layout;
      if (l.kind === "Array") return undefined;
      return { name: t.var.name, index: ci(0), stride: 0, type: l, off: 0, dyn: [], words: wordsOf(l) };
    }
    if (t.kind === "LItem" && t.target.kind === "LVar" && buffers.has(t.target.var.name) && buffers.get(t.target.var.name)!.layout.kind === "Array") {
      const elem = elementOf(t.target.var.name);
      return { name: t.target.var.name, index: t.index, stride: strideOf(elem), type: elem, off: 0, dyn: [], words: wordsOf(elem) };
    }
    const inner = t.kind === "LField" || t.kind === "LItem" || t.kind === "LSwizzle" ? placeOf(t.target) : undefined;
    if (inner === undefined) return undefined;
    const it = inner.type;
    const refuse = (): never => { throw new Error(`${name}: this write into storage buffer "${inner.name}" cannot be drawn`); };
    const at = (type: Type, off: number): Place => ({ ...inner, type, off: inner.off + off, words: wordsOf(type) });
    if (t.kind === "LField" && it.kind === "Struct") {
      const f = fieldOffset(it, t.name);
      return f === undefined ? refuse() : at(f.type, f.off);
    }
    if (t.kind === "LSwizzle" || t.kind === "LField") {
      if (it.kind !== "Vector") return refuse();
      const comps = (t.kind === "LField" ? [...(t.name as string)] : t.comps as string[]).map((c) => Math.max("xyzw".indexOf(c), "rgba".indexOf(c)));
      if (comps.some((c) => c < 0)) return refuse();
      const single = comps.length === 1;
      const scalar = wordsOf(it.element)[0]!;
      return {
        ...inner, type: single ? it.element : Vec(it.element, comps.length as 2 | 3 | 4),
        words: comps.map((c, j) => ({ off: c, bits: (v: Expr) => scalar.bits(single ? v : comp(v, j)) })),
      };
    }
    // an item: of an array, a column of a matrix, a component of a vector
    const elem: Type = it.kind === "Array" ? it.element : it.kind === "Matrix" ? Vec(it.element, it.rows) : it.kind === "Vector" ? it.element : refuse();
    const stride = it.kind === "Vector" ? 1 : strideOf(elem);
    const c = constOf(t.index);
    if (c !== undefined) return at(elem, c * stride);
    return { ...inner, type: elem, words: wordsOf(elem), dyn: [...inner.dyn, { index: t.index, stride }] };
  };

  // A load's place: `buf[i]`, or a member or an array item of one. `again` rewrites what is inside an index.
  const loadPlace = (e: Node, again: (n: Node) => Node): { name: string; base: Expr; type: Type } | undefined => {
    if (e.kind === "ReadInput" && e.scope === "Uniform" && buffers.has(e.name)) {
      const l = buffers.get(e.name)!.layout;
      return l.kind === "Array" ? undefined : { name: e.name, base: cu(0), type: l };
    }
    if (e.kind === "Item") {
      const t = e.target;
      if (t.kind === "ReadInput" && t.scope === "Uniform" && buffers.has(t.name) && buffers.get(t.name)!.layout.kind === "Array") {
        const elem = elementOf(t.name);
        return { name: t.name, base: bin("Mul", conv(again(e.index), Tu32), cu(strideOf(elem)), Tu32), type: elem };
      }
      const inner = loadPlace(t, again);
      if (inner === undefined || inner.type.kind !== "Array") return undefined;
      const elem = inner.type.element;
      return { name: inner.name, base: bin("Add", inner.base, bin("Mul", conv(again(e.index), Tu32), cu(strideOf(elem)), Tu32)), type: elem };
    }
    if (e.kind === "Field") {
      const inner = loadPlace(e.target, again);
      if (inner === undefined || inner.type.kind !== "Struct") return undefined;
      const f = fieldOffset(inner.type, e.name);
      if (f === undefined) return undefined;
      return { name: inner.name, base: f.off === 0 ? inner.base : bin("Add", inner.base, cu(f.off)), type: f.type };
    }
    return undefined;
  };
  const rootBuffer = (e: Node): string | undefined => {
    for (let x = e; x !== undefined; x = x.target) {
      if (x.kind === "ReadInput") return x.scope === "Uniform" && buffers.has(x.name) ? x.name : undefined;
      if (x.kind !== "Item" && x.kind !== "Field") return undefined;
    }
    return undefined;
  };

  // every write, in the order `lower` meets them (the entry's first)
  const sites: Site[] = [];
  let entryWrites = 0;
  // buffers a read of which may follow a write of the same invocation
  const logged = new Set<string>();
  const writtenIn = (loop: Node, buffer: string): boolean => {
    let w = false;
    visit(loop, (n) => { if (n.kind === "LVar" && n.var.name === buffer) w = true; });
    return w;
  };

  /** The entry's body and the other functions, with site `k` kept (k = -1: none; that run finds the sites). */
  const lower = (k: number): { body: Stmt; others: ValueDef[]; site: Site | undefined; usedBuffers: Set<string>; usedTextures: Set<string>; usedBuiltins: Set<string> } => {
    let next = 0;
    const writtenSoFar = new Set<string>();
    const usedBuffers = new Set<string>(), usedTextures = new Set<string>(), usedBuiltins = new Set<string>();
    const word = (b: string) => (w: Expr): Expr => {
      usedBuffers.add(b);
      return logged.has(b)
        ? { kind: "Call", fn: loadRef(b), args: [w], type: Tu32 }
        : { kind: "Item", target: { kind: "ReadInput", scope: "Uniform", name: b, type: Twords }, index: w, type: Tu32 };
    };
    const emit = (loops: readonly Node[], value: Expr, at: Expr, site: Site): Stmt => {
      const s = seq(set(mvar("_cs_val", site.type), value), set(mvar("_cs_at", at.type), at), set(vOn, cb(true)));
      if (loops.length === 0) return s;
      // in a loop: this instance keeps the _cs_k-th run of the site
      return seq({ kind: "If", cond: cmp("Eq", rd(vN), rd(vK)), then: s }, set(vN, bin("Add", rd(vN), ci(1))));
    };
    const r: Rewriter = {
      pre(n, loops, again) {
        const whole = n.kind === "ReadInput" && n.scope === "Uniform" && buffers.has(n.name) && buffers.get(n.name)!.layout.kind !== "Array";
        if (n.kind !== "Item" && n.kind !== "Field" && !whole) return undefined;
        const b = rootBuffer(n);
        if (b === undefined) return undefined;
        const place = loadPlace(n, again);
        if (place === undefined) return undefined; // (an item of a loaded vector or matrix: its target is the place)
        if (k === -1 && (writtenSoFar.has(b) || (loops.length > 0 && writtenIn(loops[0], b)))) logged.add(b);
        return loadValue(place.type, place.base, word(b));
      },
      post(n, loops) {
        switch (n.kind) {
          case "ReadInput": {
            if (n.scope !== "Builtin") return n;
            const b = builtins[n.name as string];
            if (b === undefined) throw new Error(`${name}: builtin "${n.name}" is not available`);
            usedBuiltins.add(n.name);
            return rd(b);
          }
          case "Write": {
            const place = placeOf(n.target);
            if (place === undefined) return n;
            const i = next++;
            writtenSoFar.add(place.name);
            const site: Site = { target: place.name, kind: "buffer", type: place.type, loops, words: place.words };
            if (k === -1) sites.push(site);
            const log = logged.has(place.name);
            if (i !== k && !log) return { kind: "Nop" };
            // the word the place starts at; -1 for an index below zero
            const index = conv(place.index, Ti32);
            let addr: Expr = bin("Add", bin("Mul", index, ci(place.stride)), ci(place.off));
            for (const d of place.dyn) addr = bin("Add", addr, bin("Mul", conv(d.index, Ti32), ci(d.stride)));
            const at: Expr = { kind: "Conditional", cond: cmp("Lt", index, ci(0)), ifTrue: ci(-1), ifFalse: addr, type: Ti32 };
            // (both are taken before anything is logged: the value may read what it overwrites)
            const v: Var = { name: `_cs_v${i}`, type: place.type, mutable: false }, a: Var = { name: `_cs_a${i}`, type: Ti32, mutable: false };
            const body: Stmt[] = [let_(v, n.value), let_(a, at)];
            if (i === k) body.push(emit(loops, rd(v), rd(a), site));
            if (log) body.push({ kind: "Expression", value: { kind: "Call", fn: logRef(i, place.type), args: [rd(a), rd(v)], type: Tvoid } });
            return seq(...body);
          }
          case "Expression": {
            const c = n.value;
            if (c.kind !== "CallIntrinsic" || c.op.name !== "textureStore") return n;
            const tex = c.args[0];
            if (c.args.length !== 3 || c.args[1].type.kind !== "Vector" || c.args[1].type.dim !== 2) {
              throw new Error(`${name}: only 2D storage textures can be written ("${tex.name}")`);
            }
            const i = next++;
            const site: Site = { target: tex.name, kind: "texture", type: c.args[2].type, loops, words: [] };
            if (k === -1) sites.push(site);
            if (i !== k) return { kind: "Nop" };
            return emit(loops, c.args[2], conv2i(c.args[1]), site);
          }
          case "CallIntrinsic": {
            if (n.op.atomic === true || /^atomic/.test(n.op.name)) throw new Error(`${name}: atomics cannot be drawn`);
            const a0 = n.args[0];
            if (n.op.name !== "textureLoad" || a0?.type?.kind !== "StorageTexture") return n;
            usedTextures.add(a0.name);
            const type: Type = { kind: "Sampler", target: "2D", sampled: sampledOf(a0.type.format) as never, comparison: false };
            return { ...n, op: lookupIntrinsic("texelFetch")!, args: [{ ...a0, type }, n.args[1], ci(0)] };
          }
          default:
            return n;
        }
      },
    };
    const body = rewrite(entry.body, r) as Stmt;
    const inEntry = next;
    const others = values.filter((v) => v.kind === "Function" || v.kind === "Constant").map((v) => rewrite(v, r) as ValueDef);
    if (k === -1) entryWrites = inEntry;
    visit([body, others], (n) => {
      if (n.kind === "LVar" && buffers.has(n.var.name)) throw new Error(`${name}: this use of storage buffer "${n.var.name}" cannot be drawn`);
    });
    // The size of a storage texture: of the one drawn into, the size the host
    // gives; of another, that of the texture it is read as.
    const site = k >= 0 ? sites[k]! : undefined;
    const sized = (n: Node): Node => rewrite(n, { pre: () => undefined, post: (c) => {
      const a0 = c.kind === "CallIntrinsic" && c.op.name === "textureDimensions" ? c.args[0] : undefined;
      if (a0?.type?.kind !== "StorageTexture") return c;
      if (site?.kind === "texture" && site.target === a0.name) {
        return { kind: "VecSwizzle", value: { kind: "ReadInput", scope: "Uniform", name: COMPUTE_POINTS.target, type: Tv4u }, comps: ["x", "y"], type: c.type };
      }
      usedTextures.add(a0.name);
      const type: Type = { kind: "Sampler", target: "2D", sampled: sampledOf(a0.type.format) as never, comparison: false };
      return { kind: "Convert", value: { kind: "CallIntrinsic", op: lookupIntrinsic("textureSize")!, args: [{ ...a0, type }], type: Tv2i }, type: c.type };
    } });
    return { body: sized(body) as Stmt, others: others.map((v) => sized(v) as ValueDef), site, usedBuffers, usedTextures, usedBuiltins };
  };
  const conv2i = (e: Expr): Expr => e.type.kind === "Vector" && isInt(e.type.element, true) ? e : { kind: "Convert", value: e, type: Tv2i };
  lower(-1);
  // buffers written inside other functions: deferred, all their writes logged
  const deferred = new Set<string>();
  sites.forEach((s, i) => {
    if (i < entryWrites) return;
    if (s.kind === "texture") throw new Error(`${name}: textureStore inside functions other than the entry cannot be drawn ("${s.target}")`);
    deferred.add(s.target);
  });
  const limitOf = (b: string): number => {
    const d = opts.deferredWrites;
    const n = typeof d === "number" ? d : d?.[b];
    if (n === undefined) throw new Error(`${name}: storage buffer "${b}" is written inside a function other than the entry; pass deferredWrites (the log entries an invocation may write to it)`);
    return n;
  };
  for (const b of deferred) limitOf(b);
  for (const b of deferred) logged.add(b);
  // what the host draws: a write each, and each deferred buffer once
  const drawn: ({ write: number } | { buffer: string })[] = [];
  sites.forEach((s, i) => { if (!deferred.has(s.target)) drawn.push({ write: i }); });
  for (const b of deferred) if (limitOf(b) > 0) drawn.push({ buffer: b });

  // the entry's constants, for the loops' bounds (a name declared twice is left out)
  const consts = new Map<string, Node>();
  const twice = new Set<string>();
  visit(entry.body, (n) => {
    if (n.kind !== "Declare") return;
    if (consts.has(n.var.name) || twice.has(n.var.name)) { consts.delete(n.var.name); twice.add(n.var.name); return; }
    if (n.var.mutable === false && n.init?.kind === "Expr") consts.set(n.var.name, n.init.value);
  });
  const runsOf = (site: Site): ((u: Uniforms) => number) => {
    if (site.loops.length === 0) return () => 1;
    const trips = site.loops.map((l) => tripCount(l, consts));
    const product = (u: Uniforms): number | undefined => {
      let n = 1;
      for (const t of trips) { const c = t?.(u); if (c === undefined) return undefined; n *= c; }
      return n;
    };
    const why = `${name}: how often the write to "${site.target}" runs in its loop cannot be told from constants and uniforms; pass maxLoopWrites`;
    if (opts.maxLoopWrites === undefined && product(() => 1) === undefined) throw new Error(why);
    return (u) => {
      const n = product(u) ?? opts.maxLoopWrites;
      if (n === undefined) throw new Error(why);
      return n;
    };
  };

  const shift = opts.widthLog2, mask = ((1 << shift) - 1) >>> 0;

  const build = (which: number, cap: number, target: DeferredTarget = { attachments: 2, wide: false }): Module => {
    const lay = deferredLayout(target);
    const what = drawn[which]!;
    const k = "write" in what ? what.write : -2;
    const { body, others, site, usedBuffers, usedTextures, usedBuiltins } = lower(k);
    // (a log pass has no site of its own: a stand-in, never drawn)
    const s: Site = site ?? { target: (what as { buffer: string }).buffer, kind: "buffer", type: Tu32, loops: [], words: [] };
    const points = s.kind === "buffer" ? s.words.length : 1;
    const sampled = s.kind === "texture" ? sampledOf((stexs.get(s.target)!.type as { format: string }).format) : Tu32;
    const Tout = Vec(sampled, 4);
    const vVal = mvar("_cs_val", s.type), vAt = mvar("_cs_at", s.kind === "buffer" ? Ti32 : Tv2i);

    const out: ValueDef[] = [];
    out.push({ kind: "Uniform", uniforms: [
      { name: COMPUTE_POINTS.dims, type: Tv4u, buffer: COMPUTE_POINTS.block },
      { name: COMPUTE_POINTS.target, type: Tv4u, buffer: COMPUTE_POINTS.block },
    ] });
    for (const v of values) {
      if (v.kind === "Entry" || v.kind === "Function" || v.kind === "Constant") continue;
      if (v.kind === "StorageBuffer") {
        if (usedBuffers.has(v.name)) out.push({ ...v, layout: Twords, access: "read" });
      } else if (v.kind === "Sampler" && v.type.kind === "StorageTexture") {
        // (read as a texture; not `keep`: a kept value of sampler type is WGSL's own `sampler`, which GLSL drops)
        if (usedTextures.has(v.name)) {
          const { keep: _keep, ...plain } = v;
          out.push({ ...plain, type: { kind: "Sampler", target: "2D", sampled: sampledOf(v.type.format) as never, comparison: false } });
        }
      } else out.push(v);
    }
    const variable = (v: Var): ValueDef => ({ kind: "Variable", name: v.name, varType: v.type });
    for (const [semantic, v] of Object.entries(builtins)) if (usedBuiltins.has(semantic)) out.push(variable(v));
    out.push(variable(vVal), variable(vAt), variable(vOn), variable(vN), variable(vK));
    // (the log of a log pass's own buffer is of texels where the buffer has four words a texel)
    const wideLog = (b: string): boolean => k === -2 && target.wide && b === s.target;
    const logs = [...logged].map((b) => {
      const v = logVars(b, cap);
      if (!wideLog(b)) return { b, ...v, msk: undefined as Var | undefined };
      return { b, at: v.at, n: v.n, val: mvar(v.val.name, { kind: "Array", element: Tv4u, length: cap }), msk: mvar(`_cs_lm_${b}`, { kind: "Array", element: Tu32, length: cap }) as Var | undefined };
    });
    for (const l of logs) { out.push(variable(l.at), variable(l.val), variable(l.n)); if (l.msk !== undefined) out.push(variable(l.msk)); }
    const sh = (kind: "ShiftLeft" | "ShiftRight", lhs: Expr, rhs: Expr): Expr => ({ kind, lhs, rhs, type: Tu32 });
    const band = (lhs: Expr, rhs: Expr): Expr => ({ kind: "BitAnd", lhs, rhs, type: Tu32 });

    // loads of a logged buffer: the last write of that word, else the buffer
    for (const l of logs) {
      if (!usedBuffers.has(l.b)) continue;
      const w: Var = { name: "w", type: Tu32, mutable: false }, i = mvar("i", Ti32);
      const item = (arr: Var, ix: Expr): Expr => ({ kind: "Item", target: rd(arr), index: ix, type: Tu32 });
      if (l.msk !== undefined) {
        // of texels: the entry of the word's texel, if it wrote that word
        const c: Var = { name: "c", type: Ti32, mutable: false }, t: Var = { name: "t", type: Tu32, mutable: false };
        const hit = and(cmp("Eq", item(l.at, rd(i)), rd(t)), { kind: "Neq", lhs: band(sh("ShiftRight", item(l.msk, rd(i)), conv(rd(c), Tu32)), cu(1)), rhs: cu(0), type: Tbool });
        out.push({ kind: "Function", signature: loadRef(l.b).signature, attributes: ["no_inline"], body: seq(
          let_(t, sh("ShiftRight", rd(w), cu(2))), let_(c, conv(band(rd(w), cu(3)), Ti32)),
          {
            kind: "For", init: let_(i, bin("Sub", rd(l.n), ci(1))), cond: cmp("Ge", rd(i), ci(0)), step: set(i, bin("Sub", rd(i), ci(1))),
            body: { kind: "If", cond: hit, then: { kind: "ReturnValue", value: { kind: "VecItem", value: { kind: "Item", target: rd(l.val), index: rd(i), type: Tv4u }, index: rd(c), type: Tu32 } } },
          },
          { kind: "ReturnValue", value: { kind: "Item", target: { kind: "ReadInput", scope: "Uniform", name: l.b, type: Twords }, index: rd(w), type: Tu32 } },
        ) });
        // … and a word written: into its texel's entry, a new one if there is none
        const bits: Var = { name: "bits", type: Tu32, mutable: false }, bit: Var = { name: "bit", type: Tu32, mutable: false };
        const lv = (arr: Var, ix: Expr, type: Type): Node => ({ kind: "LItem", target: { kind: "LVar", var: arr, type: arr.type }, index: ix, type });
        const setWord = (ix: Expr): Stmt => ({ kind: "Write", target: { kind: "LItem", target: lv(l.val, ix, Tv4u), index: rd(c), type: Tu32 }, value: rd(bits) });
        out.push({ kind: "Function", attributes: ["no_inline"], signature: putRef(l.b).signature, body: seq(
          let_(t, sh("ShiftRight", rd(w), cu(2))), let_(c, conv(band(rd(w), cu(3)), Ti32)),
          let_(bit, sh("ShiftLeft", cu(1), band(rd(w), cu(3)))),
          {
            kind: "For", init: let_(i, ci(0)), cond: cmp("Lt", rd(i), rd(l.n)), step: set(i, bin("Add", rd(i), ci(1))),
            body: { kind: "If", cond: cmp("Eq", item(l.at, rd(i)), rd(t)), then: seq(
              setWord(rd(i)),
              { kind: "Write", target: lv(l.msk, rd(i), Tu32), value: { kind: "BitOr", lhs: item(l.msk, rd(i)), rhs: rd(bit), type: Tu32 } },
              { kind: "Return" },
            ) },
          },
          { kind: "If", cond: cmp("Lt", rd(l.n), ci(cap)), then: seq(
            { kind: "Write", target: lv(l.at, rd(l.n), Tu32), value: rd(t) },
            { kind: "Write", target: lv(l.val, rd(l.n), Tv4u), value: zero(Tv4u) },
            setWord(rd(l.n)),
            { kind: "Write", target: lv(l.msk, rd(l.n), Tu32), value: rd(bit) },
            set(l.n, bin("Add", rd(l.n), ci(1))),
          ) },
        ) } as ValueDef);
        continue;
      }
      out.push({ kind: "Function", signature: loadRef(l.b).signature, attributes: ["no_inline"], body: seq(
        {
          kind: "For", init: let_(i, bin("Sub", rd(l.n), ci(1))), cond: cmp("Ge", rd(i), ci(0)), step: set(i, bin("Sub", rd(i), ci(1))),
          body: { kind: "If", cond: cmp("Eq", item(l.at, rd(i)), rd(w)), then: { kind: "ReturnValue", value: item(l.val, rd(i)) } },
        },
        { kind: "ReturnValue", value: { kind: "Item", target: { kind: "ReadInput", scope: "Uniform", name: l.b, type: Twords }, index: rd(w), type: Tu32 } },
      ) });
    }
    // (ahead of the shader's functions: a deferred buffer's are called from there)
    // a logged site appends its words
    sites.forEach((st, i) => {
      if (!logged.has(st.target)) return;
      const l = logs.find((x) => x.b === st.target)!;
      const at: Var = { name: "at", type: Ti32, mutable: false }, v: Var = { name: "v", type: st.type, mutable: false };
      const put = (arr: Var, value: Expr): Stmt => ({ kind: "Write", target: { kind: "LItem", target: { kind: "LVar", var: arr, type: arr.type }, index: rd(l.n), type: Tu32 }, value });
      if (l.msk !== undefined) {
        out.push({ kind: "Function", signature: logRef(i, st.type).signature, attributes: ["no_inline"], body: {
          kind: "If", cond: cmp("Ge", rd(at), ci(0)),
          then: seq(...st.words.map((w): Stmt => ({
            kind: "Expression", value: { kind: "Call", fn: putRef(l.b), args: [conv(bin("Add", rd(at), ci(w.off)), Tu32), w.bits(rd(v))], type: Tvoid },
          }))),
        } });
        return;
      }
      out.push({ kind: "Function", signature: logRef(i, st.type).signature, attributes: ["no_inline"], body: {
        kind: "If", cond: cmp("Ge", rd(at), ci(0)),
        then: seq(...st.words.map((w): Stmt => ({
          kind: "If", cond: cmp("Lt", rd(l.n), ci(cap)),
          then: seq(put(l.at, conv(bin("Add", rd(at), ci(w.off)), Tu32)), put(l.val, w.bits(rd(v))), set(l.n, bin("Add", rd(l.n), ci(1)))),
        }))),
      } });
    });
    out.push(...others);
    const bodyRef: FunctionRef = { id: "_cs_body", signature: { name: "_cs_body", returnType: Tvoid, parameters: [] }, pure: false };
    out.push({ kind: "Function", signature: bodyRef.signature, attributes: ["no_inline"], body });

    // the vertex entry
    const inVertex: EntryParameter = { name: "_cs_vid", type: Tu32, semantic: "vertex_index", decorations: [{ kind: "Builtin", value: "vertex_index" }] };
    const inInstance: EntryParameter = { name: "_cs_iid", type: Tu32, semantic: "instance_index", decorations: [{ kind: "Builtin", value: "instance_index" }] };
    const outPosition: EntryParameter = { name: "gl_Position", type: Tv4f, semantic: "Positions", decorations: [{ kind: "Builtin", value: "position" }] };
    const varying = (): EntryParameter => ({ name: "_cs_out", type: Tout, semantic: "_cs_out", decorations: [{ kind: "Location", value: 0 }, { kind: "Interpolation", mode: "flat" }] });
    const input = (p: EntryParameter): Expr => ({ kind: "ReadInput", scope: "Input", name: p.name, type: p.type });
    const uniform = (n: string): Expr => ({ kind: "ReadInput", scope: "Uniform", name: n, type: Tv4u });
    const swz = (e: Expr, comps: ("x" | "y" | "z")[], type: Type): Expr => ({ kind: "VecSwizzle", value: e, comps, type });
    const vec3u = (...c: Expr[]): Expr => ({ kind: "NewVector", components: c, type: Tv3u });

    const id: Var = { name: "id", type: Tu32, mutable: false }, d: Var = { name: "d", type: Tv3u, mutable: false };
    const wgv: Var = { name: "wg", type: Tv3u, mutable: false }, gid: Var = { name: "gid", type: Tv3u, mutable: false };
    const lid: Var = { name: "lid", type: Tv3u, mutable: false }, inst: Var = { name: "inst", type: Ti32, mutable: false };
    const j: Var = { name: "j", type: Ti32, mutable: false };
    const pos = mvar("pos", Tv4f), val = mvar("val", Tout), p: Var = { name: "p", type: Tv2i, mutable: false };
    const tgt: Var = { name: "tgt", type: Tv2i, mutable: false };
    const dx = comp(rd(d), 0), dy = comp(rd(d), 1);
    const idOf = (first: Expr): Stmt[] => [
      let_(id, first),
      let_(d, swz(uniform(COMPUTE_POINTS.dims), ["x", "y", "z"], Tv3u)),
      let_(wgv, vec3u(cu(wg[0]), cu(wg[1]), cu(wg[2]))),
      let_(gid, vec3u(bin("Mod", rd(id), dx), bin("Mod", bin("Div", rd(id), dx), dy), bin("Div", rd(id), bin("Mul", dx, dy)))),
      let_(lid, bin("Mod", rd(gid), rd(wgv))),
    ];
    const types = (): TypeDef[] => {
      // struct types that only a buffer names
      const ts: TypeDef[] = [...module.types];
      const declare = (t: Type): void => {
        if (t.kind === "Array") declare(t.element);
        else if (t.kind === "Struct") {
          for (const f of t.fields) declare(f.type);
          if (!ts.some((x) => x.kind === "Struct" && x.name === t.name)) ts.push(t);
        }
      };
      for (const b of buffers.values()) declare(b.layout);
      return ts;
    };
    if (k === -2) {
      // The log pass: a triangle over the scratch textures; fragment (x, y) is
      // page `f % pages` of invocation `f / pages`, f = y * width + x.
      const l = logs.find((x) => x.b === s.target)!;
      const inFrag: EntryParameter = { name: "_cs_fc", type: Tv4f, semantic: "position", decorations: [{ kind: "Builtin", value: "position" }] };
      const f: Var = { name: "f", type: Tu32, mutable: false }, pages: Var = { name: "pages", type: Tu32, mutable: false };
      const first: Var = { name: "first", type: Ti32, mutable: false };
      const tgtU = uniform(COMPUTE_POINTS.target);
      const fcI = (i: number): Expr => conv(conv(comp(input(inFrag), i), Ti32), Tu32);
      const head: Stmt[] = [
        let_(pages, comp(tgtU, 2)),
        let_(f, bin("Add", bin("Mul", fcI(1), comp(tgtU, 0)), fcI(0))),
        ...idOf(bin("Div", rd(f), rd(pages))),
      ];
      if (usedBuiltins.has("global_invocation_id")) head.push(set(builtins.global_invocation_id!, rd(gid)));
      if (usedBuiltins.has("local_invocation_id")) head.push(set(builtins.local_invocation_id!, rd(lid)));
      if (usedBuiltins.has("workgroup_id")) head.push(set(builtins.workgroup_id!, bin("Div", rd(gid), rd(wgv))));
      if (usedBuiltins.has("num_workgroups")) head.push(set(builtins.num_workgroups!, bin("Div", rd(d), rd(wgv))));
      if (usedBuiltins.has("local_invocation_index")) {
        head.push(set(builtins.local_invocation_index!, bin("Add", bin("Add", comp(rd(lid), 0), bin("Mul", comp(rd(lid), 1), cu(wg[0]))), bin("Mul", comp(rd(lid), 2), cu(wg[0] * wg[1])))));
      }
      head.push(
        set(vN, ci(0)), set(vK, ci(-1)), set(vOn, cb(false)),
        ...logs.map((x) => set(x.n, ci(0))),
        { kind: "If", cond: cmp("Lt", rd(id), bin("Mul", bin("Mul", dx, dy), comp(rd(d), 2))), then: { kind: "Expression", value: { kind: "Call", fn: bodyRef, args: [], type: Tvoid } } },
        let_(first, bin("Mul", conv(bin("Mod", rd(f), rd(pages)), Ti32), ci(lay.entries))),
      );
      const outputs: EntryParameter[] = [];
      const quad = (g: (c: number) => Expr): Expr => ({ kind: "NewVector", components: [0, 1, 2, 3].map(g), type: Tv4u });
      const put = (at: number, value: Expr): void => {
        const o = `_cs_o${at}`;
        outputs.push({ name: o, type: Tv4u, semantic: o, decorations: [{ kind: "Location", value: at }] });
        head.push({ kind: "WriteOutput", name: o, value: { kind: "Expr", value } });
      };
      const entry = (n: number): Expr => bin("Add", rd(first), ci(n));
      const live = (n: number): Expr => cmp("Lt", entry(n), rd(l.n));
      const item = (arr: Var, n: number, type: Type = Tu32): Expr => ({ kind: "Item", target: rd(arr), index: entry(n), type });
      const msk = l.msk;
      if (msk !== undefined) {
        // headers (texel << 4 | mask, four an output; 0: no entry), then a texel's words an output
        for (let h = 0; h < lay.headers; h++) {
          put(h, quad((c) => 4 * h + c >= lay.entries ? cu(0) : ({
            kind: "Conditional", cond: live(4 * h + c), ifFalse: cu(0), type: Tu32,
            ifTrue: { kind: "BitOr", lhs: sh("ShiftLeft", item(l.at, 4 * h + c), cu(4)), rhs: item(msk, 4 * h + c), type: Tu32 },
          })));
        }
        for (let v = 0; v < lay.values; v++) {
          put(lay.headers + v, { kind: "Conditional", cond: live(v), ifTrue: item(l.val, v, Tv4u), ifFalse: zero(Tv4u), type: Tv4u });
        }
      } else {
        for (let i = 0; i < lay.headers; i++) {
          put(2 * i, quad((c) => ({ kind: "Conditional", cond: live(4 * i + c), ifTrue: item(l.at, 4 * i + c), ifFalse: cu(0xffffffff), type: Tu32 })));
          put(2 * i + 1, quad((c) => ({ kind: "Conditional", cond: live(4 * i + c), ifTrue: item(l.val, 4 * i + c), ifFalse: cu(0), type: Tu32 })));
        }
      }
      const corner = (n: number): Expr => ({ kind: "Conditional", cond: cmp("Eq", input(inVertex), cu(n)), ifTrue: cf(3), ifFalse: cf(-1), type: Tf32 });
      const tri: EntryDef = {
        name: COMPUTE_POINTS.vertex, stage: "vertex", inputs: [inVertex], outputs: [outPosition], arguments: [], returnType: Tvoid, decorations: [],
        body: { kind: "WriteOutput", name: outPosition.name, value: { kind: "Expr", value: { kind: "NewVector", components: [corner(1), corner(2), cf(0), cf(1)], type: Tv4f } } },
      };
      const kernel: EntryDef = {
        name: COMPUTE_POINTS.fragment, stage: "fragment", inputs: [inFrag], arguments: [], returnType: Tvoid, decorations: [],
        outputs, body: seq(...head),
      };
      out.push({ kind: "Entry", entry: tri }, { kind: "Entry", entry: kernel });
      return { ...module, types: types(), values: out };
    }
    const head: Stmt[] = idOf(input(inVertex));
    if (usedBuiltins.has("global_invocation_id")) head.push(set(builtins.global_invocation_id!, rd(gid)));
    if (usedBuiltins.has("local_invocation_id")) head.push(set(builtins.local_invocation_id!, rd(lid)));
    if (usedBuiltins.has("workgroup_id")) head.push(set(builtins.workgroup_id!, bin("Div", rd(gid), rd(wgv))));
    if (usedBuiltins.has("num_workgroups")) head.push(set(builtins.num_workgroups!, bin("Div", rd(d), rd(wgv))));
    if (usedBuiltins.has("local_invocation_index")) {
      head.push(set(builtins.local_invocation_index!, bin("Add", bin("Add", comp(rd(lid), 0), bin("Mul", comp(rd(lid), 1), cu(wg[0]))), bin("Mul", comp(rd(lid), 2), cu(wg[0] * wg[1])))));
    }
    head.push(
      let_(inst, conv(input(inInstance), Ti32)),
      let_(j, bin("Mod", rd(inst), ci(points))),
      set(vK, bin("Div", rd(inst), ci(points))),
      set(vN, ci(0)), set(vOn, cb(false)),
      ...logs.map((l) => set(l.n, ci(0))),
      { kind: "Expression", value: { kind: "Call", fn: bodyRef, args: [], type: Tvoid } },
      { kind: "Declare", var: pos, init: { kind: "Expr", value: { kind: "NewVector", components: [cf(2), cf(2), cf(2), cf(1)], type: Tv4f } } },
      { kind: "Declare", var: val, init: { kind: "Expr", value: zero(Tout) } },
      let_(tgt, { kind: "Convert", value: { kind: "VecSwizzle", value: uniform(COMPUTE_POINTS.target), comps: ["x", "y"], type: Vec(Tu32, 2) }, type: Tv2i }),
    );
    // where the point goes and what it carries
    const px = comp(rd(p), 0), py = comp(rd(p), 1);
    const inside = and(and(cmp("Ge", px, ci(0)), cmp("Ge", py, ci(0))), and(cmp("Lt", px, comp(rd(tgt), 0)), cmp("Lt", py, comp(rd(tgt), 1))));
    const ndc = (c: Expr, size: Expr): Expr => bin("Sub", bin("Mul", bin("Div", bin("Add", conv(c, Tf32), cf(0.5)), conv(size, Tf32)), cf(2)), cf(1));
    const place = (value: Expr): Stmt => ({ kind: "If", cond: inside, then: seq(
      set(pos, { kind: "NewVector", components: [ndc(px, comp(rd(tgt), 0)), { kind: "Neg", value: ndc(py, comp(rd(tgt), 1)), type: Tf32 }, cf(0), cf(1)], type: Tv4f }),
      set(val, value),
    ) });
    let tail: Stmt;
    if (s.kind === "buffer") {
      const off = mvar("off", Ti32), bits = mvar("bits", Tu32), w: Var = { name: "w", type: Tu32, mutable: false };
      tail = { kind: "If", cond: and(rd(vOn), cmp("Ge", rd(vAt), ci(0))), then: seq(
        { kind: "Declare", var: off, init: { kind: "Expr", value: ci(0) } },
        { kind: "Declare", var: bits, init: { kind: "Expr", value: cu(0) } },
        ...s.words.map((wd, n): Stmt => ({ kind: "If", cond: cmp("Eq", rd(j), ci(n)), then: seq(set(off, ci(wd.off)), set(bits, wd.bits(rd(vVal)))) })),
        let_(w, conv(bin("Add", rd(vAt), rd(off)), Tu32)),
        let_(p, { kind: "NewVector", type: Tv2i, components: [
          conv({ kind: "BitAnd", lhs: rd(w), rhs: cu(mask), type: Tu32 }, Ti32),
          conv({ kind: "ShiftRight", lhs: rd(w), rhs: cu(shift), type: Tu32 }, Ti32),
        ] }),
        place({ kind: "NewVector", components: [rd(bits)], type: Tout }),
      ) };
    } else {
      tail = { kind: "If", cond: rd(vOn), then: seq(let_(p, rd(vAt)), place(rd(vVal))) };
    }
    const vs: EntryDef = {
      name: COMPUTE_POINTS.vertex, stage: "vertex", inputs: [inVertex, inInstance], outputs: [outPosition, varying()], arguments: [],
      returnType: Tvoid, decorations: [],
      body: seq(...head, tail,
        { kind: "WriteOutput", name: outPosition.name, value: { kind: "Expr", value: rd(pos) } },
        { kind: "WriteOutput", name: "_cs_out", value: { kind: "Expr", value: rd(val) } }),
    };
    const fsIn = varying();
    const fs: EntryDef = {
      name: COMPUTE_POINTS.fragment, stage: "fragment", inputs: [fsIn], arguments: [], returnType: Tvoid, decorations: [],
      outputs: [{ name: "_cs_color", type: Tout, semantic: "_cs_color", decorations: [{ kind: "Location", value: 0 }] }],
      body: { kind: "WriteOutput", name: "_cs_color", value: { kind: "Expr", value: input(fsIn) } },
    };
    out.push({ kind: "Entry", entry: vs }, { kind: "Entry", entry: fs });

    return { ...module, types: types(), values: out };
  };

  const scatter = (target: DeferredTarget = { attachments: 2, wide: false }): Module => {
    const Tsmp: Type = { kind: "Sampler", target: "2D", sampled: Tu32 as never, comparison: false };
    const smp = (n: string): Expr => ({ kind: "ReadInput", scope: "Uniform", name: n, type: Tsmp });
    if (target.wide) return scatterWide(deferredLayout(target), Tsmp, smp);
    const inVertex: EntryParameter = { name: "_cs_vid", type: Tu32, semantic: "vertex_index", decorations: [{ kind: "Builtin", value: "vertex_index" }] };
    const outPosition: EntryParameter = { name: "gl_Position", type: Tv4f, semantic: "Positions", decorations: [{ kind: "Builtin", value: "position" }] };
    const varying = (): EntryParameter => ({ name: "_cs_out", type: Tv4u, semantic: "_cs_out", decorations: [{ kind: "Location", value: 0 }, { kind: "Interpolation", mode: "flat" }] });
    const input = (q: EntryParameter): Expr => ({ kind: "ReadInput", scope: "Input", name: q.name, type: q.type });
    const tgtU: Expr = { kind: "ReadInput", scope: "Uniform", name: COMPUTE_POINTS.target, type: Tv4u };
    const f: Var = { name: "f", type: Tu32, mutable: false }, c: Var = { name: "c", type: Ti32, mutable: false };
    const ws: Var = { name: "ws", type: Tu32, mutable: false }, at: Var = { name: "at", type: Tv2i, mutable: false };
    const w: Var = { name: "w", type: Tu32, mutable: false }, bits: Var = { name: "bits", type: Tu32, mutable: false };
    const t: Var = { name: "t", type: Tu32, mutable: false }, p: Var = { name: "p", type: Tv2i, mutable: false };
    const tgt: Var = { name: "tgt", type: Tv2i, mutable: false };
    const pos = mvar("pos", Tv4f), val = mvar("val", Tv4u);
    const fetch = (n: string): Expr => ({
      kind: "VecItem", index: rd(c), type: Tu32,
      value: { kind: "CallIntrinsic", op: lookupIntrinsic("texelFetch")!, args: [smp(n), rd(at), ci(0)], type: Tv4u },
    });
    const wide = cmp("Eq", comp(tgtU, 2), cu(4));
    const px = comp(rd(p), 0), py = comp(rd(p), 1);
    const inside = and(cmp("Lt", px, comp(rd(tgt), 0)), cmp("Lt", py, comp(rd(tgt), 1)));
    const ndc = (v: Expr, size: Expr): Expr => bin("Sub", bin("Mul", bin("Div", bin("Add", conv(v, Tf32), cf(0.5)), conv(size, Tf32)), cf(2)), cf(1));
    const mine: Expr = { kind: "Or", lhs: { kind: "Not", value: wide, type: Tbool }, rhs: cmp("Eq", { kind: "BitAnd", lhs: rd(w), rhs: cu(3), type: Tu32 }, comp(tgtU, 3)), type: Tbool };
    const vs: EntryDef = {
      name: COMPUTE_POINTS.vertex, stage: "vertex", inputs: [inVertex], outputs: [outPosition, varying()], arguments: [], returnType: Tvoid, decorations: [],
      body: seq(
        let_(f, bin("Div", input(inVertex), cu(4))),
        let_(c, conv(bin("Mod", input(inVertex), cu(4)), Ti32)),
        let_(ws, conv(comp({ kind: "CallIntrinsic", op: lookupIntrinsic("textureSize")!, args: [smp(COMPUTE_POINTS.scatterAddr), ci(0)], type: Tv2i }, 0), Tu32)),
        let_(at, { kind: "NewVector", components: [conv(bin("Mod", rd(f), rd(ws)), Ti32), conv(bin("Div", rd(f), rd(ws)), Ti32)], type: Tv2i }),
        let_(w, fetch(COMPUTE_POINTS.scatterAddr)),
        let_(bits, fetch(COMPUTE_POINTS.scatterVal)),
        { kind: "Declare", var: pos, init: { kind: "Expr", value: { kind: "NewVector", components: [cf(2), cf(2), cf(2), cf(1)], type: Tv4f } } },
        { kind: "Declare", var: val, init: { kind: "Expr", value: zero(Tv4u) } },
        let_(tgt, { kind: "Convert", value: { kind: "VecSwizzle", value: tgtU, comps: ["x", "y"], type: Vec(Tu32, 2) }, type: Tv2i }),
        { kind: "If", cond: and({ kind: "Neq", lhs: rd(w), rhs: cu(0xffffffff), type: Tbool }, mine), then: seq(
          let_(t, { kind: "Conditional", cond: wide, ifTrue: { kind: "ShiftRight", lhs: rd(w), rhs: cu(2), type: Tu32 }, ifFalse: rd(w), type: Tu32 }),
          let_(p, { kind: "NewVector", type: Tv2i, components: [
            conv({ kind: "BitAnd", lhs: rd(t), rhs: cu(mask), type: Tu32 }, Ti32),
            conv({ kind: "ShiftRight", lhs: rd(t), rhs: cu(shift), type: Tu32 }, Ti32),
          ] }),
          { kind: "If", cond: inside, then: seq(
            set(pos, { kind: "NewVector", components: [ndc(px, comp(rd(tgt), 0)), { kind: "Neg", value: ndc(py, comp(rd(tgt), 1)), type: Tf32 }, cf(0), cf(1)], type: Tv4f }),
            set(val, { kind: "NewVector", components: [rd(bits)], type: Tv4u }),
          ) },
        ) },
        { kind: "WriteOutput", name: outPosition.name, value: { kind: "Expr", value: rd(pos) } },
        { kind: "WriteOutput", name: "_cs_out", value: { kind: "Expr", value: rd(val) } }),
    };
    const fsIn = varying();
    const fs: EntryDef = {
      name: COMPUTE_POINTS.fragment, stage: "fragment", inputs: [fsIn], arguments: [], returnType: Tvoid, decorations: [],
      outputs: [{ name: "_cs_color", type: Tv4u, semantic: "_cs_color", decorations: [{ kind: "Location", value: 0 }] }],
      body: { kind: "WriteOutput", name: "_cs_color", value: { kind: "Expr", value: input(fsIn) } },
    };
    return { types: [], values: [
      { kind: "Uniform", uniforms: [
        { name: COMPUTE_POINTS.dims, type: Tv4u, buffer: COMPUTE_POINTS.block },
        { name: COMPUTE_POINTS.target, type: Tv4u, buffer: COMPUTE_POINTS.block },
      ] },
      { kind: "Sampler", binding: { group: 0, slot: 1 }, name: COMPUTE_POINTS.scatterAddr, type: Tsmp },
      { kind: "Sampler", binding: { group: 0, slot: 2 }, name: COMPUTE_POINTS.scatterVal, type: Tsmp },
      { kind: "Entry", entry: vs }, { kind: "Entry", entry: fs },
    ] } as Module;
  };

  /** The scatter pass of a buffer with four words a texel: see `ComputePoints.scatter`. */
  const scatterWide = (lay: { headers: number; values: number; entries: number }, Tsmp: Type, smp: (n: string) => Expr): Module => {
    const inVertex: EntryParameter = { name: "_cs_vid", type: Tu32, semantic: "vertex_index", decorations: [{ kind: "Builtin", value: "vertex_index" }] };
    const inInstance: EntryParameter = { name: "_cs_iid", type: Tu32, semantic: "instance_index", decorations: [{ kind: "Builtin", value: "instance_index" }] };
    const outPosition: EntryParameter = { name: "gl_Position", type: Tv4f, semantic: "Positions", decorations: [{ kind: "Builtin", value: "position" }] };
    const varying = (): EntryParameter => ({ name: "_cs_out", type: Tv4u, semantic: "_cs_out", decorations: [{ kind: "Location", value: 0 }, { kind: "Interpolation", mode: "flat" }] });
    const input = (q: EntryParameter): Expr => ({ kind: "ReadInput", scope: "Input", name: q.name, type: q.type });
    const tgtU: Expr = { kind: "ReadInput", scope: "Uniform", name: COMPUTE_POINTS.target, type: Tv4u };
    const f: Var = { name: "f", type: Tu32, mutable: false }, e: Var = { name: "e", type: Tu32, mutable: false };
    const ws: Var = { name: "ws", type: Tu32, mutable: false }, at: Var = { name: "at", type: Tv2i, mutable: false };
    const head = mvar("head", Tv4u), words = mvar("words", Tv4u);
    const h: Var = { name: "h", type: Tu32, mutable: false }, m: Var = { name: "m", type: Tu32, mutable: false };
    const t: Var = { name: "t", type: Tu32, mutable: false }, p: Var = { name: "p", type: Tv2i, mutable: false };
    const tgt: Var = { name: "tgt", type: Tv2i, mutable: false }, want: Var = { name: "want", type: Tu32, mutable: false };
    const pos = mvar("pos", Tv4f), val = mvar("val", Tv4u);
    const fetch = (n: string): Expr => ({ kind: "CallIntrinsic", op: lookupIntrinsic("texelFetch")!, args: [smp(n), rd(at), ci(0)], type: Tv4u });
    const u = (kind: "BitAnd" | "ShiftRight", lhs: Expr, rhs: Expr): Expr => ({ kind, lhs, rhs, type: Tu32 });
    const ne = (lhs: Expr, rhs: Expr): Expr => ({ kind: "Neq", lhs, rhs, type: Tbool });
    const px = comp(rd(p), 0), py = comp(rd(p), 1);
    const inside = and(cmp("Lt", px, comp(rd(tgt), 0)), cmp("Lt", py, comp(rd(tgt), 1)));
    const ndc = (v: Expr, size: Expr): Expr => bin("Sub", bin("Mul", bin("Div", bin("Add", conv(v, Tf32), cf(0.5)), conv(size, Tf32)), cf(2)), cf(1));
    // all four written: the draw of whole texels; else the draw of each component it wrote
    const keep: Expr = {
      kind: "Conditional", type: Tbool, cond: cmp("Eq", rd(want), cu(4)),
      ifTrue: cmp("Eq", rd(m), cu(15)),
      ifFalse: and(ne(rd(m), cu(15)), ne(u("BitAnd", u("ShiftRight", rd(m), rd(want)), cu(1)), cu(0))),
    };
    const vs: EntryDef = {
      name: COMPUTE_POINTS.vertex, stage: "vertex", inputs: [inVertex, inInstance], outputs: [outPosition, varying()], arguments: [], returnType: Tvoid, decorations: [],
      body: seq(
        let_(f, input(inVertex)), let_(e, input(inInstance)),
        let_(ws, conv(comp({ kind: "CallIntrinsic", op: lookupIntrinsic("textureSize")!, args: [smp("_cs_h0"), ci(0)], type: Tv2i }, 0), Tu32)),
        let_(at, { kind: "NewVector", components: [conv(bin("Mod", rd(f), rd(ws)), Ti32), conv(bin("Div", rd(f), rd(ws)), Ti32)], type: Tv2i }),
        { kind: "Declare", var: head, init: { kind: "Expr", value: zero(Tv4u) } },
        { kind: "Declare", var: words, init: { kind: "Expr", value: zero(Tv4u) } },
        ...Array.from({ length: lay.headers }, (_, i): Stmt => ({ kind: "If", cond: cmp("Eq", u("ShiftRight", rd(e), cu(2)), cu(i)), then: set(head, fetch(`_cs_h${i}`)) })),
        ...Array.from({ length: lay.values }, (_, i): Stmt => ({ kind: "If", cond: cmp("Eq", rd(e), cu(i)), then: set(words, fetch(`_cs_v${i}`)) })),
        let_(h, { kind: "VecItem", value: rd(head), index: conv(u("BitAnd", rd(e), cu(3)), Ti32), type: Tu32 }),
        let_(m, u("BitAnd", rd(h), cu(15))),
        let_(want, comp(tgtU, 3)),
        { kind: "Declare", var: pos, init: { kind: "Expr", value: { kind: "NewVector", components: [cf(2), cf(2), cf(2), cf(1)], type: Tv4f } } },
        { kind: "Declare", var: val, init: { kind: "Expr", value: zero(Tv4u) } },
        let_(tgt, { kind: "Convert", value: { kind: "VecSwizzle", value: tgtU, comps: ["x", "y"], type: Vec(Tu32, 2) }, type: Tv2i }),
        { kind: "If", cond: keep, then: seq(
          let_(t, u("ShiftRight", rd(h), cu(4))),
          let_(p, { kind: "NewVector", type: Tv2i, components: [
            conv(u("BitAnd", rd(t), cu(mask)), Ti32),
            conv(u("ShiftRight", rd(t), cu(shift)), Ti32),
          ] }),
          { kind: "If", cond: inside, then: seq(
            set(pos, { kind: "NewVector", components: [ndc(px, comp(rd(tgt), 0)), { kind: "Neg", value: ndc(py, comp(rd(tgt), 1)), type: Tf32 }, cf(0), cf(1)], type: Tv4f }),
            set(val, rd(words)),
          ) },
        ) },
        { kind: "WriteOutput", name: outPosition.name, value: { kind: "Expr", value: rd(pos) } },
        { kind: "WriteOutput", name: "_cs_out", value: { kind: "Expr", value: rd(val) } }),
    };
    const fsIn = varying();
    const fs: EntryDef = {
      name: COMPUTE_POINTS.fragment, stage: "fragment", inputs: [fsIn], arguments: [], returnType: Tvoid, decorations: [],
      outputs: [{ name: "_cs_color", type: Tv4u, semantic: "_cs_color", decorations: [{ kind: "Location", value: 0 }] }],
      body: { kind: "WriteOutput", name: "_cs_color", value: { kind: "Expr", value: input(fsIn) } },
    };
    return { types: [], values: [
      { kind: "Uniform", uniforms: [
        { name: COMPUTE_POINTS.dims, type: Tv4u, buffer: COMPUTE_POINTS.block },
        { name: COMPUTE_POINTS.target, type: Tv4u, buffer: COMPUTE_POINTS.block },
      ] },
      ...Array.from({ length: lay.headers }, (_, i) => ({ kind: "Sampler", binding: { group: 0, slot: 1 + i }, name: `_cs_h${i}`, type: Tsmp })),
      ...Array.from({ length: lay.values }, (_, i) => ({ kind: "Sampler", binding: { group: 0, slot: 1 + lay.headers + i }, name: `_cs_v${i}`, type: Tsmp })),
      { kind: "Entry", entry: vs }, { kind: "Entry", entry: fs },
    ] } as Module;
  };

  const infos: ComputePointSite[] = drawn.map((what): ComputePointSite => {
    if ("buffer" in what) return { target: what.buffer, kind: "buffer", points: 1, logged: true, deferred: true, runs: () => limitOf(what.buffer) };
    const s = sites[what.write]!;
    return {
      target: s.target, kind: s.kind,
      ...(s.kind === "texture" ? { format: (stexs.get(s.target)?.type as { format: string } | undefined)?.format ?? "" } : {}),
      points: s.kind === "buffer" ? s.words.length : 1,
      logged: logged.has(s.target),
      runs: runsOf(s),
    };
  });
  for (const s of infos) if (s.kind === "texture" && !stexs.has(s.target)) throw new Error(`${name}: "${s.target}" is not a storage texture`);
  return { sites: infos, workgroupSize: wg, logged: [...logged], module: build, scatter };
}
