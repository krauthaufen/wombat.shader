// IR → GLSL ES 3.00 emitter (WebGL2 target).
//
// Consumes a fully-legalised IR Module (passes upstream of this should have
// done inlining, constant folding, DCE, cross-stage pruning, and target
// legalisation). The emitter walks the tree and produces a string + a
// minimal binding map.

import type {
  EntryDef,
  EntryParameter,
  Expr,
  LExpr,
  Literal,
  Module,
  RExpr,
  Stmt,
  SwitchCase,
  Type,
  UniformDecl,
  Var,
} from "../ir/index.js";

export interface EmitResult {
  readonly source: string;
  readonly bindings: BindingMap;
  readonly meta: BackendMeta;
  /** Per-emitted-line spans for source-map construction. */
  readonly lineSpans: ReadonlyArray<import("../ir/index.js").Span | undefined>;
}

export interface BindingMap {
  readonly inputs: readonly LocationBinding[];
  readonly outputs: readonly LocationBinding[];
  readonly uniforms: readonly UniformBinding[];
  readonly samplers: readonly SamplerBinding[];
}

export interface LocationBinding {
  readonly name: string;
  readonly location: number;
  readonly type: Type;
}

export interface UniformBinding {
  readonly name: string;
  readonly type: Type;
  readonly buffer?: string;
}

export interface SamplerBinding {
  readonly name: string;
  readonly type: Type;
}

export interface BackendMeta {
  readonly stage: "vertex" | "fragment" | "compute";
  readonly version: "300 es";
  readonly workgroupSize?: readonly [number, number, number] | undefined;
}

// ─────────────────────────────────────────────────────────────────────
// Public entry point
// ─────────────────────────────────────────────────────────────────────

// Module-global ref to the current Ctx so the free `expr` / `lexpr`
// functions can resolve `ReadInput("Input", …)` / `WriteOutput` /
// `Return` against whichever helper-vs-entry mode the caller set up.
let currentCtx: Ctx | undefined;

export function emitGlsl(module: Module, entryName?: string): EmitResult {
  const entry = pickEntry(module, entryName);
  const w = new Writer();
  const ctx: Ctx = {
    out: w,
    structs: new Set(),
    outLocal: undefined,
    inputVarName: undefined,
    storage: new Map(),
    stage: entry.stage,
    builtinInputs: builtinMap(entry, "in"),
    builtinOutputs: builtinMap(entry, "out"),
    bindings: {
      inputs: [],
      outputs: [],
      uniforms: [],
      samplers: [],
    },
  };

  currentCtx = ctx;
  w.line("#version 300 es");
  if (entry.stage === "fragment") w.line("precision highp float;");
  if (entry.stage === "vertex") w.line("precision highp float;");
  // Integers are mediump in a fragment shader unless said otherwise (32-bit
  // arithmetic then silently is not), and only sampler2D / samplerCube have
  // a default precision at all: every other sampler type must be given one.
  w.line("precision highp int;");
  const samplerTypes = new Set<string>();
  for (const v of module.values) if (v.kind === "Sampler") samplerTypes.add(typeStr(v.type));
  for (const v of module.values) {
    if (v.kind !== "StorageBuffer") continue;
    if (v.access !== "read" || v.layout.kind !== "Array") continue; // (no equivalent: left undeclared, a use does not compile)
    ctx.storage.set(v.name, v.layout.element);
  }
  if (ctx.storage.size > 0) samplerTypes.add("usampler2D");
  for (const t of samplerTypes) w.line(`precision highp ${t};`);
  if (ctx.storage.size > 0) for (const l of STORAGE_LOADERS.trim().split("\n")) w.line(l);
  // GLSL ES 3.00 has the 2x16 packing functions only: the 4x8 ones a shader calls are written out.
  {
    const used = new Set<string>();
    const find = (n: unknown): void => {
      if (Array.isArray(n)) { for (const c of n) find(c); return; }
      if (n === null || typeof n !== "object") return;
      const o = n as Record<string, unknown>;
      if (o.kind === "CallIntrinsic") {
        const g = (o.op as { emit?: { glsl?: string } } | undefined)?.emit?.glsl;
        if (g !== undefined && PACK_4X8[g] !== undefined) used.add(g);
      }
      for (const k of Object.keys(o)) if (k !== "span" && k !== "op") find(o[k]);
    };
    for (const v of module.values) {
      if (v.kind === "Function" || v.kind === "Constant" || v.kind === "Variable") find(v);
      else if (v.kind === "Entry" && v.entry.name === entry.name) find(v.entry);
    }
    for (const name of [...used].sort()) w.line(PACK_4X8[name]!);
  }
  w.blank();

  // Struct types referenced by anything we'll emit.
  for (const t of module.types) {
    if (t.kind === "Struct") {
      emitStructDecl(ctx, t);
    }
  }
  // ... and those only a declaration or the code names (a storage buffer's
  // element type, a variable's, a constructor's), inner ones first.
  const declare = (t: Type): void => {
    if (t.kind === "Array") declare(t.element);
    else if (t.kind === "Struct") { for (const f of t.fields) declare(f.type); emitStructDecl(ctx, t); }
  };
  for (const t of ctx.storage.values()) declare(t);
  const scan = (n: unknown): void => {
    if (Array.isArray(n)) { for (const c of n) scan(c); return; }
    if (n === null || typeof n !== "object") return;
    const o = n as Record<string, unknown>;
    if (o.kind === "Struct" && typeof o.name === "string" && Array.isArray(o.fields)) { declare(o as unknown as Type); return; }
    for (const k of Object.keys(o)) if (k !== "span") scan(o[k]);
  };
  for (const v of module.values) {
    if (v.kind === "Function" || v.kind === "Variable" || v.kind === "Constant") scan(v);
    else if (v.kind === "Entry" && v.entry.name === entry.name) scan(v.entry);
  }
  if (ctx.structs.size > 0) w.blank();

  // Uniforms / samplers — only for the chosen entry's surface area.
  for (const v of module.values) {
    if (v.kind === "Uniform") emitUniformGroup(ctx, v.uniforms);
    else if (v.kind === "Sampler") emitSampler(ctx, v.name, v.type);
    else if (v.kind === "StorageBuffer" && ctx.storage.has(v.name)) {
      w.line(`uniform usampler2D ${v.name};`);
      // its loader: the host says which buffers it keeps four words a texel (see STORAGE_LOADERS)
      w.line(`#ifdef WSB_WIDE_${v.name}`);
      w.line(`#define _wsb_${v.name}(w) _wsb_u4(${v.name}, w)`);
      w.line(`#else`);
      w.line(`#define _wsb_${v.name}(w) _wsb_u(${v.name}, w)`);
      w.line(`#endif`);
    }
  }
  if (module.values.some((v) => v.kind === "Uniform" || v.kind === "Sampler" || v.kind === "StorageBuffer")) w.blank();

  // Entry inputs / outputs as `in`/`out` globals.
  emitEntryIO(ctx, entry);

  // Module-scope constants, each name once (see the WGSL emitter).
  const constants = new Set<string>();
  for (const v of module.values) {
    if (v.kind !== "Constant" || constants.has(v.name)) continue;
    constants.add(v.name);
    const init = v.init.kind === "Expr" ? expr(v.init.value)
      : `${typeStr(v.init.arrayType)}(${v.init.values.map(expr).join(", ")})`;
    w.line(`const ${typeStr(v.varType)} ${v.name} = ${init};`);
  }
  if (constants.size > 0) w.blank();

  // Module-scope variables, one an invocation.
  const variables = new Set<string>();
  for (const v of module.values) {
    if (v.kind !== "Variable" || variables.has(v.name)) continue;
    variables.add(v.name);
    w.line(`${typeStr(v.varType)} ${v.name}${v.init ? ` = ${expr(v.init)}` : ""};`);
  }
  if (variables.size > 0) w.blank();

  // User functions — emit any FunctionDef preceding `main`.
  for (const v of module.values) {
    if (v.kind === "Function") emitFunction(ctx, v.signature, v.body, v.attributes);
  }

  // Emit `void main()` from the entry's body.
  emitEntryMain(ctx, entry);

  return {
    source: w.toString(),
    bindings: ctx.bindings,
    meta: {
      stage: entry.stage,
      version: "300 es",
      workgroupSize: undefined,
    },
    lineSpans: w.lineSpans,
  };
}

// ─────────────────────────────────────────────────────────────────────
// Internals
// ─────────────────────────────────────────────────────────────────────

interface MutableBindings {
  inputs: LocationBinding[];
  outputs: LocationBinding[];
  uniforms: UniformBinding[];
  samplers: SamplerBinding[];
}

interface Ctx {
  readonly out: Writer;
  readonly structs: Set<string>;
  readonly bindings: MutableBindings;
  /**
   * When set, a bare `Return` Stmt emits `return <outLocal>;` and
   * `WriteOutput(X)` targets `<outLocal>.X` instead of the
   * module-level `X`. Set while emitting `merged_state_helper`
   * Function bodies — the helper body uses the same `WriteOutput` /
   * `ReadInput("Input", X)` IR as an entry would, but rewires
   * everything onto the merged-state local. Unset (`undefined`)
   * during entry emit, where outputs go to module-level `out`-decl
   * GLSL globals.
   */
  outLocal: string | undefined;
  /**
   * Where `ReadInput("Input", X)` reads when set. Default unset →
   * module-level `X`. Helpers set this to their local `out`, so
   * upstream-helper writes are visible (the read targets
   * `out.X`).
   */
  inputVarName: string | undefined;
  /** Read-only storage buffers (arrays): name → element type. Read as textures, see STORAGE_LOADERS. */
  storage: Map<string, Type>;
  /** Entry parameters decorated `@builtin`: their name → the GLSL built-in read in its place. */
  builtinInputs: Map<string, string>;
  stage: EntryDef["stage"];
  /** Entry outputs decorated `@builtin`: their name → the GLSL built-in written in its place. */
  builtinOutputs: Map<string, string>;
}

// ─── Storage buffers ───────────────────────────────────────────────────
//
// GLSL ES 3.00 has no buffer blocks. A read-only storage buffer that is an
// array is read as a TEXTURE instead: a `usampler2D` of the buffer's name,
// one 32-bit word a texel (R32UI), `2^WGL_SHIFT` texels a row, the words in
// the buffer's order. `Name[i]` and `Name[i].member…` become word loads at
// the offsets WGSL's layout gives the element type, so the host uploads
// the same bytes it would give WebGPU. The row width is the host's: it
// defines WGL_SHIFT / WGL_MASK ahead of this (after the precision lines)
// when its textures are not 4096 wide. A buffer the host keeps four words
// a texel (RGBA32UI) is read so when the host defines `WSB_WIDE_<name>`
// there as well.
const STORAGE_LOADERS = `
#ifndef WGL_SHIFT
#define WGL_SHIFT 12u
#define WGL_MASK 4095u
#endif
uint _wsb_u(highp usampler2D s, uint w) { return texelFetch(s, ivec2(int(w & WGL_MASK), int(w >> WGL_SHIFT)), 0).r; }
uint _wsb_u4(highp usampler2D s, uint w) { uint t = w >> 2u; return texelFetch(s, ivec2(int(t & WGL_MASK), int(t >> WGL_SHIFT)), 0)[int(w & 3u)]; }
`;

const PACK_4X8: Record<string, string> = {
  unpackUnorm4x8: "vec4 unpackUnorm4x8(uint v) { return vec4(float(v & 255u), float((v >> 8u) & 255u), float((v >> 16u) & 255u), float(v >> 24u)) / 255.0; }",
  unpackSnorm4x8: "vec4 unpackSnorm4x8(uint v) { ivec4 b = ivec4(int(v << 24u) >> 24, int(v << 16u) >> 24, int(v << 8u) >> 24, int(v) >> 24); return clamp(vec4(b) / 127.0, -1.0, 1.0); }",
  packUnorm4x8: "uint packUnorm4x8(vec4 v) { uvec4 b = uvec4(round(clamp(v, 0.0, 1.0) * 255.0)); return b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u); }",
  packSnorm4x8: "uint packSnorm4x8(vec4 v) { uvec4 b = uvec4(ivec4(round(clamp(v, -1.0, 1.0) * 127.0))) & 255u; return b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u); }",
};

const roundUp = (n: number, a: number): number => Math.ceil(n / a) * a;

/** WGSL's alignment and size of a type in a storage buffer. */
function storageLayout(t: Type): { align: number; size: number } {
  switch (t.kind) {
    case "Int": case "Float": return { align: 4, size: 4 };
    case "Vector": return t.dim === 2 ? { align: 8, size: 8 } : t.dim === 3 ? { align: 16, size: 12 } : { align: 16, size: 16 };
    case "Matrix": {
      const col = storageLayout({ kind: "Vector", element: t.element, dim: t.rows } as Type);
      return { align: col.align, size: t.cols * roundUp(col.size, col.align) };
    }
    case "Array": {
      if (t.length === "runtime") throw new Error("glsl: a runtime-sized array inside a storage buffer element");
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
    default: throw new Error(`glsl: a value of kind '${t.kind}' cannot be read from a storage buffer`);
  }
}

/** GLSL for the value of type `t` at byte offset `off` (a uint expression) of storage buffer `name`. */
function storageLoad(name: string, off: string, t: Type): string {
  const word = (bytes: number): string => bytes === 0 ? `((${off}) >> 2u)` : `(((${off}) + ${bytes}u) >> 2u)`;
  const at = (bytes: number): string => bytes === 0 ? off : `(${off}) + ${bytes}u`;
  switch (t.kind) {
    case "Float": return `uintBitsToFloat(_wsb_${name}(${word(0)}))`;
    case "Int": return t.signed ? `int(_wsb_${name}(${word(0)}))` : `_wsb_${name}(${word(0)})`;
    case "Vector": {
      const comps = Array.from({ length: t.dim }, (_, i) => storageLoad(name, at(4 * i), t.element));
      return `${typeStr(t)}(${comps.join(", ")})`;
    }
    case "Matrix": {
      const colT = { kind: "Vector", element: t.element, dim: t.rows } as Type;
      const l = storageLayout(colT), stride = roundUp(l.size, l.align);
      const cols = Array.from({ length: t.cols }, (_, c) => storageLoad(name, at(stride * c), colT));
      return `${typeStr(t)}(${cols.join(", ")})`;
    }
    case "Array": {
      if (t.length === "runtime") throw new Error("glsl: a runtime-sized array inside a storage buffer element");
      const l = storageLayout(t.element), stride = roundUp(l.size, l.align);
      const items = Array.from({ length: t.length }, (_, i) => storageLoad(name, at(stride * i), t.element));
      return `${typeStr(t)}(${items.join(", ")})`;
    }
    case "Struct": {
      let o = 0;
      const members: string[] = [];
      for (const f of t.fields) {
        const l = storageLayout(f.type);
        o = roundUp(o, l.align);
        members.push(storageLoad(name, at(o), f.type));
        o += l.size;
      }
      return `${t.name}(${members.join(", ")})`;
    }
    default: throw new Error(`glsl: a value of kind '${t.kind}' cannot be read from a storage buffer`);
  }
}

/**
 * `e` as a place inside a storage buffer: `Name[i]`, or a member or item of
 * such a place. Gives the buffer, the place's byte offset and its type.
 */
function storagePlace(e: Expr): { name: string; off: string; type: Type } | undefined {
  const storage = currentCtx?.storage;
  if (storage === undefined || storage.size === 0) return undefined;
  if (e.kind === "Item") {
    const t = e.target;
    const index = e.index.type.kind === "Int" && !e.index.type.signed ? expr(e.index) : `uint(${expr(e.index)})`;
    if (t.kind === "ReadInput" && t.scope === "Uniform" && storage.has(t.name)) {
      const elem = storage.get(t.name)!;
      const l = storageLayout(elem);
      return { name: t.name, off: `${index} * ${roundUp(l.size, l.align)}u`, type: elem };
    }
    const inner = storagePlace(t);
    if (inner === undefined || inner.type.kind !== "Array") return undefined;
    const l = storageLayout(inner.type.element);
    return { name: inner.name, off: `(${inner.off}) + ${index} * ${roundUp(l.size, l.align)}u`, type: inner.type.element };
  }
  if (e.kind === "Field") {
    const inner = storagePlace(e.target);
    if (inner === undefined || inner.type.kind !== "Struct") return undefined;
    let o = 0;
    for (const f of inner.type.fields) {
      const l = storageLayout(f.type);
      o = roundUp(o, l.align);
      if (f.name === e.name) return { name: inner.name, off: o === 0 ? inner.off : `(${inner.off}) + ${o}u`, type: f.type };
      o += l.size;
    }
  }
  return undefined;
}

// GLSL reserves every identifier that starts with `gl_`. An entry may name a
// parameter so (`gl_Position` is the usual name of the position output), and
// stage composition then makes it a FIELD of its state struct, which GLSL
// refuses. Fields and members are emitted under a name that is free.
function member(name: string): string {
  return name.startsWith("gl_") ? `_${name}` : ident(name);
}

/**
 * A variable's, parameter's, function's or member's name in GLSL: a word GLSL keeps for itself gets a `_`, and
 * two underscores in a row (kept for GLSL's future words, `arg0__79` of an inlined call) get a `0` between them.
 */
function ident(name: string): string {
  if (name.includes("__")) name = name.replace(/__/g, "_0_");
  return GLSL_RESERVED.has(name) ? `${name}_` : name;
}

/** The GLSL built-in a `@builtin` entry parameter is, by stage and direction. */
function glslBuiltin(stage: EntryDef["stage"], direction: "in" | "out", semantic: string): string | undefined {
  if (stage === "vertex") {
    if (direction === "in") {
      if (semantic === "vertex_index") return "uint(gl_VertexID)";
      if (semantic === "instance_index") return "uint(gl_InstanceID)";
    } else if (semantic === "position") return "gl_Position";
  } else if (stage === "fragment") {
    if (direction === "in") {
      if (semantic === "position") return "gl_FragCoord";
      if (semantic === "front_facing") return "gl_FrontFacing";
    } else if (semantic === "frag_depth") return "gl_FragDepth";
  }
  return undefined;
}

function builtinMap(e: EntryDef, direction: "in" | "out"): Map<string, string> {
  const out = new Map<string, string>();
  const params = direction === "in" ? [...e.inputs, ...e.arguments] : e.outputs;
  for (const p of params) {
    const d = p.decorations.find((x) => x.kind === "Builtin");
    if (d === undefined || d.kind !== "Builtin") continue;
    const g = glslBuiltin(e.stage, direction, d.value);
    if (g !== undefined) out.set(p.name, g);
  }
  return out;
}

// Words GLSL ES 3.00 keeps for itself that are ordinary names elsewhere
// (a uniform buffer called `uniform`, an input called `input`).
const GLSL_RESERVED = new Set([
  "uniform", "in", "out", "inout", "input", "output", "attribute", "varying", "buffer", "shared",
  "sampler", "texture", "filter", "common", "layout", "precision", "struct", "const", "flat",
  "smooth", "centroid", "invariant", "active", "partition", "resource", "sample", "patch",
  "subroutine", "coherent", "volatile", "restrict", "readonly", "writeonly", "atomic_uint",
  "noperspective", "lowp", "mediump", "highp", "discard", "switch", "case", "default", "union",
  "enum", "typedef", "template", "this", "class", "namespace", "using", "external", "interface",
  "long", "short", "double", "half", "fixed", "unsigned", "superp", "inline", "noinline",
  "public", "static", "extern", "goto", "sizeof", "cast", "asm",
]);

/**
 * The name a uniform buffer's block has in emitted GLSL: its own, unless
 * GLSL reserves that word. A host looks a block up under this name.
 */
export function glslBlockName(buffer: string): string {
  return GLSL_RESERVED.has(buffer) || buffer.startsWith("gl_") ? `_${buffer}_block` : buffer;
}

function pickEntry(module: Module, entryName?: string): EntryDef {
  const entries = module.values.flatMap((v) => v.kind === "Entry" ? [v.entry] : []);
  if (entries.length === 0) throw new Error("emitGlsl: module has no entry point");
  if (entryName) {
    const e = entries.find((x) => x.name === entryName);
    if (!e) throw new Error(`emitGlsl: entry "${entryName}" not found`);
    return e;
  }
  if (entries.length > 1) {
    throw new Error("emitGlsl: multiple entries; pass entryName to select one");
  }
  return entries[0]!;
}

class Writer {
  private readonly parts: string[] = [];
  private indent = 0;
  private currentSpan: import("../ir/index.js").Span | undefined;
  readonly lineSpans: (import("../ir/index.js").Span | undefined)[] = [];

  line(s: string): void {
    this.parts.push("    ".repeat(this.indent) + s + "\n");
    this.lineSpans.push(this.currentSpan);
  }
  blank(): void {
    this.parts.push("\n");
    this.lineSpans.push(undefined);
  }
  setSpan(s: import("../ir/index.js").Span | undefined): void {
    this.currentSpan = s;
  }
  push(s: string): void {
    this.parts.push(s);
  }
  inc(): void { this.indent++; }
  dec(): void { this.indent = Math.max(0, this.indent - 1); }
  toString(): string {
    return this.parts.join("");
  }
}

function emitStructDecl(ctx: Ctx, t: { kind: "Struct"; name: string; fields: readonly { type: Type; name: string }[] }): void {
  if (ctx.structs.has(t.name)) return;
  ctx.structs.add(t.name);
  ctx.out.line(`struct ${t.name} {`);
  ctx.out.inc();
  for (const f of t.fields) {
    ctx.out.line(`${typeStr(f.type)} ${member(f.name)};`);
  }
  ctx.out.dec();
  ctx.out.line("};");
}

function emitUniformGroup(ctx: Ctx, uniforms: readonly UniformDecl[]): void {
  // Group by buffer name (default = each uniform its own block).
  const buckets = new Map<string | undefined, UniformDecl[]>();
  for (const u of uniforms) {
    const key = u.buffer;
    const bucket = buckets.get(key);
    if (bucket) bucket.push(u);
    else buckets.set(key, [u]);
  }
  for (const [buffer, group] of buckets) {
    if (buffer) {
      ctx.out.line(`layout(std140) uniform ${glslBlockName(buffer)} {`);
      ctx.out.inc();
      for (const u of group) {
        ctx.out.line(`${typeStr(u.type)} ${u.name};`);
        ctx.bindings.uniforms.push({ name: u.name, type: u.type, buffer });
      }
      ctx.out.dec();
      ctx.out.line("};");
    } else {
      for (const u of group) {
        ctx.out.line(`uniform ${typeStr(u.type)} ${u.name};`);
        ctx.bindings.uniforms.push({ name: u.name, type: u.type });
      }
    }
  }
}

function emitSampler(ctx: Ctx, name: string, type: Type): void {
  ctx.out.line(`uniform ${typeStr(type)} ${name};`);
  ctx.bindings.samplers.push({ name, type });
}

function emitEntryIO(ctx: Ctx, e: EntryDef): void {
  // GLSL ES 3.00 layout-location rules:
  //  - vertex inputs (attributes)     : location IS allowed
  //  - vertex outputs (interpolants)  : location NOT allowed (name-matched)
  //  - fragment inputs (interpolants) : location NOT allowed
  //  - fragment outputs (color out)   : location IS allowed
  //  - compute: no in/out
  const allowInputLocation = e.stage === "vertex";
  const allowOutputLocation = e.stage === "fragment";

  let nextLoc = 0;
  for (const p of e.inputs) {
    if (isBuiltin(p)) continue;
    const loc = locationOf(p) ?? nextLoc++;
    const interp = interpolation(p);
    const layout = allowInputLocation ? `layout(location = ${loc}) ` : "";
    const prefix = (interp ? interp + " " : "") + `${layout}in`;
    // A vertex input named like an output (`Colors` in, `Colors` out) is one name twice in GLSL: the input gets its
    // own (an attribute is found by its location, an interpolant by its name).
    let name = p.name;
    if (e.stage === "vertex" && e.outputs.some((o) => !isBuiltin(o) && o.name === p.name)) {
      name = `_in_${p.name}`;
      ctx.builtinInputs.set(p.name, name);
    }
    ctx.out.line(`${prefix} ${typeStr(p.type)} ${name};`);
    ctx.bindings.inputs.push({ name: p.name, location: loc, type: p.type });
  }
  nextLoc = 0;
  for (const p of e.outputs) {
    if (isBuiltin(p)) continue;
    const loc = locationOf(p) ?? nextLoc++;
    const interp = interpolation(p);
    const layout = allowOutputLocation ? `layout(location = ${loc}) ` : "";
    const prefix = (interp ? interp + " " : "") + `${layout}out`;
    // A fragment output named like an input (`Colors` in, `Colors` out) is one name twice in GLSL:
    // the output gets its own (an output is found by its location, an input by its name).
    let name = p.name;
    if (e.stage === "fragment" && e.inputs.some((i) => !isBuiltin(i) && i.name === p.name)) {
      name = `_out_${p.name}`;
      ctx.builtinOutputs.set(p.name, name);
    }
    ctx.out.line(`${prefix} ${typeStr(p.type)} ${name};`);
    ctx.bindings.outputs.push({ name: p.name, location: loc, type: p.type });
  }
  if (e.inputs.length > 0 || e.outputs.length > 0) ctx.out.blank();
}

function isBuiltin(p: EntryParameter): boolean {
  return p.decorations.some((d) => d.kind === "Builtin");
}

function locationOf(p: EntryParameter): number | undefined {
  const d = p.decorations.find((x) => x.kind === "Location");
  return d && d.kind === "Location" ? d.value : undefined;
}

function interpolation(p: EntryParameter): string | undefined {
  const d = p.decorations.find((x) => x.kind === "Interpolation");
  if (!d || d.kind !== "Interpolation") return undefined;
  switch (d.mode) {
    case "smooth": return "smooth";
    case "flat": return "flat";
    case "centroid": return "centroid";
    case "sample": return "sample";
    case "no-perspective": return undefined; // not in GLSL ES 3.00
  }
}

function emitFunction(
  ctx: Ctx,
  sig: { name: string; returnType: Type; parameters: readonly { name: string; type: Type; modifier: "in" | "inout" }[] },
  body: Stmt,
  attributes: readonly import("../ir/index.js").FnAttr[] | undefined,
): void {
  const params = sig.parameters
    .map((p) => `${p.modifier === "inout" ? "inout " : ""}${typeStr(p.type)} ${ident(p.name)}`)
    .join(", ");
  ctx.out.line(`${typeStr(sig.returnType)} ${ident(sig.name)}(${params}) {`);
  ctx.out.inc();

  const isMergedHelper = attributes?.includes("merged_state_helper") ?? false;
  // GLSL reserves `out` as a parameter qualifier; we can't use it as
  // a local variable name. Use `_out_` for the helper-state local —
  // safe in both GLSL ES 3.00 and WGSL.
  const HELPER_LOCAL = "_out_";
  if (isMergedHelper) {
    const stateParam = sig.parameters[0];
    if (!stateParam) {
      throw new Error(`emitGlsl: merged_state_helper "${sig.name}" needs at least one parameter`);
    }
    ctx.out.line(`${typeStr(sig.returnType)} ${HELPER_LOCAL} = ${stateParam.name};`);
    const prevOutLocal = ctx.outLocal;
    const prevInputVar = ctx.inputVarName;
    (ctx as { outLocal: string | undefined }).outLocal = HELPER_LOCAL;
    // Inputs are read from the parameter, outputs written to the local: a stage reads what came in, also after it
    // wrote an output of the same name.
    (ctx as { inputVarName: string | undefined }).inputVarName = stateParam.name;
    emitStmt(ctx, body);
    (ctx as { outLocal: string | undefined }).outLocal = prevOutLocal;
    (ctx as { inputVarName: string | undefined }).inputVarName = prevInputVar;
    if (!endsWithReturn(body)) ctx.out.line(`return ${HELPER_LOCAL};`);
  } else if (sig.returnType.kind === "Struct") {
    // Plain struct-returning function — fill the helper local, return it.
    ctx.out.line(`${typeStr(sig.returnType)} ${HELPER_LOCAL};`);
    const prevOutLocal = ctx.outLocal;
    (ctx as { outLocal: string | undefined }).outLocal = HELPER_LOCAL;
    emitStmt(ctx, body);
    (ctx as { outLocal: string | undefined }).outLocal = prevOutLocal;
    if (!endsWithReturn(body)) ctx.out.line(`return ${HELPER_LOCAL};`);
  } else {
    emitStmt(ctx, body);
  }

  ctx.out.dec();
  ctx.out.line("}");
  ctx.out.blank();
}

function endsWithReturn(s: Stmt): boolean {
  switch (s.kind) {
    case "Return":
    case "ReturnValue":
      return true;
    case "Sequential":
    case "Isolated": {
      const last = s.body[s.body.length - 1];
      return last !== undefined && endsWithReturn(last);
    }
    default:
      return false;
  }
}

function emitEntryMain(ctx: Ctx, e: EntryDef): void {
  ctx.out.line("void main() {");
  ctx.out.inc();
  emitStmt(ctx, e.body);
  ctx.out.dec();
  ctx.out.line("}");
}

// ─────────────────────────────────────────────────────────────────────
// Statements
// ─────────────────────────────────────────────────────────────────────

function emitStmt(ctx: Ctx, s: Stmt): void {
  if (s.span) ctx.out.setSpan(s.span);
  switch (s.kind) {
    case "Nop":
      return;
    case "Expression":
      ctx.out.line(`${expr(s.value)};`);
      return;
    case "Declare": {
      const init = s.init ? ` = ${rexpr(s.init)}` : "";
      ctx.out.line(`${typeStr(s.var.type)} ${ident(s.var.name)}${init};`);
      return;
    }
    case "Write":
      ctx.out.line(`${lexpr(s.target)} = ${expr(s.value)};`);
      return;
    case "WriteOutput": {
      const idx = s.index ? `[${expr(s.index)}]` : "";
      const target = ctx.outLocal ? `${ctx.outLocal}.${member(s.name)}` : (ctx.builtinOutputs.get(s.name) ?? s.name);
      ctx.out.line(`${target}${idx} = ${rexpr(s.value)};`);
      return;
    }
    case "Increment":
      ctx.out.line(s.prefix ? `++${lexpr(s.target)};` : `${lexpr(s.target)}++;`);
      return;
    case "Decrement":
      ctx.out.line(s.prefix ? `--${lexpr(s.target)};` : `${lexpr(s.target)}--;`);
      return;
    case "Sequential":
    case "Isolated":
      for (const c of s.body) emitStmt(ctx, c);
      return;
    case "Return":
      ctx.out.line(ctx.outLocal ? `return ${ctx.outLocal};` : "return;");
      return;
    case "ReturnValue":
      ctx.out.line(`return ${expr(s.value)};`);
      return;
    case "Break":
      ctx.out.line("break;");
      return;
    case "Continue":
      ctx.out.line("continue;");
      return;
    case "Discard":
      ctx.out.line("discard;");
      return;
    case "Barrier":
      // GLSL ES 3.00 has memoryBarrier()/barrier() in compute (300 es supports
      // compute via WebGL2 only with the compute extension; we emit the
      // canonical name and let the link-time check catch unsupported targets).
      ctx.out.line("barrier();");
      return;
    case "If":
      ctx.out.line(`if (${expr(s.cond)}) {`);
      ctx.out.inc(); emitStmt(ctx, s.then); ctx.out.dec();
      if (s.else) {
        ctx.out.line("} else {");
        ctx.out.inc(); emitStmt(ctx, s.else); ctx.out.dec();
      }
      ctx.out.line("}");
      return;
    case "For": {
      // For-init is a single Stmt; emit it inline as a declaration or expr.
      const initText = forStmtText(s.init);
      const stepText = forStmtText(s.step).replace(/;$/, "");
      ctx.out.line(`for (${initText} ${expr(s.cond)}; ${stepText}) {`);
      ctx.out.inc(); emitStmt(ctx, s.body); ctx.out.dec();
      ctx.out.line("}");
      return;
    }
    case "While":
      ctx.out.line(`while (${expr(s.cond)}) {`);
      ctx.out.inc(); emitStmt(ctx, s.body); ctx.out.dec();
      ctx.out.line("}");
      return;
    case "DoWhile":
      ctx.out.line("do {");
      ctx.out.inc(); emitStmt(ctx, s.body); ctx.out.dec();
      ctx.out.line(`} while (${expr(s.cond)});`);
      return;
    case "Loop":
      // GLSL has no `loop {}` keyword; lower to `while (true) {}`.
      ctx.out.line("while (true) {");
      ctx.out.inc(); emitStmt(ctx, s.body); ctx.out.dec();
      ctx.out.line("}");
      return;
    case "Switch":
      emitSwitch(ctx, s.value, s.cases, s.default);
      return;
  }
}

function forStmtText(s: Stmt): string {
  switch (s.kind) {
    case "Nop":
      return ";";
    case "Declare": {
      const init = s.init ? ` = ${rexpr(s.init)}` : "";
      return `${typeStr(s.var.type)} ${ident(s.var.name)}${init};`;
    }
    case "Expression":
      return `${expr(s.value)};`;
    case "Write":
      return `${lexpr(s.target)} = ${expr(s.value)};`;
    case "Increment":
      return s.prefix ? `++${lexpr(s.target)};` : `${lexpr(s.target)}++;`;
    case "Decrement":
      return s.prefix ? `--${lexpr(s.target)};` : `${lexpr(s.target)}--;`;
    default:
      // Other statement kinds aren't valid in for-init/step; collapse to nop.
      return ";";
  }
}

function emitSwitch(
  ctx: Ctx,
  value: Expr,
  cases: readonly SwitchCase[],
  defaultStmt: Stmt | undefined,
): void {
  ctx.out.line(`switch (${expr(value)}) {`);
  ctx.out.inc();
  for (const c of cases) {
    ctx.out.line(`case ${literal(c.literal)}:`);
    ctx.out.inc(); emitStmt(ctx, c.body); ctx.out.dec();
  }
  if (defaultStmt) {
    ctx.out.line("default:");
    ctx.out.inc(); emitStmt(ctx, defaultStmt); ctx.out.dec();
  }
  ctx.out.dec();
  ctx.out.line("}");
}

// ─────────────────────────────────────────────────────────────────────
// Expression printer (returns a string; statements call into this)
// ─────────────────────────────────────────────────────────────────────

const BIN_OP: Partial<Record<Expr["kind"], string>> = {
  Add: "+", Sub: "-", Mul: "*", Div: "/", Mod: "%",
  And: "&&", Or: "||",
  BitAnd: "&", BitOr: "|", BitXor: "^",
  ShiftLeft: "<<", ShiftRight: ">>",
  Eq: "==", Neq: "!=", Lt: "<", Le: "<=", Gt: ">", Ge: ">=",
};

const VEC_BIN_FN: Partial<Record<Expr["kind"], string>> = {
  VecLt: "lessThan", VecLe: "lessThanEqual",
  VecGt: "greaterThan", VecGe: "greaterThanEqual",
  VecEq: "equal", VecNeq: "notEqual",
};

export function expr(e: Expr): string {
  switch (e.kind) {
    case "Var":
      return varRef(e.var);
    case "Const":
      return literal(e.value);
    case "ReadInput": {
      // Inside a `merged_state_helper`, Input reads target the
      // helper's local state struct (`out.X`). Outside, GLSL reads
      // the module-level `in X;` global, so a bare `X` is correct.
      const base = (e.scope === "Input" && currentCtx?.inputVarName)
        ? `${currentCtx.inputVarName}.${member(e.name)}`
        : (e.scope === "Output" ? currentCtx?.builtinOutputs.get(e.name)
          : e.scope !== "Uniform" ? currentCtx?.builtinInputs.get(e.name) : undefined)
          // a built-in read by its semantic, with no entry parameter that declares it
          ?? (e.scope === "Builtin" && currentCtx !== undefined ? glslBuiltin(currentCtx.stage, "in", e.name) : undefined)
          ?? e.name;
      return e.index !== undefined ? `${base}[${expr(e.index)}]` : base;
    }
    case "Call":
      return `${ident(e.fn.signature.name)}(${e.args.map(expr).join(", ")})`;
    case "CallIntrinsic":
      if (e.op.atomic) {
        throw new Error(
          `emitGlsl: atomic intrinsic "${e.op.name}" is not supported on WebGL2 (GLSL ES 3.00). ` +
          `Atomics require WGSL/WebGPU or GLSL ES 3.10+.`,
        );
      }
      // GLSL textureSize is (sampler, lod) — the frontend call carries no
      // lod (base level implied, matching WGSL textureDimensions' default).
      if (e.op.emit.glsl === "textureSize" && e.args.length === 1) {
        return `textureSize(${expr(e.args[0]!)}, 0)`;
      }
      // GLSL ES 3.00 has no fma(): the product and the sum, not fused. (An
      // error-free transform that names fma for exactness of `1 * s - a`
      // gets the same number: 1 * s is exact.)
      if (e.op.name === "fma" && e.args.length === 3) {
        return `((${expr(e.args[0]!)}) * (${expr(e.args[1]!)}) + (${expr(e.args[2]!)}))`;
      }
      if (e.op.emit.glsl === "") {
        throw new Error(`emitGlsl: "${e.op.name}" has no GLSL ES 3.00 form. Use the WGSL/WebGPU target.`);
      }
      // (GLSL's two-argument atan is WGSL's atan2, whatever name the producer of the IR gave it)
      return `${e.op.emit.glsl === "atan2" ? "atan" : e.op.emit.glsl}(${e.args.map(expr).join(", ")})`;
    case "Conditional":
      return `((${expr(e.cond)}) ? (${expr(e.ifTrue)}) : (${expr(e.ifFalse)}))`;
    case "Neg":
      return `(-${expr(e.value)})`;
    case "Not":
      return `(!${expr(e.value)})`;
    case "BitNot":
      return `(~${expr(e.value)})`;
    case "Add":
    case "Sub":
    case "Mul":
    case "Div":
    case "Mod":
    case "MulMatMat":
    case "MulMatVec":
    case "MulVecMat":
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
    case "Ge": {
      // Matrix multiplications use `*` in GLSL, same as scalar/vector — driver dispatches by type.
      const op = BIN_OP[e.kind] ?? "*";
      // GLSL ES has no `%` on floats, and its mod() floors where the IR's Mod truncates.
      if (e.kind === "Mod" && (e.type.kind === "Float" || (e.type.kind === "Vector" && e.type.element.kind === "Float"))) {
        const a = expr(e.lhs), b = expr(e.rhs);
        return `(${a} - ${b} * trunc(${a} / ${b}))`;
      }
      return `(${expr(e.lhs)} ${op} ${expr(e.rhs)})`;
    }
    case "Transpose":
      return `transpose(${expr(e.value)})`;
    case "Inverse":
      return `inverse(${expr(e.value)})`;
    case "Determinant":
      return `determinant(${expr(e.value)})`;
    case "Dot":
      return `dot(${expr(e.lhs)}, ${expr(e.rhs)})`;
    case "Cross":
      return `cross(${expr(e.lhs)}, ${expr(e.rhs)})`;
    case "Length":
      return `length(${expr(e.value)})`;
    case "VecSwizzle":
      return `${expr(e.value)}.${e.comps.join("")}`;
    case "VecItem":
      return `${expr(e.value)}[${expr(e.index)}]`;
    case "MatrixElement":
      return `${expr(e.matrix)}[${expr(e.col)}][${expr(e.row)}]`;
    case "MatrixRow": {
      // Column-major GLSL: a row is built from the c-th element
      // of each column. Reaches this form only when
      // `reverseMatrixOps` left a `MatrixRow` (skipMatrixReversal
      // path); under the default row-major-upload model
      // `MatrixRow` is rewritten into `MatrixCol`, hitting the
      // cheap single-column emit below.
      const m = e.matrix;
      const cols = m.type.kind === "Matrix" ? m.type.cols : 0;
      const rIdx = expr(e.row);
      const t = typeStr(e.type);
      const parts: string[] = [];
      for (let c = 0; c < cols; c++) parts.push(`${expr(m)}[${c}][${rIdx}]`);
      return `${t}(${parts.join(", ")})`;
    }
    case "MatrixCol":
      return `${expr(e.matrix)}[${expr(e.col)}]`;
    case "NewVector":
      return `${typeStr(e.type)}(${e.components.map(expr).join(", ")})`;
    case "NewStruct":
      return `${typeStr(e.type)}(${e.fields.map(expr).join(", ")})`;
    case "NewArray":
      return `${typeStr(e.type)}(${e.elements.map(expr).join(", ")})`;
    case "Bitcast": {
      const scalar = (t: Type): Type => t.kind === "Vector" ? t.element : t;
      const from = scalar(e.value.type), to = scalar(e.type);
      const v = expr(e.value);
      if (from.kind === "Float" && to.kind === "Int") return `${to.signed ? "floatBitsToInt" : "floatBitsToUint"}(${v})`;
      if (from.kind === "Int" && to.kind === "Float") return `${from.signed ? "intBitsToFloat" : "uintBitsToFloat"}(${v})`;
      if (from.kind === "Int" && to.kind === "Int" && from.signed !== to.signed) return `${typeStr(e.type)}(${v})`;
      return v;
    }
    case "NewMatrix":
      return `${typeStr(e.type)}(${e.elements.map(expr).join(", ")})`;
    case "MatrixFromRows":
      // GLSL constructors take columns. Frontend should lower MatrixFromRows
      // to a transpose of MatrixFromCols.
      return `transpose(${typeStr(e.type)}(${e.rows.map(expr).join(", ")}))`;
    case "MatrixFromCols":
      return `${typeStr(e.type)}(${e.cols.map(expr).join(", ")})`;
    case "ConvertMatrix":
    case "Convert": {
      // Exact-fold integer-valued float CONSTANTS converted to int types.
      // Closure holes arrive as f64 numbers and would otherwise print as
      // f32 literals wrapped in a conversion — `u32(4294967295.0f)` — where
      // the f32 literal rounds to 2^32 and the (out-of-range) conversion is
      // implementation-defined. The double still holds the exact integer,
      // so emit it as an integer literal directly.
      if (e.kind === "Convert" && e.type.kind === "Int" && e.value.kind === "Const" && e.value.value.kind === "Float") {
        const v = e.value.value.value;
        if (Number.isInteger(v)) {
          if (!e.type.signed && v >= 0 && v <= 0xffffffff) return `${v}u`;
          if (e.type.signed && v >= -(2 ** 31) && v <= 2 ** 31 - 1) return `${v}`;
        }
      }
      return `${typeStr(e.type)}(${expr(e.value)})`;
    }
    case "VecAny":
      return `any(${expr(e.value)})`;
    case "VecAll":
      return `all(${expr(e.value)})`;
    case "VecLt":
    case "VecLe":
    case "VecGt":
    case "VecGe":
    case "VecEq":
    case "VecNeq":
      return `${VEC_BIN_FN[e.kind]}(${expr(e.lhs)}, ${expr(e.rhs)})`;
    case "Field": {
      const place = storagePlace(e);
      if (place !== undefined) return storageLoad(place.name, place.off, place.type);
      return `${expr(e.target)}.${member(e.name)}`;
    }
    case "Item": {
      const place = storagePlace(e);
      if (place !== undefined) return storageLoad(place.name, place.off, place.type);
      return `${expr(e.target)}[${expr(e.index)}]`;
    }
    case "DebugPrintf":
      // GLSL has no printf; lower to a noop comment.
      return `/* debugPrintf */ 0`;
  }
}

export function lexpr(l: LExpr): string {
  switch (l.kind) {
    case "LVar":
      return varRef(l.var);
    case "LField":
      return `${lexpr(l.target)}.${member(l.name)}`;
    case "LItem":
      return `${lexpr(l.target)}[${expr(l.index)}]`;
    case "LSwizzle":
      return `${lexpr(l.target)}.${l.comps.join("")}`;
    case "LMatrixElement":
      return `${lexpr(l.matrix)}[${expr(l.col)}][${expr(l.row)}]`;
    case "LInput": {
      const base = (l.scope === "Input" && currentCtx?.inputVarName)
        ? `${currentCtx.inputVarName}.${member(l.name)}`
        : (l.scope === "Output" && currentCtx?.outLocal)
          ? `${currentCtx.outLocal}.${member(l.name)}`
          : (l.scope === "Output" ? currentCtx?.builtinOutputs.get(l.name) : undefined) ?? l.name;
      return l.index !== undefined ? `${base}[${expr(l.index)}]` : base;
    }
  }
}

function rexpr(r: RExpr): string {
  if (r.kind === "Expr") return expr(r.value);
  return `${typeStr(r.arrayType)}(${r.values.map(expr).join(", ")})`;
}

function varRef(v: Var): string {
  return ident(v.name);
}

function literal(l: Literal): string {
  switch (l.kind) {
    case "Bool":
      return l.value ? "true" : "false";
    case "Int":
      return l.signed ? `${l.value | 0}` : `${l.value >>> 0}u`;
    case "Float":
      return formatFloat(l.value);
    case "Null":
      return "0"; // sampler defaults — should be replaced by upstream legalisation
  }
}

function formatFloat(n: number): string {
  if (!Number.isFinite(n)) {
    return n === Infinity ? "(1.0/0.0)" : n === -Infinity ? "(-1.0/0.0)" : "(0.0/0.0)";
  }
  // Always a decimal point or an exponent, so GLSL parses it as a float
  // (large integral values print in exponent form, `3e+38`, which takes no `.0`).
  const s = `${n}`;
  return /[.eE]/.test(s) ? s : `${s}.0`;
}

// ─────────────────────────────────────────────────────────────────────
// Type printer
// ─────────────────────────────────────────────────────────────────────

function typeStr(t: Type): string {
  switch (t.kind) {
    case "Void": return "void";
    case "Bool": return "bool";
    case "Int":  return t.signed ? "int" : "uint";
    case "Float": return "float";
    case "Vector": {
      const dim = t.dim;
      switch (t.element.kind) {
        case "Bool":  return `bvec${dim}`;
        case "Int":   return t.element.signed ? `ivec${dim}` : `uvec${dim}`;
        case "Float": return `vec${dim}`;
        default:      throw new Error(`unsupported vector element ${t.element.kind}`);
      }
    }
    case "Matrix": {
      // GLSL matN means matNxN; matRxC has rows R cols C — note GLSL convention is matCxR (cols×rows).
      // We use mat<cols>x<rows> for non-square and matN for square.
      if (t.rows === t.cols) return `mat${t.rows}`;
      return `mat${t.cols}x${t.rows}`;
    }
    case "Array":
      return t.length === "runtime"
        ? `${typeStr(t.element)}[]`
        : `${typeStr(t.element)}[${t.length}]`;
    case "Struct":
      return t.name;
    case "Sampler":
      return samplerTypeStr(t);
    case "Texture":
      // GLSL combines sampler+texture into one symbol — Texture without a
      // companion sampler isn't a valid GLSL type. Upstream legalisation
      // should have folded textures into Samplers before we got here.
      return samplerTypeStr({
        target: t.arrayed && t.target === "2D" ? "2DArray" : t.target,
        sampled: t.sampled,
        comparison: t.comparison === true,
      });
    case "StorageTexture":
      throw new Error(
        `emitGlsl: storage textures (texture_storage_*) are not supported on ` +
        `WebGL2 (GLSL ES 3.00). Use the WGSL/WebGPU target.`,
      );
    case "AtomicI32": return "int";
    case "AtomicU32": return "uint";
    case "Intrinsic":
      throw new Error(`emitGlsl: unresolved intrinsic type "${t.name}"`);
  }
}

function samplerTypeStr(t: { target: string; sampled: { kind: "Float" } | { kind: "Int"; signed: boolean }; comparison: boolean }): string {
  if (t.target === "2DMS" || t.target === "2DMSArray") {
    throw new Error(
      `emitGlsl: multisampled samplers (target=${t.target}) are not supported on ` +
      `WebGL2 (GLSL ES 3.00). Use the WGSL/WebGPU target.`,
    );
  }
  const prefix = t.sampled.kind === "Float"
    ? ""
    : t.sampled.signed ? "i" : "u";
  const targetStr =
    t.target === "1D" ? "1D" :
    t.target === "2D" ? "2D" :
    t.target === "3D" ? "3D" :
    t.target === "Cube" ? "Cube" :
    t.target === "2DArray" ? "2DArray" :
    t.target === "CubeArray" ? "CubeArray" :
    t.target;
  return `${prefix}sampler${targetStr}${t.comparison ? "Shadow" : ""}`;
}

// Used by tests / debugging.
export const _internal = { typeStr, expr, lexpr, literal };
