// WGSL syntax tree → IR Module: gives every expression its type (WGSL's
// rules: abstract numbers take the type their context asks for, `let`
// takes its initialiser's, built-ins and operators resolve by argument
// type) and maps WGSL's module-scope declarations onto the IR's values.
// docs/WGSL-FRONTEND.md describes the mapping.
//
// Matrices. WGSL text is in the target's convention; the IR keeps the
// transpose and `reverseMatrixOps` converts on the way out. Inside a
// function every matrix operation is therefore written the other way
// round here, so that the pass gives the source's operation back:
//
//   M * v        → MulVecMat(v, M)          A * B   → MulMatMat(B, A)
//   v * M        → MulMatVec(M, v)          m[c]    → MatrixRow(m, c)
//   matCxR(cols) → MatrixFromRows(cols)
//
// Module-scope initialisers are not visited by that pass and stay literal.

import type {
  BuiltinSemantic, EntryDecoration, EntryDef, EntryParameter, Expr, FunctionRef, FunctionSignature,
  IntrinsicRef, LExpr, Literal, Module, ParamDecoration, Parameter, SampledType, SamplerTarget, Stage,
  Stmt, StorageAccess, StorageTextureFormat, StructField, SwitchCase, Type, UniformDecl, ValueDef, Var, VecComp,
} from "../ir/index.js";
import { Tbool, Tf32, Ti32, Tu32, Tvoid, Vec } from "../ir/index.js";
import { WgslSyntaxError } from "./lex.js";
import type { Attr, DeclAst, ExprAst, StmtAst, StructMemberAst, TypeAst } from "./parse.js";
import { parseWgslSource } from "./parse.js";
import { COMPONENTWISE, CONST_FOLD, INTEGER_TOO, wgslIntrinsic } from "./builtins.js";

export interface ParseWgslOptions {
  /** Values of `override` declarations, by name. One without a value here takes its default. */
  readonly overrides?: Readonly<Record<string, number | boolean>>;
  /** Name used in messages. */
  readonly label?: string;
  /**
   * Keep only these entry points (and what they use). A module with several
   * entries of one stage needs this before `compileModule`, which fuses
   * same-stage entries.
   */
  readonly entryPoints?: readonly string[];
}

// ───────────────────────────── types ─────────────────────────────

type VecT = Extract<Type, { kind: "Vector" }>;
type MatT = Extract<Type, { kind: "Matrix" }>;
type StructT = Extract<Type, { kind: "Struct" }>;
type Dim = 2 | 3 | 4;

function typeEq(a: Type, b: Type): boolean {
  if (a.kind !== b.kind) return false;
  switch (a.kind) {
    case "Int": return a.signed === (b as typeof a).signed;
    case "Vector": return a.dim === (b as VecT).dim && typeEq(a.element, (b as VecT).element);
    case "Matrix": return a.rows === (b as MatT).rows && a.cols === (b as MatT).cols;
    case "Array": return a.length === (b as typeof a).length && typeEq(a.element, (b as typeof a).element);
    case "Struct": return a.name === (b as StructT).name;
    default: return true;
  }
}
const isScalar = (t: Type): boolean => t.kind === "Bool" || t.kind === "Int" || t.kind === "Float";
/** The scalar a value is made of. */
const scalarOf = (t: Type): Type => t.kind === "Vector" || t.kind === "Matrix" ? t.element : t;
const typeName = (t: Type): string => {
  switch (t.kind) {
    case "Int": return t.signed ? "i32" : "u32";
    case "Float": return "f32";
    case "Vector": return `vec${t.dim}<${typeName(t.element)}>`;
    case "Matrix": return `mat${t.cols}x${t.rows}<f32>`;
    case "Array": return `array<${typeName(t.element)}${t.length === "runtime" ? "" : `, ${t.length}`}>`;
    case "Struct": return t.name;
    default: return t.kind.toLowerCase();
  }
};

// ───────────────────────────── values ─────────────────────────────

/** A value still of an abstract numeric type: a number, or a vector of them. Always constant. */
interface Abs { readonly abs: true; readonly float: boolean; readonly v: number | readonly number[] }
/** What an expression lowers to. */
type Val = Abs | { readonly abs?: undefined; readonly e: Expr };

const lit = (type: Type, n: number | boolean): Expr => {
  let value: Literal;
  if (type.kind === "Bool") value = { kind: "Bool", value: Boolean(n) };
  else if (type.kind === "Float") value = { kind: "Float", value: Number(n) };
  else if (type.kind === "Int") value = { kind: "Int", signed: type.signed, value: type.signed ? Number(n) | 0 : Number(n) >>> 0 };
  else throw new Error(`no literal of type ${type.kind}`);
  return { kind: "Const", value, type };
};

function zeroValue(t: Type): Expr {
  switch (t.kind) {
    case "Bool": return lit(t, false);
    case "Int": case "Float": return lit(t, 0);
    case "Vector": return { kind: "NewVector", components: [zeroValue(t.element)], type: t };
    case "Matrix": return { kind: "NewMatrix", elements: Array.from({ length: t.rows * t.cols }, () => zeroValue(t.element)), type: t };
    case "Array":
      if (t.length === "runtime") break;
      return { kind: "NewArray", elements: Array.from({ length: t.length }, () => zeroValue(t.element)), type: t };
    case "Struct": return { kind: "NewStruct", fields: t.fields.map((f) => zeroValue(f.type)), type: t };
    default: break;
  }
  throw new Error(`a value of type ${typeName(t)} has no zero value`);
}

/** The constant an IR expression is, if it is one of a scalar type. */
function evalConst(e: Expr): number | boolean | undefined {
  const wrap = (n: number): number =>
    e.type.kind === "Int" ? (e.type.signed ? n | 0 : n >>> 0) : e.type.kind === "Float" ? Math.fround(n) : n;
  const num = (x: Expr): number | undefined => { const v = evalConst(x); return typeof v === "number" ? v : undefined; };
  const two = (l: Expr, r: Expr, f: (a: number, b: number) => number | boolean | undefined): number | boolean | undefined => {
    const a = num(l), b = num(r);
    if (a === undefined || b === undefined) return undefined;
    const v = f(a, b);
    return typeof v === "number" ? wrap(v) : v;
  };
  switch (e.kind) {
    case "Const": return e.value.kind === "Null" ? undefined : e.value.value;
    case "Neg": { const v = num(e.value); return v === undefined ? undefined : wrap(-v); }
    case "BitNot": { const v = num(e.value); return v === undefined ? undefined : wrap(~v); }
    case "Not": { const v = evalConst(e.value); return typeof v === "boolean" ? !v : undefined; }
    case "Convert": {
      const v = evalConst(e.value);
      if (v === undefined) return undefined;
      if (e.type.kind === "Bool") return Boolean(v);
      if (e.type.kind === "Int") return wrap(Math.trunc(Number(v)));
      return e.type.kind === "Float" ? wrap(Number(v)) : undefined;
    }
    case "Add": return two(e.lhs, e.rhs, (a, b) => a + b);
    case "Sub": return two(e.lhs, e.rhs, (a, b) => a - b);
    case "Mul": return two(e.lhs, e.rhs, (a, b) => e.type.kind === "Int" ? Math.imul(a, b) : a * b);
    case "Div": return two(e.lhs, e.rhs, (a, b) => e.type.kind === "Int" ? (b === 0 ? undefined : Math.trunc(a / b)) : a / b);
    case "Mod": return two(e.lhs, e.rhs, (a, b) => b === 0 ? undefined : a % b);
    case "BitAnd": return two(e.lhs, e.rhs, (a, b) => a & b);
    case "BitOr": return two(e.lhs, e.rhs, (a, b) => a | b);
    case "BitXor": return two(e.lhs, e.rhs, (a, b) => a ^ b);
    case "ShiftLeft": return two(e.lhs, e.rhs, (a, b) => a << b);
    case "ShiftRight": return two(e.lhs, e.rhs, (a, b) => e.type.kind === "Int" && !e.type.signed ? a >>> b : a >> b);
    case "CallIntrinsic": {
      const f = e.op.name === "min" ? Math.min : e.op.name === "max" ? Math.max : undefined;
      return f === undefined || e.args.length !== 2 ? undefined : two(e.args[0]!, e.args[1]!, f);
    }
    default: return undefined;
  }
}

// ───────────────────────────── names ─────────────────────────────

// Names the emitters use themselves in every function.
const EMITTER_NAMES = [
  "in", "out", "_out_",
  "position", "vertex_index", "instance_index", "front_facing", "sample_index", "sample_mask", "frag_depth",
  "global_invocation_id", "local_invocation_id", "local_invocation_index", "workgroup_id", "num_workgroups",
];

// Words that are free in WGSL and taken in GLSL ES 3.00 (keywords, reserved
// words, types, built-in functions). The GLSL emitter writes names as they
// are, so a declaration of one of these gets another name here.
const GLSL_WORDS = new Set(`
  attribute const uniform varying layout centroid flat smooth break continue do for while switch case default if
  else in out inout float int void bool true false invariant discard return mat2 mat3 mat4 mat2x2 mat2x3 mat2x4
  mat3x2 mat3x3 mat3x4 mat4x2 mat4x3 mat4x4 vec2 vec3 vec4 ivec2 ivec3 ivec4 bvec2 bvec3 bvec4 uint uvec2 uvec3
  uvec4 lowp mediump highp precision sampler2D sampler3D samplerCube sampler2DShadow samplerCubeShadow
  sampler2DArray sampler2DArrayShadow isampler2D isampler3D isamplerCube isampler2DArray usampler2D usampler3D
  usamplerCube usampler2DArray struct coherent volatile restrict readonly writeonly resource atomic_uint
  noperspective patch sample subroutine common partition active asm class union enum typedef template this goto
  inline noinline public static extern external interface long short double half fixed unsigned superp input
  output hvec2 hvec3 hvec4 dvec2 dvec3 dvec4 fvec2 fvec3 fvec4 sampler3DRect filter sizeof cast namespace using
  buffer shared main
  radians degrees sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh pow exp log exp2 log2 sqrt
  inversesqrt abs sign floor trunc round roundEven ceil fract mod modf min max clamp mix step smoothstep isnan
  isinf floatBitsToInt floatBitsToUint intBitsToFloat uintBitsToFloat packSnorm2x16 unpackSnorm2x16
  packUnorm2x16 unpackUnorm2x16 packHalf2x16 unpackHalf2x16 length distance dot cross normalize faceforward
  reflect refract matrixCompMult outerProduct transpose determinant inverse lessThan lessThanEqual greaterThan
  greaterThanEqual equal notEqual any all not textureSize texture textureProj textureLod textureOffset
  texelFetch texelFetchOffset textureProjOffset textureLodOffset textureProjLod textureProjLodOffset
  textureGrad textureGradOffset textureProjGrad textureProjGradOffset dFdx dFdy fwidth
`.split(/\s+/).filter((w) => w.length > 0));

/** `name` as the IR has it: the same, unless GLSL keeps that word for itself. */
const irName = (name: string): string => GLSL_WORDS.has(name) || name.startsWith("gl_") ? `${name}_` : name;

// ───────────────────────────── scopes ─────────────────────────────

type Sym =
  /** A value that is what it is wherever the name stands: constants, entry parameters, resources. */
  | { readonly k: "val"; readonly v: Val }
  | { readonly k: "var"; readonly var: Var; readonly global: boolean }
  /** A struct that exists only as its members (WGSL name → value, in the struct's order): a uniform buffer, a struct of entry inputs. */
  | { readonly k: "fields"; readonly type: StructT; readonly fields: ReadonlyMap<string, Expr> }
  | { readonly k: "storage"; readonly name: string; readonly layout: Type; readonly access: "read" | "read_write"; readonly var: Var }
  /** The local an entry builds its result in, when it only ever assigns whole members (see lowerEntry). */
  | { readonly k: "out" };

interface StructInfo {
  readonly type: StructT;
  /** WGSL member name → IR member name. */
  readonly member: ReadonlyMap<string, string>;
  readonly members: readonly StructMemberAst[];
}

interface FnInfo {
  readonly ref: FunctionRef;
}

interface OutputInfo { readonly name: string; readonly type: Type }

interface EntryCtx {
  readonly stage: Stage;
  /** A single decorated return value. */
  readonly single?: OutputInfo;
  /** A returned struct: WGSL member → output. */
  readonly struct?: { readonly type: StructT; readonly outputs: ReadonlyMap<string, OutputInfo> };
}

interface FnCtx {
  readonly name: string;
  readonly returnType: Type;
  readonly entry?: EntryCtx;
  scopes: Map<string, Sym>[];
  /** Names of locals visible at this point (IR names). */
  visible: Set<string>[];
  /** False once the body does something a caller could observe besides its value. */
  pure: boolean;
  /** Name of the entry's output local in the source, when it is lowered to output writes. */
  outVar?: string;
  /** Names of declarations dropped because nothing reads them. */
  dropped: Set<string>;
}

const BUILTINS: Record<string, BuiltinSemantic> = Object.fromEntries([
  "position", "vertex_index", "instance_index", "front_facing", "sample_index", "sample_mask", "frag_depth",
  "global_invocation_id", "local_invocation_id", "local_invocation_index", "workgroup_id", "num_workgroups",
].map((b) => [b, b as BuiltinSemantic]));

const STORAGE_FORMATS = new Set<string>([
  "rgba8unorm", "rgba8snorm", "rgba8uint", "rgba8sint", "rgba16uint", "rgba16sint", "rgba16float",
  "r32uint", "r32sint", "r32float", "rg32uint", "rg32sint", "rg32float",
  "rgba32uint", "rgba32sint", "rgba32float", "bgra8unorm",
]);

const ARITH: Record<string, "Add" | "Sub" | "Mul" | "Div" | "Mod"> = { "+": "Add", "-": "Sub", "*": "Mul", "/": "Div", "%": "Mod" };
const BITS: Record<string, "BitAnd" | "BitOr" | "BitXor"> = { "&": "BitAnd", "|": "BitOr", "^": "BitXor" };
const COMPARE: Record<string, ["Eq" | "Neq" | "Lt" | "Le" | "Gt" | "Ge", "VecEq" | "VecNeq" | "VecLt" | "VecLe" | "VecGt" | "VecGe"]> = {
  "==": ["Eq", "VecEq"], "!=": ["Neq", "VecNeq"], "<": ["Lt", "VecLt"], "<=": ["Le", "VecLe"], ">": ["Gt", "VecGt"], ">=": ["Ge", "VecGe"],
};

// ───────────────────────────── the front end ─────────────────────────────

export function parseWgsl(source: string, options: ParseWgslOptions = {}): Module {
  return new Lowerer(source, options).run();
}

class Lowerer {
  private readonly decls: DeclAst[];
  private readonly declByName = new Map<string, DeclAst>();
  private readonly structs = new Map<string, StructInfo>();
  private readonly globals = new Map<string, Sym>();
  private readonly fns = new Map<string, FnInfo>();
  /** Declarations being resolved, to report a cycle instead of overflowing the stack. */
  private readonly resolving = new Set<string>();
  /** Names a local may not take: module-scope names, uniform members, the emitters' own. */
  private readonly taken = new Set<string>(EMITTER_NAMES);

  private readonly uniforms: ValueDef[] = [];
  private readonly resources: ValueDef[] = [];
  private readonly buffers: ValueDef[] = [];
  private readonly constants: ValueDef[] = [];
  private readonly variables: ValueDef[] = [];
  private readonly functions: ValueDef[] = [];
  private readonly entries: ValueDef[] = [];

  /** The function being lowered; undefined at module scope. */
  private fn: FnCtx | undefined;

  constructor(private readonly source: string, private readonly options: ParseWgslOptions) {
    this.decls = parseWgslSource(source, options.label);
  }

  private fail(message: string, pos: number): never {
    throw new WgslSyntaxError(message, this.source, pos, this.options.label);
  }

  run(): Module {
    for (const d of this.decls) {
      if (this.declByName.has(d.name)) this.fail(`'${d.name}' is declared twice`, d.pos);
      this.declByName.set(d.name, d);
      this.taken.add(irName(d.name));
    }
    for (const d of this.decls) {
      if (d.kind === "Struct") this.struct(d.name, d.pos);
      else if (d.kind === "Alias") this.type(d.type);
    }
    // resources first: their members' names are taken before any function picks names for its locals
    for (const d of this.decls) if (d.kind === "Var") this.global(d.name, d.pos);
    for (const d of this.decls) if (d.kind === "Const" || d.kind === "Override") this.global(d.name, d.pos);
    const wanted = this.options.entryPoints;
    const stageOf = (d: DeclAst): Stage | undefined =>
      d.attrs.some((a) => a.name === "vertex") ? "vertex" : d.attrs.some((a) => a.name === "fragment") ? "fragment"
      : d.attrs.some((a) => a.name === "compute") ? "compute" : undefined;
    if (wanted !== undefined) {
      for (const name of wanted) {
        const d = this.declByName.get(name);
        if (d === undefined || d.kind !== "Fn" || stageOf(d) === undefined) throw new Error(`${this.options.label ?? "wgsl"}: no entry point '${name}'`);
      }
    }
    for (const d of this.decls) {
      if (d.kind !== "Fn") continue;
      const stage = stageOf(d);
      if (stage === undefined) { if (wanted === undefined) this.function(d.name, d.pos); }
      else if (wanted === undefined || wanted.includes(d.name)) this.entry(d, stage);
    }
    return {
      types: [],
      values: [...this.uniforms, ...this.resources, ...this.buffers, ...this.constants, ...this.variables, ...this.functions, ...this.entries],
    };
  }

  // ── types ──────────────────────────────────────────────────────────

  private struct(name: string, pos: number): StructInfo {
    const have = this.structs.get(name);
    if (have !== undefined) return have;
    const d = this.declByName.get(name);
    if (d === undefined || d.kind !== "Struct") return this.fail(`unknown type '${name}'`, pos);
    if (this.resolving.has(name)) this.fail(`'${name}' contains itself`, pos);
    this.resolving.add(name);
    const member = new Map<string, string>();
    const fields: StructField[] = [];
    for (const m of d.members) {
      for (const a of m.attrs) {
        if (a.name === "align" || a.name === "size") this.fail(`@${a.name} on a struct member is not supported: the IR lays structs out by WGSL's default rules only`, a.pos);
      }
      member.set(m.name, irName(m.name));
      fields.push({ name: irName(m.name), type: this.type(m.type) });
    }
    this.resolving.delete(name);
    const info: StructInfo = { type: { kind: "Struct", name: irName(name), fields }, member, members: d.members };
    this.structs.set(name, info);
    return info;
  }

  private structOf(t: StructT): StructInfo {
    for (const s of this.structs.values()) if (s.type.name === t.name) return s;
    throw new Error(`struct ${t.name} is not of this module`);
  }

  /** A template argument that must be a type. */
  private typeArg(a: TypeAst | ExprAst | undefined, pos: number): Type {
    if (a === undefined) return this.fail("missing type argument", pos);
    if ("kind" in a) {
      if (a.kind !== "Ident") return this.fail("expected a type", a.pos);
      return this.type({ name: a.name, args: [], pos: a.pos });
    }
    return this.type(a);
  }
  private nameArg(a: TypeAst | ExprAst | undefined, pos: number): string {
    if (a !== undefined && "kind" in a && a.kind === "Ident") return a.name;
    return this.fail("expected a name", a?.pos ?? pos);
  }

  private type(t: TypeAst): Type {
    const n = t.name;
    switch (n) {
      case "bool": return Tbool;
      case "i32": return Ti32;
      case "u32": return Tu32;
      case "f32": return Tf32;
      case "f16": return this.fail("f16 is not supported: the IR's floats are 32 bits wide", t.pos);
      case "sampler": return { kind: "Sampler", target: "2D", sampled: { kind: "Float" }, comparison: false };
      case "sampler_comparison": return { kind: "Sampler", target: "2D", sampled: { kind: "Float" }, comparison: true };
      case "array": {
        const element = this.typeArg(t.args[0], t.pos);
        const size = t.args[1];
        if (size === undefined) return { kind: "Array", element, length: "runtime" };
        if (!("kind" in size)) return this.fail("expected an array size", size.pos);
        return { kind: "Array", element, length: this.constInt(size) };
      }
      case "atomic": {
        const inner = this.typeArg(t.args[0], t.pos);
        if (inner.kind !== "Int") return this.fail("atomic<T>: T is i32 or u32", t.pos);
        return inner.signed ? { kind: "AtomicI32" } : { kind: "AtomicU32" };
      }
      case "ptr": return this.fail("pointer types (ptr<…>) are not supported: the IR has no pointers", t.pos);
      default: break;
    }
    let m = /^vec([234])([fiu]?)$/.exec(n);
    if (m) {
      const el = m[2] === "f" ? Tf32 : m[2] === "i" ? Ti32 : m[2] === "u" ? Tu32 : this.typeArg(t.args[0], t.pos);
      return Vec(el, Number(m[1]) as Dim);
    }
    m = /^mat([234])x([234])(f?)$/.exec(n);
    if (m) {
      if (m[3] !== "f" && this.typeArg(t.args[0], t.pos).kind !== "Float") this.fail("matrices are of f32", t.pos);
      // WGSL's matCxR has C columns of R components, and so does the IR's Matrix(rows R, cols C) when emitted.
      return { kind: "Matrix", element: Tf32, rows: Number(m[2]) as Dim, cols: Number(m[1]) as Dim };
    }
    m = /^texture_(storage_|depth_|multisampled_|depth_multisampled_)?(1d|2d|3d|cube)(_array)?$/.exec(n);
    if (m) {
      const target = ({ "1d": "1D", "2d": "2D", "3d": "3D", cube: "Cube" } as const)[m[2] as "1d"] as SamplerTarget;
      const arrayed = m[3] !== undefined;
      if (m[1] === "storage_") {
        const format = this.nameArg(t.args[0], t.pos);
        if (!STORAGE_FORMATS.has(format)) this.fail(`storage texture format '${format}' is not one the IR knows`, t.pos);
        const access = t.args[1] === undefined ? "write" : this.nameArg(t.args[1], t.pos);
        if (access !== "read" && access !== "write" && access !== "read_write") this.fail(`unknown access mode '${access}'`, t.pos);
        return { kind: "StorageTexture", target, format: format as StorageTextureFormat, access: access as StorageAccess, arrayed };
      }
      if (m[1] === "depth_multisampled_") this.fail("texture_depth_multisampled_2d is not supported: the IR cannot say both", t.pos);
      if (m[1] === "depth_") return { kind: "Texture", target, sampled: { kind: "Float" }, arrayed, multisampled: false, comparison: true };
      const el = this.typeArg(t.args[0], t.pos);
      const sampled: SampledType = el.kind === "Int" ? { kind: "Int", signed: el.signed } : { kind: "Float" };
      return { kind: "Texture", target, sampled, arrayed, multisampled: m[1] === "multisampled_" };
    }
    const d = this.declByName.get(n);
    if (d?.kind === "Alias") {
      if (this.resolving.has(n)) this.fail(`alias '${n}' names itself`, t.pos);
      this.resolving.add(n);
      const r = this.type(d.type);
      this.resolving.delete(n);
      return r;
    }
    return this.struct(n, t.pos).type;
  }

  private constInt(e: ExprAst): number {
    const v = this.expr(e);
    const n = v.abs ? v.v : evalConst(v.e);
    if (typeof n !== "number" || !Number.isInteger(n)) return this.fail("expected a constant integer", e.pos);
    return n;
  }

  // ── abstract numbers ───────────────────────────────────────────────

  /** `v` as an IR expression; an abstract number takes `want`'s scalar type (else i32 / f32). */
  private conc(v: Val, want?: Type): Expr {
    if (!v.abs) return v.e;
    let s = want === undefined ? undefined : scalarOf(want);
    if (s === undefined || (s.kind !== "Int" && s.kind !== "Float") || (v.float && s.kind !== "Float")) s = v.float ? Tf32 : Ti32;
    if (typeof v.v === "number") return lit(s, v.v);
    return { kind: "NewVector", components: v.v.map((c) => lit(s!, c)), type: Vec(s, v.v.length as Dim) };
  }

  /** Brings two operands to one scalar type: an abstract one takes the other's. */
  private pair(a: Val, b: Val): [Expr, Expr] | undefined {
    if (a.abs && b.abs) return undefined;
    if (a.abs) { const eb = this.conc(b); return [this.conc(a, eb.type), eb]; }
    const ea = this.conc(a);
    return [ea, this.conc(b, ea.type)];
  }

  private absOp(a: Abs, b: Abs, float: boolean, f: (x: number, y: number) => number): Abs {
    const at = (v: Abs, i: number): number => typeof v.v === "number" ? v.v : v.v[i]!;
    const n = typeof a.v !== "number" ? a.v.length : typeof b.v !== "number" ? b.v.length : 0;
    return { abs: true, float, v: n === 0 ? f(at(a, 0), at(b, 0)) : Array.from({ length: n }, (_, i) => f(at(a, i), at(b, i))) };
  }

  // ── names and scopes ───────────────────────────────────────────────

  private lookup(name: string, pos: number): Sym {
    const f = this.fn;
    if (f !== undefined) {
      for (let i = f.scopes.length - 1; i >= 0; i--) {
        const s = f.scopes[i]!.get(name);
        if (s !== undefined) return s;
      }
    }
    return this.global(name, pos);
  }

  /**
   * A scope of names. `bare` is a block that stands on its own (`{ … }`):
   * the IR has no statement for it and the emitters write its statements
   * into the enclosing block, so its locals keep their names taken there.
   */
  private scoped<T>(body: () => T, bare = false): T {
    const f = this.fn!;
    f.scopes.push(new Map());
    if (!bare) f.visible.push(new Set());
    try { return body(); } finally { f.scopes.pop(); if (!bare) f.visible.pop(); }
  }

  /**
   * Declares a local. It gets another name when its own shadows a local or
   * parameter still in scope, or is one a module-scope declaration, a uniform
   * member or an emitter uses: the emitted name would resolve to that instead.
   */
  private local(name: string, type: Type, mutable: boolean): Var {
    const f = this.fn!;
    const seen = (n: string): boolean => this.taken.has(n) || f.visible.some((s) => s.has(n));
    let ir = irName(name);
    for (let i = 1; seen(ir); i++) ir = `${irName(name)}_${i}`;
    const v: Var = { name: ir, type, mutable };
    f.visible[f.visible.length - 1]!.add(ir);
    f.scopes[f.scopes.length - 1]!.set(name, { k: "var", var: v, global: false });
    return v;
  }

  // ── module-scope declarations ──────────────────────────────────────

  private global(name: string, pos: number): Sym {
    const have = this.globals.get(name);
    if (have !== undefined) return have;
    const d = this.declByName.get(name);
    if (d === undefined || d.kind === "Fn" || d.kind === "Struct" || d.kind === "Alias") return this.fail(`unknown name '${name}'`, pos);
    if (this.resolving.has(name)) this.fail(`'${name}' depends on itself`, pos);
    this.resolving.add(name);
    // (a function may be half way through its body when it names this)
    const fn = this.fn;
    this.fn = undefined;
    const sym = d.kind === "Var" ? this.globalVar(d) : this.globalConst(d);
    this.fn = fn;
    this.resolving.delete(name);
    this.globals.set(name, sym);
    return sym;
  }

  private globalConst(d: DeclAst & { kind: "Const" | "Override" }): Sym {
    const declared = d.type === undefined ? undefined : this.type(d.type);
    let v: Val;
    const given = d.kind === "Override" ? this.options.overrides?.[d.name] : undefined;
    if (given !== undefined) {
      // the type an override has: its own, else its default's
      const t = declared ?? (d.init === undefined ? undefined : this.conc(this.expr(d.init)).type) ?? (typeof given === "boolean" ? Tbool : Tf32);
      if (!isScalar(t)) return this.fail(`override '${d.name}' is not of a scalar type`, d.pos);
      v = { e: lit(t, given) };
    } else if (d.init !== undefined) {
      v = this.expr(d.init);
    } else {
      return this.fail(`override '${d.name}' has no default: give it a value in options.overrides`, d.pos);
    }
    if (v.abs && declared === undefined && d.kind === "Const") return { k: "val", v };
    const e = this.coerce(v, declared, d.pos);
    // A scalar is written out where it is used: loop bounds and array sizes then read as numbers.
    if (isScalar(e.type)) {
      const c = evalConst(e);
      if (c !== undefined) return { k: "val", v: { e: lit(e.type, c) } };
    }
    const name = irName(d.name);
    this.constants.push({ kind: "Constant", name, varType: e.type, init: { kind: "Expr", value: e } });
    return { k: "val", v: { e: { kind: "Var", var: { name, type: e.type, mutable: false }, type: e.type } } };
  }

  private binding(d: DeclAst): { group: number; slot: number } {
    const one = (name: string): number => {
      const a = d.attrs.find((x) => x.name === name);
      if (a === undefined || a.args[0] === undefined) return this.fail(`'${d.name}' needs @${name}(…)`, d.pos);
      return this.constInt(a.args[0]);
    };
    return { group: one("group"), slot: one("binding") };
  }

  private globalVar(d: DeclAst & { kind: "Var" }): Sym {
    const space = d.template[0];
    const name = irName(d.name);
    if (space === "workgroup") {
      return this.fail(`var<workgroup> ('${d.name}') is not supported: the IR has no variables shared by a workgroup`, d.pos);
    }
    if (space === "private") {
      const declared = d.type === undefined ? undefined : this.type(d.type);
      const init = d.init === undefined ? undefined : this.coerce(this.expr(d.init), declared, d.pos);
      const type = declared ?? init?.type ?? this.fail(`'${d.name}' needs a type`, d.pos);
      this.variables.push({ kind: "Variable", name, varType: type, ...(init ? { init } : {}) });
      return { k: "var", var: { name, type, mutable: true }, global: true };
    }
    if (d.type === undefined) return this.fail(`'${d.name}' needs a type`, d.pos);
    const type = this.type(d.type);
    const binding = this.binding(d);
    if (space === "uniform") {
      // One block a buffer, named like the variable; its members are the IR's uniforms.
      const decls: UniformDecl[] = [];
      // (no `__` in the names: GLSL keeps such names for itself)
      const base = name.replace(/_+$/, "");
      const add = (member: string, t: Type): Expr => {
        const u = member === name || member.startsWith(`${base}_`) ? member : `${base}_${member.replace(/^_+/, "")}`;
        if (this.taken.has(u) && u !== name) this.fail(`uniform member '${d.name}.${member}' needs the name '${u}', which the module already uses`, d.pos);
        this.taken.add(u);
        decls.push({ name: u, type: t, group: binding.group, slot: binding.slot, buffer: name, keep: true });
        return { kind: "ReadInput", scope: "Uniform", name: u, type: t };
      };
      let sym: Sym;
      if (type.kind === "Struct") {
        const info = this.structOf(type);
        const fields = new Map<string, Expr>();
        for (const [wgsl, ir] of info.member) fields.set(wgsl, add(ir, type.fields.find((f) => f.name === ir)!.type));
        sym = { k: "fields", type, fields };
      } else {
        sym = { k: "val", v: { e: add(`${base}_value`, type) } };
      }
      this.uniforms.push({ kind: "Uniform", uniforms: decls });
      return sym;
    }
    if (space === "storage") {
      const access = d.template[1] ?? "read";
      if (access !== "read" && access !== "read_write") this.fail(`unknown access mode '${access}'`, d.pos);
      this.buffers.push({ kind: "StorageBuffer", binding, name, layout: type, access: access as "read" | "read_write", keep: true, fixedAccess: true });
      // (one Var a buffer: passes tell variables apart by identity)
      return { k: "storage", name, layout: type, access: access as "read" | "read_write", var: { name, type, mutable: true } };
    }
    if (space !== undefined) return this.fail(`var<${space}> is not supported`, d.pos);
    if (type.kind !== "Texture" && type.kind !== "StorageTexture" && type.kind !== "Sampler") {
      return this.fail(`'${d.name}': a module-scope var without an address space is a texture or a sampler`, d.pos);
    }
    this.resources.push({ kind: "Sampler", binding, name, type, keep: true });
    return { k: "val", v: { e: { kind: "ReadInput", scope: "Uniform", name, type } } };
  }

  // ── functions ──────────────────────────────────────────────────────

  private function(name: string, pos: number): FnInfo {
    const have = this.fns.get(name);
    if (have !== undefined) return have;
    const d = this.declByName.get(name);
    if (d === undefined || d.kind !== "Fn") return this.fail(`unknown function '${name}'`, pos);
    if (d.attrs.some((a) => a.name === "vertex" || a.name === "fragment" || a.name === "compute")) this.fail(`'${name}' is an entry point and cannot be called`, pos);
    if (this.resolving.has(`fn ${name}`)) this.fail(`function '${name}' calls itself`, pos);
    this.resolving.add(`fn ${name}`);
    const outer = this.fn;
    const returnType = d.returnType === undefined ? Tvoid : this.type(d.returnType);
    const ctx: FnCtx = { name, returnType, scopes: [new Map()], visible: [new Set()], pure: true, dropped: new Set() };
    this.fn = ctx;
    const parameters: Parameter[] = d.params.map((p) => {
      const v = this.local(p.name, this.type(p.type), false);
      return { name: v.name, type: v.type, modifier: "in" };
    });
    const body = this.body(d.body);
    this.fn = outer;
    this.resolving.delete(`fn ${name}`);
    const signature: FunctionSignature = { name: irName(name), returnType, parameters };
    const info: FnInfo = { ref: { id: signature.name, signature, pure: ctx.pure } };
    this.functions.push({ kind: "Function", signature, body });
    this.fns.set(name, info);
    return info;
  }

  private attrInt(attrs: readonly Attr[], name: string): number | undefined {
    const a = attrs.find((x) => x.name === name);
    return a === undefined || a.args[0] === undefined ? undefined : this.constInt(a.args[0]);
  }

  /** `@location` / `@builtin` / `@interpolate` of a parameter, a return value or a struct member. */
  private decorations(attrs: readonly Attr[], what: string, pos: number): { decorations: ParamDecoration[]; builtin?: BuiltinSemantic; location?: number } {
    const decorations: ParamDecoration[] = [];
    const b = attrs.find((a) => a.name === "builtin");
    if (b !== undefined) {
      const arg = b.args[0];
      const builtin = arg?.kind === "Ident" ? BUILTINS[arg.name] : undefined;
      if (builtin === undefined) return this.fail(`@builtin(${arg?.kind === "Ident" ? arg.name : "?"}) is not one the IR knows`, b.pos);
      return { decorations: [{ kind: "Builtin", value: builtin }], builtin };
    }
    const location = this.attrInt(attrs, "location");
    if (location === undefined) return this.fail(`${what} needs @location or @builtin`, pos);
    decorations.push({ kind: "Location", value: location });
    const ip = attrs.find((a) => a.name === "interpolate");
    if (ip !== undefined) {
      const [type, sampling] = ip.args.map((a) => a.kind === "Ident" ? a.name : "");
      const mode = type === "flat" ? "flat" : type === "linear" ? "no-perspective"
        : sampling === "centroid" ? "centroid" : sampling === "sample" ? "sample" : "smooth";
      decorations.push({ kind: "Interpolation", mode });
    }
    return { decorations, location };
  }

  private entry(d: DeclAst & { kind: "Fn" }, stage: Stage): void {
    const ctx: FnCtx = { name: d.name, returnType: Tvoid, scopes: [new Map()], visible: [new Set()], pure: false, dropped: new Set() };
    const inputs: EntryParameter[] = [];
    const args: EntryParameter[] = [];
    const outputs: EntryParameter[] = [];
    const inputNames = new Set<string>();
    // What crosses from the vertex to the fragment stage is matched by location: the semantic says so, the names may differ.
    const crossing = (location: number | undefined, name: string): string => location === undefined ? name : `Location${location}`;

    const input = (name: string, type: Type, attrs: readonly Attr[], pos: number): Expr => {
      const dec = this.decorations(attrs, `entry input '${name}'`, pos);
      if (dec.builtin !== undefined) {
        // read by its semantic, which is also the name the emitters give the parameter
        const p: EntryParameter = { name: dec.builtin, type, semantic: dec.builtin, decorations: dec.decorations };
        const list = stage === "compute" ? args : inputs;
        if (!list.some((x) => x.name === p.name)) list.push(p);
        return { kind: "ReadInput", scope: "Builtin", name: dec.builtin, type };
      }
      let ir = irName(name);
      for (let i = 1; inputNames.has(ir); i++) ir = `${irName(name)}_${i}`;
      inputNames.add(ir);
      inputs.push({ name: ir, type, semantic: stage === "fragment" ? crossing(dec.location, ir) : ir, decorations: dec.decorations });
      return { kind: "ReadInput", scope: "Input", name: ir, type };
    };

    for (const p of d.params) {
      const type = this.type(p.type);
      if (type.kind === "Struct" && !p.attrs.some((a) => a.name === "builtin" || a.name === "location")) {
        const info = this.structOf(type);
        const fields = new Map<string, Expr>();
        for (const m of info.members) fields.set(m.name, input(m.name, type.fields.find((f) => f.name === info.member.get(m.name))!.type, m.attrs, m.pos));
        ctx.scopes[0]!.set(p.name, { k: "fields", type, fields });
      } else {
        ctx.scopes[0]!.set(p.name, { k: "val", v: { e: input(p.name, type, p.attrs, p.pos) } });
      }
    }

    // A vertex output named like a vertex input would be one GLSL global twice.
    const outName = (name: string): string => {
      // (gl_Position / gl_FragDepth are the IR's own names for those outputs)
      const ir = name === "gl_Position" || name === "gl_FragDepth" ? name : irName(name);
      return stage === "vertex" && inputNames.has(ir) ? `v_${ir}` : ir;
    };
    const output = (name: string, type: Type, attrs: readonly Attr[], pos: number): OutputInfo => {
      const dec = this.decorations(attrs, `entry output '${name}'`, pos);
      const ir = outName(name);
      outputs.push({ name: ir, type, semantic: stage === "vertex" ? crossing(dec.location, ir) : ir, decorations: dec.decorations });
      return { name: ir, type };
    };
    let entry: EntryCtx = { stage };
    let returnStruct: string | undefined;
    if (d.returnType !== undefined) {
      const type = this.type(d.returnType);
      if (d.returnAttrs.length > 0 || type.kind !== "Struct") {
        const dec = this.decorations(d.returnAttrs, `the value '${d.name}' returns`, d.pos);
        const name = dec.builtin === "position" ? "gl_Position" : dec.builtin === "frag_depth" ? "gl_FragDepth"
          : dec.builtin !== undefined ? dec.builtin : `fragColor${dec.location}`;
        outputs.push({ name, type, semantic: name, decorations: dec.decorations });
        entry = { stage, single: { name, type } };
      } else {
        const info = this.structOf(type);
        const outs = new Map<string, OutputInfo>();
        for (const m of info.members) outs.set(m.name, output(m.name, type.fields.find((f) => f.name === info.member.get(m.name))!.type, m.attrs, m.pos));
        entry = { stage, struct: { type, outputs: outs } };
        returnStruct = type.name;
      }
    }
    (ctx as { entry?: EntryCtx }).entry = entry;
    if (returnStruct !== undefined) {
      const v = outputLocal(d.body, (t) => { const r = this.type(t); return r.kind === "Struct" && r.name === returnStruct; });
      if (v !== undefined) ctx.outVar = v;
    }

    const decorations: EntryDecoration[] = [];
    if (stage === "compute") {
      const ws = d.attrs.find((a) => a.name === "workgroup_size");
      if (ws === undefined || ws.args[0] === undefined) this.fail(`compute entry '${d.name}' needs @workgroup_size`, d.pos);
      const [x, y, z] = ws.args.map((a) => this.constInt(a));
      decorations.push({ kind: "WorkgroupSize", x: x!, ...(y !== undefined ? { y } : {}), ...(z !== undefined ? { z } : {}) });
    }

    const outer = this.fn;
    this.fn = ctx;
    const body = this.body(d.body);
    this.fn = outer;
    // (an entry keeps its name whatever it is: the host asks for it by that)
    const def: EntryDef = { name: d.name, stage, inputs, outputs, arguments: args, returnType: Tvoid, body, decorations };
    this.entries.push({ kind: "Entry", entry: def });
  }

  // ── statements ─────────────────────────────────────────────────────

  private body(stmts: readonly StmtAst[]): Stmt {
    const f = this.fn!;
    // The emitters declare `out` in a function that returns a struct; a module they wrote has it, unused.
    for (const s of stmts) {
      if (s.kind === "Var" && s.decl === "var" && s.name === "out" && s.init === undefined && f.outVar !== "out" && !mentions(stmts, "out", s)) f.dropped.add("out");
    }
    return { kind: "Sequential", body: stmts.map((s) => this.stmt(s)) };
  }

  private block(stmts: readonly StmtAst[]): Stmt {
    return this.scoped(() => ({ kind: "Sequential", body: stmts.map((s) => this.stmt(s)) }));
  }

  /** `v` as a value of type `want` (when given): abstract numbers take it, anything else must have it. */
  private coerce(v: Val, want: Type | undefined, pos: number): Expr {
    const e = this.conc(v, want);
    if (want !== undefined && !typeEq(e.type, want)) this.fail(`expected a value of type ${typeName(want)}, found ${typeName(e.type)}`, pos);
    return e;
  }

  private stmt(s: StmtAst): Stmt {
    const f = this.fn!;
    switch (s.kind) {
      case "Var": {
        if (f.outVar === s.name || (f.dropped.has(s.name) && s.decl === "var" && s.init === undefined)) {
          if (f.outVar === s.name) f.scopes[f.scopes.length - 1]!.set(s.name, { k: "out" });
          return { kind: "Nop" };
        }
        const declared = s.type === undefined ? undefined : this.type(s.type);
        if (s.init === undefined) {
          if (declared === undefined) return this.fail(`'${s.name}' needs a type or a value`, s.pos);
          // WGSL starts a variable at zero; GLSL leaves it undefined, so the zero is spelled out.
          const v = this.local(s.name, declared, true);
          return { kind: "Declare", var: v, init: { kind: "Expr", value: zeroValue(declared) } };
        }
        if (s.init.kind === "Unary" && s.init.op === "&") this.fail("pointers (let p = &x) are not supported: the IR has no pointers", s.init.pos);
        const val = this.expr(s.init);
        if (s.decl === "const" && val.abs && declared === undefined) {
          f.scopes[f.scopes.length - 1]!.set(s.name, { k: "val", v: val });
          return { kind: "Nop" };
        }
        const init = this.coerce(val, declared, s.init.pos);
        if (init.type.kind === "Void") this.fail("this call returns nothing", s.init.pos);
        const v = this.local(s.name, init.type, s.decl === "var");
        return { kind: "Declare", var: v, init: { kind: "Expr", value: init } };
      }
      case "Assign": {
        if (s.lhs === "_") {
          const e = this.conc(this.expr(s.rhs));
          return e.kind === "Call" || e.kind === "CallIntrinsic" ? { kind: "Expression", value: e } : { kind: "Nop" };
        }
        // a whole member of the entry's output local
        if (s.op === "=" && s.lhs.kind === "Member" && s.lhs.value.kind === "Ident" && this.lookup(s.lhs.value.name, s.pos).k === "out") {
          const o = f.entry!.struct!.outputs.get(s.lhs.name);
          if (o === undefined) return this.fail(`no member '${s.lhs.name}'`, s.lhs.pos);
          return { kind: "WriteOutput", name: o.name, value: { kind: "Expr", value: this.coerce(this.expr(s.rhs), o.type, s.rhs.pos) } };
        }
        const target = this.lvalue(s.lhs);
        if (s.op === "=") return { kind: "Write", target, value: this.coerce(this.expr(s.rhs), target.type, s.rhs.pos) };
        const op = s.op.slice(0, -1);
        // `x += 1` is what the WGSL emitter writes for an increment
        if ((op === "+" || op === "-") && s.rhs.kind === "Num" && /^1[iu]?$/.test(s.rhs.text) && target.type.kind === "Int") {
          return { kind: op === "+" ? "Increment" : "Decrement", target, prefix: false };
        }
        const value = this.binary(op, { e: this.conc(this.expr(s.lhs)) }, this.expr(s.rhs), s.pos);
        return { kind: "Write", target, value: this.coerce(value, target.type, s.pos) };
      }
      case "IncDec":
        return { kind: s.op === "++" ? "Increment" : "Decrement", target: this.lvalue(s.lhs), prefix: false };
      case "If": {
        const cond = this.coerce(this.expr(s.cond), Tbool, s.cond.pos);
        const then = this.block(s.then);
        return s.else === undefined ? { kind: "If", cond, then } : { kind: "If", cond, then, else: this.block(s.else) };
      }
      case "For":
        return this.scoped(() => {
          const init: Stmt = s.init === undefined ? { kind: "Nop" } : this.stmt(s.init);
          const cond = s.cond === undefined ? lit(Tbool, true) : this.coerce(this.expr(s.cond), Tbool, s.cond.pos);
          const step: Stmt = s.step === undefined ? { kind: "Nop" } : this.stmt(s.step);
          return { kind: "For", init, cond, step, body: this.block(s.body) };
        });
      case "While":
        return { kind: "While", cond: this.coerce(this.expr(s.cond), Tbool, s.cond.pos), body: this.block(s.body) };
      case "Loop":
        return this.loop(s);
      case "Switch": {
        const value = this.conc(this.expr(s.value));
        const cases: SwitchCase[] = [];
        let fallback: Stmt | undefined;
        for (const c of s.clauses) {
          // The IR's cases fall through like C's; WGSL's do not.
          let body = this.block(c.body);
          if (!terminates(body)) body = { kind: "Sequential", body: [body, { kind: "Break" }] };
          for (const sel of c.selectors) {
            if (sel === "default") { fallback = body; continue; }
            const e = this.coerce(this.expr(sel), value.type, sel.pos);
            const n = evalConst(e);
            if (typeof n !== "number" || e.type.kind !== "Int") return this.fail("a case selector is a constant integer", sel.pos);
            cases.push({ literal: { kind: "Int", signed: e.type.signed, value: n }, body });
          }
        }
        return { kind: "Switch", value, cases, ...(fallback ? { default: fallback } : {}) };
      }
      case "Return":
        return this.ret(s);
      case "Break": return { kind: "Break" };
      case "Continue": return { kind: "Continue" };
      case "Discard": f.pure = false; return { kind: "Discard" };
      case "Block": return this.scoped(() => ({ kind: "Sequential", body: s.body.map((x) => this.stmt(x)) }), true);
      case "Call": {
        const name = s.call.callee.name;
        if (name === "workgroupBarrier" || name === "storageBarrier") {
          f.pure = false;
          return { kind: "Barrier", scope: name === "workgroupBarrier" ? "workgroup" : "storage" };
        }
        if (name === "textureBarrier") this.fail("textureBarrier is not supported: the IR has no such barrier", s.pos);
        return { kind: "Expression", value: this.conc(this.expr(s.call)) };
      }
    }
  }

  private loop(s: StmtAst & { kind: "Loop" }): Stmt {
    if (s.continuing === undefined && s.breakIf === undefined) return { kind: "Loop", body: this.block(s.body) };
    // The IR's Loop has no continuing block. Without a `continue` the block is simply the end of the body.
    if (!continues(s.body)) {
      return this.scoped(() => {
        const body = s.body.map((x) => this.stmt(x));
        const tail = (s.continuing ?? []).map((x) => this.stmt(x));
        if (s.breakIf !== undefined) tail.push({ kind: "If", cond: this.coerce(this.expr(s.breakIf), Tbool, s.breakIf.pos), then: { kind: "Break" } });
        return { kind: "Loop", body: { kind: "Sequential", body: [...body, ...tail] } };
      });
    }
    // With one: a `for` whose step is the block, if that is a single simple statement.
    const c = s.continuing ?? [];
    const simple = c.length === 1 && (c[0]!.kind === "Assign" || c[0]!.kind === "IncDec" || c[0]!.kind === "Call");
    if (s.breakIf === undefined && (c.length === 0 || simple) && !declares(s.body, c)) {
      return this.scoped(() => ({
        kind: "For", init: { kind: "Nop" }, cond: lit(Tbool, true),
        step: c.length === 0 ? { kind: "Nop" } : this.stmt(c[0]!), body: this.block(s.body),
      }));
    }
    return this.fail("this loop is not supported: a `continuing` block of more than one simple statement (or with `break if`) next to a `continue` cannot be said in the IR", s.pos);
  }

  private ret(s: StmtAst & { kind: "Return" }): Stmt {
    const f = this.fn!;
    const entry = f.entry;
    if (entry === undefined) {
      if (s.value === undefined) return { kind: "Return" };
      return { kind: "ReturnValue", value: this.coerce(this.expr(s.value), f.returnType, s.value.pos) };
    }
    if (s.value === undefined) return { kind: "Return" };
    const write = (o: OutputInfo, value: Expr): Stmt => ({ kind: "WriteOutput", name: o.name, value: { kind: "Expr", value } });
    if (entry.single !== undefined) {
      return { kind: "Sequential", body: [write(entry.single, this.coerce(this.expr(s.value), entry.single.type, s.value.pos)), { kind: "Return" }] };
    }
    const st = entry.struct!;
    const outs = [...st.outputs.values()];
    if (s.value.kind === "Ident" && this.lookup(s.value.name, s.pos).k === "out") return { kind: "Return" };
    // `return S(a, b)`: each argument is an output
    if (s.value.kind === "Call" && s.value.args.length === outs.length && this.declByName.get(s.value.callee.name)?.kind === "Struct") {
      const args = s.value.args;
      const values = outs.map((o, i) => this.coerce(this.expr(args[i]!), o.type, args[i]!.pos));
      return { kind: "Sequential", body: [...outs.map((o, i) => write(o, values[i]!)), { kind: "Return" }] };
    }
    const value = this.coerce(this.expr(s.value), st.type, s.value.pos);
    const field = (from: Expr, i: number): Expr => ({ kind: "Field", target: from, name: st.type.fields[i]!.name, type: st.type.fields[i]!.type });
    if (value.kind === "Var") return { kind: "Sequential", body: [...outs.map((o, i) => write(o, field(value, i))), { kind: "Return" }] };
    return this.scoped(() => {
      const tmp = this.local("ret", st.type, false);
      const read: Expr = { kind: "Var", var: tmp, type: tmp.type };
      return { kind: "Sequential", body: [
        { kind: "Declare", var: tmp, init: { kind: "Expr", value } },
        ...outs.map((o, i) => write(o, field(read, i))),
        { kind: "Return" },
      ] };
    });
  }

  // ── l-values ───────────────────────────────────────────────────────

  private lvalue(e: ExprAst): LExpr {
    switch (e.kind) {
      case "Ident": {
        const sym = this.lookup(e.name, e.pos);
        if (sym.k === "var") {
          if (!sym.var.mutable) this.fail(`'${e.name}' cannot be assigned to`, e.pos);
          if (sym.global) this.fn!.pure = false;
          return { kind: "LVar", var: sym.var, type: sym.var.type };
        }
        if (sym.k === "storage") {
          this.fn!.pure = false;
          return { kind: "LVar", var: sym.var, type: sym.layout };
        }
        return this.fail(`'${e.name}' cannot be assigned to`, e.pos);
      }
      case "Member": {
        const target = this.lvalue(e.value);
        const t = target.type;
        if (t.kind === "Struct") {
          const info = this.structOf(t);
          const name = info.member.get(e.name);
          const field = t.fields.find((x) => x.name === name);
          if (field === undefined) return this.fail(`${t.name} has no member '${e.name}'`, e.pos);
          return { kind: "LField", target, name: field.name, type: field.type };
        }
        if (t.kind === "Vector") {
          const comps = this.swizzle(e.name, t, e.pos);
          // (several components at once: WGSL's swizzle assignment, which this library's own emitter writes)
          if (new Set(comps).size !== comps.length) this.fail(`'.${e.name}' cannot be assigned to: a component is named twice`, e.pos);
          return { kind: "LSwizzle", target, comps, type: comps.length === 1 ? t.element : Vec(t.element, comps.length as Dim) };
        }
        return this.fail(`a value of type ${typeName(t)} has no members`, e.pos);
      }
      case "Index": {
        const target = this.lvalue(e.value);
        const index = this.index(e.index);
        const t = target.type;
        // (an item of a matrix is a column, also in memory: no reversal on this side)
        const type = t.kind === "Array" ? t.element : t.kind === "Vector" ? t.element : t.kind === "Matrix" ? Vec(t.element, t.rows) : undefined;
        if (type === undefined) return this.fail(`a value of type ${typeName(t)} cannot be indexed`, e.pos);
        return { kind: "LItem", target, index, type };
      }
      case "Unary":
        if (e.op === "*") return this.fail("pointers (*p) are not supported: the IR has no pointers", e.pos);
        break;
      default: break;
    }
    return this.fail("this cannot be assigned to", e.pos);
  }

  private swizzle(name: string, t: VecT, pos: number): VecComp[] {
    const comps: VecComp[] = [];
    for (const c of name) {
      const i = Math.max("xyzw".indexOf(c), "rgba".indexOf(c));
      if (i < 0 || i >= t.dim || name.length > 4) return this.fail(`${typeName(t)} has no member '${name}'`, pos);
      comps.push((["x", "y", "z", "w"] as const)[i]!);
    }
    return comps;
  }

  private index(e: ExprAst): Expr {
    const i = this.conc(this.expr(e), Ti32);
    if (i.type.kind !== "Int") this.fail("an index is an integer", e.pos);
    return i;
  }

  // ── expressions ────────────────────────────────────────────────────

  private expr(e: ExprAst): Val {
    switch (e.kind) {
      case "Num": return this.number(e.text, e.pos);
      case "Bool": return { e: lit(Tbool, e.value) };
      case "Ident": {
        const sym = this.lookup(e.name, e.pos);
        switch (sym.k) {
          case "val": return sym.v;
          case "var":
            if (sym.global) this.fn!.pure = false;
            return { e: { kind: "Var", var: sym.var, type: sym.var.type } };
          case "fields":
            // the struct as a whole: put together from its members
            return { e: { kind: "NewStruct", fields: [...sym.fields.values()], type: sym.type } };
          case "storage":
            if (sym.access !== "read" && this.fn !== undefined) this.fn.pure = false;
            return { e: { kind: "ReadInput", scope: "Uniform", name: sym.name, type: sym.layout } };
          case "out":
            return this.fail(`'${e.name}' is read here`, e.pos); // (outputLocal rules this out)
        }
        break;
      }
      case "Unary": return this.unary(e);
      case "Binary": return this.binary(e.op, this.expr(e.lhs), this.expr(e.rhs), e.pos);
      case "Member": {
        if (e.value.kind === "Ident") {
          const sym = this.lookup(e.value.name, e.value.pos);
          if (sym.k === "fields") {
            const x = sym.fields.get(e.name);
            if (x === undefined) return this.fail(`${sym.type.name} has no member '${e.name}'`, e.pos);
            return { e: x };
          }
        }
        const v = this.expr(e.value);
        if (v.abs) {
          if (typeof v.v === "number") return this.fail("a number has no members", e.pos);
          const comps = this.swizzle(e.name, Vec(Tf32, v.v.length as Dim) as VecT, e.pos).map((c) => (v.v as readonly number[])["xyzw".indexOf(c)]!);
          return { abs: true, float: v.float, v: comps.length === 1 ? comps[0]! : comps };
        }
        const t = v.e.type;
        if (t.kind === "Struct") {
          const info = this.structOf(t);
          const name = info.member.get(e.name);
          const field = t.fields.find((x) => x.name === name);
          if (field === undefined) return this.fail(`${t.name} has no member '${e.name}'`, e.pos);
          return { e: { kind: "Field", target: v.e, name: field.name, type: field.type } };
        }
        if (t.kind === "Vector") {
          const comps = this.swizzle(e.name, t, e.pos);
          return { e: { kind: "VecSwizzle", value: v.e, comps, type: comps.length === 1 ? t.element : Vec(t.element, comps.length as Dim) } };
        }
        return this.fail(`a value of type ${typeName(t)} has no member '${e.name}'`, e.pos);
      }
      case "Index": {
        const v = this.expr(e.value);
        if (v.abs) {
          const i = this.constInt(e.index);
          if (typeof v.v === "number" || i < 0 || i >= v.v.length) return this.fail("index out of range", e.pos);
          return { abs: true, float: v.float, v: v.v[i]! };
        }
        const index = this.index(e.index);
        const t = v.e.type;
        if (t.kind === "Array") return { e: { kind: "Item", target: v.e, index, type: t.element } };
        if (t.kind === "Vector") return { e: { kind: "VecItem", value: v.e, index, type: t.element } };
        if (t.kind === "Matrix") {
          const type = Vec(t.element, t.rows);
          return { e: this.fn !== undefined ? { kind: "MatrixRow", matrix: v.e, row: index, type } : { kind: "MatrixCol", matrix: v.e, col: index, type } };
        }
        return this.fail(`a value of type ${typeName(t)} cannot be indexed`, e.pos);
      }
      case "Call": return this.call(e);
    }
  }

  private number(text: string, pos: number): Val {
    let t = text;
    const suffix = /[iufh]$/.test(t) && !(/^0[xX]/.test(t) && !/[pP]/.test(t) && /[fF]$/.test(t)) ? t[t.length - 1]! : "";
    if (suffix !== "") t = t.slice(0, -1);
    if (suffix === "h") this.fail("f16 literals are not supported", pos);
    const hex = /^0[xX]/.test(t);
    let value: number;
    let float: boolean;
    if (hex && /[pP]/.test(t)) {
      const m = /^0[xX]([0-9a-fA-F]*)\.?([0-9a-fA-F]*)[pP]([+-]?[0-9]+)$/.exec(t)!;
      value = (parseInt(m[1] + m[2]! || "0", 16) / Math.pow(16, m[2]!.length)) * Math.pow(2, Number(m[3]));
      float = true;
    } else if (hex) {
      value = parseInt(t.slice(2), 16);
      float = false;
    } else {
      value = Number(t);
      float = /[.eE]/.test(t);
    }
    if (Number.isNaN(value)) this.fail(`'${text}' is not a number`, pos);
    if (suffix === "f") return { e: lit(Tf32, value) };
    if (suffix === "i") return { e: lit(Ti32, value) };
    if (suffix === "u") return { e: lit(Tu32, value) };
    return { abs: true, float, v: value };
  }

  private unary(e: ExprAst & { kind: "Unary" }): Val {
    if (e.op === "&" || e.op === "*") return this.fail("pointers are not supported outside the built-ins that take one (atomics, arrayLength)", e.pos);
    const v = this.expr(e.value);
    if (v.abs) {
      if (e.op === "!") return this.fail("'!' needs a bool", e.pos);
      const f = e.op === "-" ? (x: number): number => -x : (x: number): number => ~x;
      return { abs: true, float: v.float, v: typeof v.v === "number" ? f(v.v) : v.v.map(f) };
    }
    // a negative number is one literal (and is what the emitters write for one)
    if (e.op === "-" && v.e.kind === "Const" && (v.e.type.kind === "Float" || (v.e.type.kind === "Int" && v.e.type.signed)) && v.e.value.kind !== "Bool" && v.e.value.kind !== "Null") {
      return { e: lit(v.e.type, -v.e.value.value) };
    }
    const kind = e.op === "-" ? "Neg" : e.op === "!" ? "Not" : "BitNot";
    return { e: { kind, value: v.e, type: v.e.type } };
  }

  private binary(op: string, l: Val, r: Val, pos: number): Val {
    if (op === "<<" || op === ">>") {
      if (l.abs && r.abs) return this.absOp(l, r, false, op === "<<" ? (a, b) => a * Math.pow(2, b) : (a, b) => Math.floor(a / Math.pow(2, b)));
      const lhs = this.conc(l);
      // the shift count is u32 (a vector of them for a vector)
      const rhs = this.conc(r, Tu32);
      return { e: { kind: op === "<<" ? "ShiftLeft" : "ShiftRight", lhs, rhs, type: lhs.type } };
    }
    if (op === "&&" || op === "||") {
      return { e: { kind: op === "&&" ? "And" : "Or", lhs: this.coerce(l, Tbool, pos), rhs: this.coerce(r, Tbool, pos), type: Tbool } };
    }
    const both = this.pair(l, r);
    if (both === undefined) {
      const a = l as Abs, b = r as Abs, float = a.float || b.float;
      const cmp = COMPARE[op];
      if (cmp !== undefined) {
        if (typeof a.v !== "number" || typeof b.v !== "number") return this.fail("vectors of abstract numbers cannot be compared here", pos);
        const x = a.v, y = b.v;
        return { e: lit(Tbool, op === "==" ? x === y : op === "!=" ? x !== y : op === "<" ? x < y : op === "<=" ? x <= y : op === ">" ? x > y : x >= y) };
      }
      switch (op) {
        case "+": return this.absOp(a, b, float, (x, y) => x + y);
        case "-": return this.absOp(a, b, float, (x, y) => x - y);
        case "*": return this.absOp(a, b, float, (x, y) => x * y);
        case "/": return this.absOp(a, b, float, (x, y) => float ? x / y : Math.trunc(x / y));
        case "%": return this.absOp(a, b, float, (x, y) => x % y);
        case "&": return this.absOp(a, b, false, (x, y) => Number(BigInt(x) & BigInt(y)));
        case "|": return this.absOp(a, b, false, (x, y) => Number(BigInt(x) | BigInt(y)));
        case "^": return this.absOp(a, b, false, (x, y) => Number(BigInt(x) ^ BigInt(y)));
        default: return this.fail(`unknown operator '${op}'`, pos);
      }
    }
    const [lhs, rhs] = both;
    const lt = lhs.type, rt = rhs.type;
    const cmp = COMPARE[op];
    if (cmp !== undefined) {
      if (lt.kind === "Vector") return { e: { kind: cmp[1], lhs, rhs, type: Vec(Tbool, lt.dim) } };
      return { e: { kind: cmp[0], lhs, rhs, type: Tbool } };
    }
    const bits = BITS[op];
    if (bits !== undefined) {
      // `&` and `|` of bools: no bit operation in GLSL, and nothing to short-circuit in a pure operand
      if (lt.kind === "Bool" && op !== "^") return { e: { kind: op === "&" ? "And" : "Or", lhs, rhs, type: Tbool } };
      return { e: { kind: bits, lhs, rhs, type: lt.kind === "Vector" || rt.kind !== "Vector" ? lt : rt } };
    }
    const arith = ARITH[op];
    if (arith === undefined) return this.fail(`unknown operator '${op}'`, pos);
    if (arith === "Mul" && (lt.kind === "Matrix" || rt.kind === "Matrix")) {
      const reversed = this.fn !== undefined;
      if (lt.kind === "Matrix" && rt.kind === "Matrix") {
        const type: Type = { kind: "Matrix", element: lt.element, rows: lt.rows, cols: rt.cols };
        return { e: reversed ? { kind: "MulMatMat", lhs: rhs, rhs: lhs, type } : { kind: "MulMatMat", lhs, rhs, type } };
      }
      if (lt.kind === "Matrix" && rt.kind === "Vector") {
        const type = Vec(lt.element, lt.rows);
        return { e: reversed ? { kind: "MulVecMat", lhs: rhs, rhs: lhs, type } : { kind: "MulMatVec", lhs, rhs, type } };
      }
      if (lt.kind === "Vector" && rt.kind === "Matrix") {
        const type = Vec(rt.element, rt.cols);
        return { e: reversed ? { kind: "MulMatVec", lhs: rhs, rhs: lhs, type } : { kind: "MulVecMat", lhs, rhs, type } };
      }
    }
    // component-wise; a scalar next to a vector or matrix applies to every component
    const type = isScalar(lt) ? rt : lt;
    return { e: { kind: arith, lhs, rhs, type } };
  }

  // ── calls ──────────────────────────────────────────────────────────

  private call(e: ExprAst & { kind: "Call" }): Val {
    const name = e.callee.name;
    const d = this.declByName.get(name);
    if (d?.kind === "Fn") {
      const fn = this.function(name, e.pos);
      const params = fn.ref.signature.parameters;
      if (params.length !== e.args.length) this.fail(`'${name}' takes ${params.length} arguments`, e.pos);
      const args = e.args.map((a, i) => this.coerce(this.expr(a), params[i]!.type, a.pos));
      if (!fn.ref.pure && this.fn !== undefined) this.fn.pure = false;
      return { e: { kind: "Call", fn: fn.ref, args, type: fn.ref.signature.returnType } };
    }
    if (d?.kind === "Struct") {
      const type = this.struct(name, e.pos).type;
      if (e.args.length === 0) return { e: zeroValue(type) };
      if (e.args.length !== type.fields.length) this.fail(`${name} has ${type.fields.length} members`, e.pos);
      return { e: { kind: "NewStruct", fields: e.args.map((a, i) => this.coerce(this.expr(a), type.fields[i]!.type, a.pos)), type } };
    }
    if (d?.kind === "Alias") return this.construct({ ...e, callee: d.type }, this.type(d.type));
    if (name === "bitcast") {
      const type = this.typeArg(e.callee.args[0], e.pos);
      const v = this.conc(this.expr(e.args[0] ?? this.fail("bitcast takes one argument", e.pos)), type);
      return { e: typeEq(v.type, type) ? v : { kind: "Bitcast", value: v, type } };
    }
    if (/^(?:bool|i32|u32|f32|array|vec[234][fiu]?|mat[234]x[234]f?)$/.test(name)) {
      if (name === "array" && e.callee.args.length === 0) return this.construct(e, undefined);
      if (/^(?:vec[234]|mat[234]x[234])$/.test(name) && e.callee.args.length === 0) return this.construct(e, undefined);
      return this.construct(e, this.type(e.callee));
    }
    return this.builtin(e);
  }

  /** A value constructor: `type` is undefined where the source leaves the element type to the arguments. */
  private construct(e: ExprAst & { kind: "Call" }, type: Type | undefined): Val {
    const name = e.callee.name;
    const args = e.args.map((a) => this.expr(a));
    if (type !== undefined && args.length === 0) return { e: zeroValue(type) };

    if (type !== undefined && isScalar(type)) {
      const a = args[0]!;
      if (args.length !== 1) this.fail(`${name}(…) takes one argument`, e.pos);
      if (a.abs) {
        if (typeof a.v !== "number") return this.fail(`${name}(…) of a vector`, e.pos);
        return { e: type.kind === "Bool" ? lit(Tbool, a.v !== 0) : lit(type, type.kind === "Int" ? Math.trunc(a.v) : a.v) };
      }
      if (typeEq(a.e.type, type)) return a;
      if (!isScalar(a.e.type)) this.fail(`${name}(…) of a ${typeName(a.e.type)}`, e.pos);
      const c = evalConst({ kind: "Convert", value: a.e, type });
      return { e: c !== undefined ? lit(type, c) : { kind: "Convert", value: a.e, type } };
    }

    const dim = /^vec([234])/.exec(name);
    if (dim !== null || type?.kind === "Vector") {
      const n = type?.kind === "Vector" ? type.dim : Number(dim![1]) as Dim;
      let el = type?.kind === "Vector" ? type.element : undefined;
      if (el === undefined) {
        // the element type is that of the arguments
        const first = args.find((a) => !a.abs);
        if (first === undefined) {
          const flat = args.flatMap((a) => (a as Abs).v);
          const v = flat.length === 1 ? Array.from({ length: n }, () => flat[0]!) : flat;
          if (v.length !== n) this.fail(`vec${n}(…) of ${v.length} components`, e.pos);
          return { abs: true, float: args.some((a) => (a as Abs).float), v };
        }
        el = scalarOf(this.conc(first).type);
      }
      const t = Vec(el, n);
      if (args.length === 1 && !args[0]!.abs) {
        const a = args[0]!.e;
        if (a.type.kind === "Vector") {
          if (a.type.dim !== n) this.fail(`${typeName(t)} of a ${typeName(a.type)}`, e.pos);
          return { e: typeEq(a.type, t) ? a : { kind: "Convert", value: a, type: t } };
        }
      }
      const components = args.map((a, i) => {
        const c = this.conc(a, el);
        if (!typeEq(scalarOf(c.type), el!)) this.fail(`${typeName(t)}(…): argument ${i + 1} is of ${typeName(c.type)}`, e.pos);
        return c;
      });
      const count = components.reduce((s, c) => s + (c.type.kind === "Vector" ? c.type.dim : 1), 0);
      if (count !== n && !(count === 1 && components[0]!.type.kind !== "Vector")) this.fail(`${typeName(t)}(…) of ${count} components`, e.pos);
      return { e: { kind: "NewVector", components, type: t } };
    }

    const mat = /^mat([234])x([234])/.exec(name);
    if (mat !== null || type?.kind === "Matrix") {
      const t: MatT = type?.kind === "Matrix" ? type : { kind: "Matrix", element: Tf32, rows: Number(mat![2]) as Dim, cols: Number(mat![1]) as Dim };
      const xs = args.map((a) => this.conc(a, Tf32));
      if (xs.length === 1 && xs[0]!.type.kind === "Matrix") {
        if (!typeEq(xs[0]!.type, t)) this.fail(`${typeName(t)} of a ${typeName(xs[0]!.type)}`, e.pos);
        return { e: xs[0]! };
      }
      const column = Vec(t.element, t.rows);
      if (xs.length === t.cols && xs.every((x) => typeEq(x.type, column))) {
        if (this.fn !== undefined) return { e: { kind: "MatrixFromRows", rows: xs, type: t } };
        // at module scope: the same matrix from its scalars, which no pass turns around
        const elements = xs.flatMap((x) => Array.from({ length: t.rows }, (_, r): Expr =>
          x.kind === "NewVector" && x.components.length === t.rows ? x.components[r]!
          : { kind: "VecSwizzle", value: x, comps: [(["x", "y", "z", "w"] as const)[r]!], type: t.element }));
        return { e: { kind: "NewMatrix", elements, type: t } };
      }
      if (xs.length === t.cols * t.rows && xs.every((x) => x.type.kind === "Float")) return { e: { kind: "NewMatrix", elements: xs, type: t } };
      return this.fail(`${typeName(t)}(…) takes ${t.cols} columns or ${t.cols * t.rows} numbers`, e.pos);
    }

    // array
    let el = type?.kind === "Array" ? type.element : undefined;
    if (el === undefined) {
      const first = args.find((a) => !a.abs) ?? args[0] ?? this.fail("array() needs a type", e.pos);
      el = this.conc(first).type;
    }
    const elements = args.map((a) => this.coerce(a, el, e.pos));
    const length = type?.kind === "Array" && type.length !== "runtime" ? type.length : elements.length;
    if (length !== elements.length) this.fail(`array of ${length} from ${elements.length} values`, e.pos);
    return { e: { kind: "NewArray", elements, type: { kind: "Array", element: el, length } } };
  }

  /**
   * Arguments of a built-in brought to one scalar type: abstract numbers take
   * that of the first argument that has one, else f32 (i32 if all are integers
   * and the function takes them).
   */
  private unify(args: readonly Val[], integers: boolean): Expr[] {
    const first = args.find((a) => !a.abs);
    const want = first !== undefined ? scalarOf(this.conc(first).type) : integers && args.every((a) => a.abs && !a.float) ? Ti32 : Tf32;
    return args.map((a) => this.conc(a, want));
  }

  /** The place a pointer argument (`&buf[i]`, `&buf`) names. */
  private pointee(a: ExprAst | undefined, what: string, pos: number): Expr {
    if (a === undefined || a.kind !== "Unary" || a.op !== "&") return this.fail(`${what} takes a pointer (&…)`, a?.pos ?? pos);
    return this.conc(this.expr(a.value));
  }

  private intrinsic(name: string, pos: number): IntrinsicRef {
    return wgslIntrinsic(name) ?? this.fail(`built-in function '${name}' is not supported`, pos);
  }

  private builtin(e: ExprAst & { kind: "Call" }): Val {
    const name = e.callee.name;
    const pos = e.pos;
    const callOf = (op: IntrinsicRef, args: Expr[], type: Type): Val => {
      if (!op.pure && this.fn !== undefined) this.fn.pure = false;
      return { e: { kind: "CallIntrinsic", op, args, type } };
    };

    if (name.startsWith("atomic")) {
      const place = this.pointee(e.args[0], name, pos);
      const scalar: Type = place.type.kind === "AtomicI32" ? Ti32 : place.type.kind === "AtomicU32" ? Tu32 : this.fail(`${name} takes a pointer to an atomic`, pos);
      const rest = e.args.slice(1).map((a) => this.coerce(this.expr(a), scalar, a.pos));
      if (name === "atomicCompareExchangeWeak") this.fail("atomicCompareExchangeWeak is not supported: the IR has no type for its result", pos);
      return callOf(this.intrinsic(name, pos), [place, ...rest], name === "atomicStore" ? Tvoid : scalar);
    }
    if (name === "arrayLength") return callOf(this.intrinsic(name, pos), [this.pointee(e.args[0], name, pos)], Tu32);
    if (name.startsWith("texture")) return this.texture(e);

    const vals = e.args.map((a) => this.expr(a));
    switch (name) {
      case "select": {
        const [f, t] = this.unify(vals.slice(0, 2), true) as [Expr, Expr];
        const cond = this.conc(vals[2] ?? this.fail("select takes three arguments", pos));
        if (cond.type.kind === "Bool") return { e: { kind: "Conditional", cond, ifTrue: t, ifFalse: f, type: t.type } };
        return callOf(this.intrinsic("select", pos), [f, t, cond], t.type);
      }
      case "any": case "all": {
        const v = this.conc(vals[0]!);
        return v.type.kind === "Bool" ? { e: v } : { e: { kind: name === "any" ? "VecAny" : "VecAll", value: v, type: Tbool } };
      }
      case "dot": { const [a, b] = this.unify(vals, true) as [Expr, Expr]; return { e: { kind: "Dot", lhs: a, rhs: b, type: scalarOf(a.type) } }; }
      case "cross": { const [a, b] = this.unify(vals, false) as [Expr, Expr]; return { e: { kind: "Cross", lhs: a, rhs: b, type: a.type } }; }
      case "length": { const [a] = this.unify(vals, false) as [Expr]; return { e: { kind: "Length", value: a, type: Tf32 } }; }
      case "distance": return callOf(this.intrinsic(name, pos), this.unify(vals, false), Tf32);
      case "transpose": {
        const m = this.conc(vals[0]!);
        if (m.type.kind !== "Matrix") return this.fail("transpose takes a matrix", pos);
        return { e: { kind: "Transpose", value: m, type: { kind: "Matrix", element: m.type.element, rows: m.type.cols, cols: m.type.rows } } };
      }
      case "determinant": return { e: { kind: "Determinant", value: this.conc(vals[0]!), type: Tf32 } };
      case "saturate": {
        if (vals[0]!.abs && typeof vals[0]!.v === "number") return { abs: true, float: true, v: CONST_FOLD.saturate!(vals[0]!.v) };
        const [x] = this.unify(vals, false) as [Expr];
        return callOf(this.intrinsic("clamp", pos), [x, zeroValue(x.type), x.type.kind === "Vector" ? { kind: "NewVector", components: [lit(Tf32, 1)], type: x.type } : lit(Tf32, 1)], x.type);
      }
      case "extractBits": case "insertBits": {
        const x = this.conc(vals[0]!);
        const rest = vals.slice(1).map((v, i) => this.conc(v, name === "insertBits" && i === 0 ? x.type : Tu32));
        return callOf(this.intrinsic(name, pos), [x, ...rest], x.type);
      }
      case "pack4x8unorm": case "pack4x8snorm": case "pack2x16unorm": case "pack2x16snorm": case "pack2x16float":
        return callOf(this.intrinsic(name, pos), this.unify(vals, false), Tu32);
      case "unpack4x8unorm": case "unpack4x8snorm":
        return callOf(this.intrinsic(name, pos), [this.conc(vals[0]!, Tu32)], Vec(Tf32, 4));
      case "unpack2x16unorm": case "unpack2x16snorm": case "unpack2x16float":
        return callOf(this.intrinsic(name, pos), [this.conc(vals[0]!, Tu32)], Vec(Tf32, 2));
      default: break;
    }
    if (COMPONENTWISE.has(name)) {
      const integers = INTEGER_TOO.has(name);
      const fold = CONST_FOLD[name];
      if (fold !== undefined && vals.length > 0 && vals.every((v) => v.abs && typeof v.v === "number")) {
        const abs = vals as Abs[];
        return { abs: true, float: !(integers && abs.every((a) => !a.float)), v: fold(...abs.map((a) => a.v as number)) };
      }
      const args = this.unify(vals, integers);
      // the value has the type of the arguments; where a scalar stands next to vectors (mix, refract), the vectors'
      const type = (args.find((a) => a.type.kind === "Vector") ?? args[0] ?? this.fail(`'${name}' needs an argument`, pos)).type;
      return callOf(this.intrinsic(name, pos), args, type);
    }
    return this.fail(`unknown function '${name}'`, pos);
  }

  private texture(e: ExprAst & { kind: "Call" }): Val {
    const name = e.callee.name;
    const pos = e.pos;
    const args = e.args.map((a) => this.expr(a));
    // textureGather(component, t, s, …) of a colour texture: no form in GLSL ES 3.00, written out as it is
    if (name === "textureGather" && args[0] !== undefined && (args[0].abs || args[0].e.type.kind === "Int")) {
      const rest = args.slice(1).map((a, i) => this.conc(a.abs && i === 2 ? { ...a, float: true } : a, i === 2 ? Tf32 : Ti32));
      const t1 = rest[0]?.type;
      if (t1?.kind !== "Texture") return this.fail("textureGather: the second argument is a texture", pos);
      const el = t1.sampled.kind === "Float" ? Tf32 : t1.sampled.signed ? Ti32 : Tu32;
      return { e: { kind: "CallIntrinsic", op: this.intrinsic(name, pos), args: [this.conc(args[0], Ti32), ...rest], type: Vec(el, 4) } };
    }
    const tex = this.conc(args[0] ?? this.fail(`${name} needs a texture`, pos));
    const t = tex.type;
    if (t.kind !== "Texture" && t.kind !== "StorageTexture") return this.fail(`${name}: the first argument is a texture`, pos);
    const op = this.intrinsic(name === "textureLoad" && t.kind === "Texture" ? "texelFetch" : name, pos);
    if (!op.pure && this.fn !== undefined) this.fn.pure = false;
    const texel: Type = t.kind === "StorageTexture"
      ? Vec(/uint$/.test(t.format) ? Tu32 : /sint$/.test(t.format) ? Ti32 : Tf32, 4)
      : t.comparison ? Tf32 : Vec(t.sampled.kind === "Float" ? Tf32 : t.sampled.signed ? Ti32 : Tu32, 4);
    const call = (rest: Expr[], type: Type): Val => ({ e: { kind: "CallIntrinsic", op, args: [tex, ...rest], type } });
    switch (name) {
      case "textureDimensions": case "textureNumLevels": case "textureNumLayers": case "textureNumSamples": {
        const rest = args.slice(1).map((a) => this.conc(a, Ti32));
        const dims = t.target === "1D" ? 1 : t.target === "3D" ? 3 : 2;
        return call(rest, name !== "textureDimensions" || dims === 1 ? Tu32 : Vec(Tu32, dims as Dim));
      }
      case "textureLoad": {
        // (texture, coords[, array index][, level or sample index])
        const rest = args.slice(1).map((a) => this.conc(a, Ti32));
        return call(rest, texel);
      }
      case "textureStore": {
        const rest = args.slice(1).map((a, i) => i === args.length - 2 ? this.coerce(a, texel, pos) : this.conc(a, Ti32));
        return call(rest, Tvoid);
      }
      case "textureSample": case "textureSampleLevel": case "textureSampleBias": case "textureSampleGrad":
      case "textureSampleCompare": case "textureSampleCompareLevel": case "textureGather": {
        const smp = this.conc(args[1] ?? this.fail(`${name} needs a sampler`, pos));
        if (smp.type.kind !== "Sampler") return this.fail(`${name}: the second argument is a sampler`, pos);
        // coordinates, references and levels of detail are floats; array indices and offsets integers
        const rest = args.slice(2).map((a) => a.abs && typeof a.v === "number" && !a.float && t.kind === "Texture" && t.arrayed ? this.conc(a, Ti32) : this.conc(a.abs ? { ...a, float: true } : a, Tf32));
        const type = name.startsWith("textureSampleCompare") ? Tf32 : name === "textureGather" ? Vec(Tf32, 4) : texel;
        return call([smp, ...rest], type);
      }
      default:
        return this.fail(`built-in function '${name}' is not supported`, pos);
    }
  }
}

// ───────────────────────────── syntax tree queries ─────────────────────────────

function walk(n: unknown, f: (n: { kind: string } & Record<string, unknown>) => void): void {
  if (Array.isArray(n)) { for (const c of n) walk(c, f); return; }
  if (n === null || typeof n !== "object") return;
  const o = n as Record<string, unknown>;
  if (typeof o.kind === "string") f(o as { kind: string } & Record<string, unknown>);
  for (const k of Object.keys(o)) if (k !== "pos") walk(o[k], f);
}

/** `name` is read or written somewhere in `stmts`, its declaration `except` aside. */
function mentions(stmts: readonly StmtAst[], name: string, except: StmtAst): boolean {
  let found = false;
  walk(stmts, (n) => {
    if (n === (except as unknown)) return;
    if ((n.kind === "Ident" && n.name === name) || (n.kind === "Var" && n.name === name)) found = true;
  });
  return found;
}

/** The loop itself is continued somewhere in `stmts` (not a loop inside it). */
function continues(stmts: readonly StmtAst[]): boolean {
  const inner = (s: StmtAst): boolean => {
    switch (s.kind) {
      case "Continue": return true;
      case "If": return s.then.some(inner) || (s.else ?? []).some(inner);
      case "Block": return s.body.some(inner);
      case "Switch": return s.clauses.some((c) => c.body.some(inner));
      default: return false;
    }
  };
  return stmts.some(inner);
}

/** A name declared at the top of `body` is used in `continuing` (it would be out of scope in a `for` step). */
function declares(body: readonly StmtAst[], continuing: readonly StmtAst[]): boolean {
  return body.some((s) => s.kind === "Var" && mentions(continuing, s.name, s));
}

/** The statement ends its case on every path. */
function terminates(s: Stmt): boolean {
  switch (s.kind) {
    case "Break": case "Return": case "ReturnValue": case "Continue": case "Discard": return true;
    case "Sequential": case "Isolated": { const last = s.body[s.body.length - 1]; return last !== undefined && terminates(last); }
    case "If": return s.else !== undefined && terminates(s.then) && terminates(s.else);
    default: return false;
  }
}

/**
 * The local an entry builds its returned struct in, if every use of it is
 * an assignment to a whole member or `return <it>`:
 *
 *   var out: VsOut;  out.pos = …;  out.uv = …;  return out;
 *
 * Such a local is the IR's set of outputs, and the assignments are output
 * writes. (This is also the shape the WGSL emitter writes an entry in, so
 * a module it emitted reads back as it was.)
 */
function outputLocal(body: readonly StmtAst[], isReturnType: (t: TypeAst) => boolean): string | undefined {
  for (const s of body) {
    if (s.kind !== "Var" || s.decl !== "var" || s.init !== undefined || s.type === undefined || !isReturnType(s.type)) continue;
    const name = s.name;
    let ok = true;
    const allowed = new Set<unknown>();
    walk(body, (n) => {
      if (n.kind === "Var" && n.name === name && n !== (s as unknown)) ok = false;
      if (n.kind === "Assign" && n.op === "=") {
        const lhs = n.lhs as ExprAst | "_";
        if (lhs !== "_" && lhs.kind === "Member" && lhs.value.kind === "Ident" && lhs.value.name === name) allowed.add(lhs.value);
      }
      if (n.kind === "Return") {
        const v = n.value as ExprAst | undefined;
        if (v !== undefined && v.kind === "Ident" && v.name === name) allowed.add(v);
      }
    });
    walk(body, (n) => { if (n.kind === "Ident" && n.name === name && !allowed.has(n)) ok = false; });
    if (ok) return name;
  }
  return undefined;
}
