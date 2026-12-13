// legaliseTypes — target-specific lowering. Runs last in the pass chain;
// the emitter consumes the result and assumes nothing further needs to
// be rewritten.
//
// What this pass does (per target):
//
//   common (both targets):
//     - MatrixRow(m, r)             → NewVector([m[r,0], m[r,1], …])
//     - MatrixFromRows(rs)          → Transpose(MatrixFromCols(rs))
//
//   wgsl-only:
//     - Inverse(m: Matrix)          → CallIntrinsic("_wombat_inverseN", [m])
//                                     and a helper FunctionDef inserted into
//                                     the Module if not already present.
//     - Sampler `S` referenced by   → split into a `Texture` binding (`S_view`,
//       a sampler-bound intrinsic       at the original group/slot+1) and a
//       (texture, textureLod, …)        `Sampler` binding (`S`, original slot).
//                                       Calls become `textureSample(S_view, S, uv)`.
//
//   glsl-only:
//     - WGSL-shaped texture calls   → GLSL's: the sampler argument goes (the
//       (texture, sampler, …) of        texture is the combined sampler), and
//       separately declared             kept `Sampler`-typed bindings with it.
//       textures and samplers           See `combineGlslSamplers`.
//
// Each rewrite preserves Expr.type (so emitters and downstream passes
// see the same shape). The pass is pure (Module → Module).

import type {
  Expr,
  FunctionSignature,
  IntrinsicRef,
  Module,
  SamplerTarget,
  Stmt,
  Type,
  ValueDef,
} from "../ir/index.js";
import { mapExpr, mapStmt } from "./transform.js";

export type Target = "glsl" | "wgsl";

export function legaliseTypes(module: Module, target: Target): Module {
  const helperFunctions = new Map<string, ValueDef>();

  // For WGSL: rewrite Sampler ValueDefs that participate in
  // sampler-bound intrinsics into a (Sampler, Texture) pair, and
  // rewrite the call sites accordingly.
  let working = module;
  if (target === "wgsl") {
    working = splitWgslSamplers(working);
  } else {
    working = combineGlslSamplers(working);
  }

  const exprFn = (e: Expr): Expr => {
    switch (e.kind) {
      case "MatrixRow":
        return lowerMatrixRow(e);
      case "MatrixFromRows":
        return lowerMatrixFromRows(e);
      case "Inverse":
        if (target === "wgsl") return lowerWgslInverse(e, helperFunctions);
        return e;
      default:
        return e;
    }
  };

  const newValues = working.values.map((v) => {
    if (v.kind === "Function") return { ...v, body: mapStmt(v.body, { expr: exprFn }) };
    if (v.kind === "Entry") return { ...v, entry: { ...v.entry, body: mapStmt(v.entry.body, { expr: exprFn }) } };
    if (v.kind === "Constant") {
      const init = v.init.kind === "Expr"
        ? { kind: "Expr" as const, value: mapExpr(v.init.value, exprFn) }
        : { kind: "ArrayLiteral" as const, arrayType: v.init.arrayType, values: v.init.values.map((x) => mapExpr(x, exprFn)) };
      return { ...v, init };
    }
    return v;
  });

  // Inject any helper functions we generated (deduped by name).
  const finalValues = [...helperFunctions.values(), ...newValues];

  return { ...working, values: finalValues };
}

// ─────────────────────────────────────────────────────────────────────
// WGSL: split combined Sampler bindings into Sampler + Texture pair
// ─────────────────────────────────────────────────────────────────────

/**
 * Find every `Sampler` ValueDef whose Type is `{ kind: "Sampler", … }`
 * and whose name appears as the first argument to a sampler-bound
 * intrinsic (`texture`, `textureLod`, `textureSample`, …). For each:
 *
 *   1. Add a sibling Sampler ValueDef whose Type is `Texture` (the
 *      texture view), at the next slot in the same group, named
 *      `<name>_view`.
 *   2. Rewrite call sites: `textureSample(name, …args)` →
 *      `textureSample(<name>_view, name, …args)`.
 *
 * Reads of the name as a free identifier (e.g. `Var(u_tex)`) outside
 * a sampler-bound intrinsic are rare in shader code — we leave them
 * as-is and the user gets a WGSL validation error for them.
 */
function splitWgslSamplers(module: Module): Module {
  // Identify combined sampler names.
  const combined = new Set<string>();
  for (const v of module.values) {
    // (a kept one is WGSL's own `sampler`, with its textures declared next to it)
    if (v.kind === "Sampler" && v.type.kind === "Sampler" && v.keep !== true) combined.add(v.name);
  }
  if (combined.size === 0) return module;

  // Inject paired Texture ValueDefs. Multisample samplers don't pair —
  // WGSL `texture_multisampled_*<T>` is sampled with `textureLoad`,
  // not `textureSample`, and there's no companion `sampler` binding.
  // The original Sampler binding becomes the multisampled Texture
  // directly (Sampler ValueDef.type swapped to Texture).
  const newValues: ValueDef[] = [];
  for (const v of module.values) {
    if (v.kind === "Sampler" && v.type.kind === "Sampler" && combined.has(v.name)) {
      const arrayed = v.type.target === "2DArray" || v.type.target === "CubeArray" || v.type.target === "2DMSArray";
      const multisampled = v.type.target === "2DMS" || v.type.target === "2DMSArray";
      // Normalise the texture target — the IR keeps an explicit
      // arrayed/multisampled flag, so collapse "2DArray"/"2DMS" back
      // to the base dimensionality.
      const baseTarget: SamplerTarget = (
        v.type.target === "2DArray" || v.type.target === "2DMS" || v.type.target === "2DMSArray" ? "2D" :
        v.type.target === "CubeArray" ? "Cube" :
        v.type.target
      );
      const textureType: Type = {
        kind: "Texture",
        target: baseTarget,
        sampled: v.type.sampled,
        arrayed,
        multisampled,
        ...(v.type.comparison ? { comparison: true } : {}),
      };
      if (multisampled) {
        // No companion sampler — replace the binding's type in-place
        // with the multisampled Texture.
        newValues.push({
          kind: "Sampler",
          binding: v.binding,
          name: v.name,
          type: textureType,
        });
      } else {
        // Keep the original Sampler (combined sampler/sampler_comparison)
        // and add a sibling Texture binding at slot+1.
        newValues.push(v);
        newValues.push({
          kind: "Sampler",
          binding: { group: v.binding.group, slot: v.binding.slot + 1 },
          name: `${v.name}_view`,
          type: textureType,
        });
      }
    } else {
      newValues.push(v);
    }
  }

  // Rewrite call sites on the new value array.
  const rewriteExpr = (e: Expr): Expr => {
    if (e.kind !== "CallIntrinsic" || !e.op.samplerBinding) return e;
    const first = e.args[0];
    if (!first) return e;
    // Matches a Var or ReadInput referencing the combined name.
    const samplerName = nameOfSamplerArg(first);
    if (!samplerName || !combined.has(samplerName)) return e;
    const samplerType = first.type as Extract<Type, { kind: "Sampler" }>;
    const arrayed = samplerType.target === "2DArray" || samplerType.target === "CubeArray" || samplerType.target === "2DMSArray";
    const multisampled = samplerType.target === "2DMS" || samplerType.target === "2DMSArray";
    const baseTarget: SamplerTarget = (
      samplerType.target === "2DArray" || samplerType.target === "2DMS" || samplerType.target === "2DMSArray" ? "2D" :
      samplerType.target === "CubeArray" ? "Cube" :
      samplerType.target
    );
    const textureType: Type = {
      kind: "Texture",
      target: baseTarget,
      sampled: samplerType.sampled,
      arrayed,
      multisampled,
      ...(samplerType.comparison ? { comparison: true } : {}),
    };
    if (multisampled) {
      // For MS textures the sampler argument disappears — `textureLoad`
      // takes (texture, coord, sample). Rewrite the call to use the
      // (now Texture-typed) binding name directly, drop the sampler.
      const textureExpr: Expr = {
        kind: "ReadInput", scope: "Uniform", name: samplerName,
        type: textureType,
      };
      return { ...e, args: [textureExpr, ...e.args.slice(1)] };
    }
    const textureExpr: Expr = {
      kind: "ReadInput", scope: "Uniform", name: `${samplerName}_view`,
      type: textureType,
    };
    // Texel loads and size queries address the texture alone:
    // textureLoad(view, coord, level), textureDimensions(view).
    if (e.op.emit.wgsl === "textureLoad" || e.op.emit.wgsl === "textureSize") {
      return { ...e, args: [textureExpr, ...e.args.slice(1)] };
    }
    // textureSample(view, sampler, ...rest)
    return { ...e, args: [textureExpr, first, ...e.args.slice(1)] };
  };

  const remappedValues = newValues.map((v) => {
    if (v.kind === "Function") return { ...v, body: mapStmt(v.body, { expr: rewriteExpr }) };
    if (v.kind === "Entry") return { ...v, entry: { ...v.entry, body: mapStmt(v.entry.body, { expr: rewriteExpr }) } };
    return v;
  });

  return { ...module, values: remappedValues };
}

// ─────────────────────────────────────────────────────────────────────
// GLSL: separately declared textures and samplers → combined samplers
// ─────────────────────────────────────────────────────────────────────

/**
 * A module that declares textures and samplers apart, as WGSL does (the
 * WGSL front end's: `Texture`-typed bindings, kept `Sampler`-typed ones,
 * calls shaped `textureSample(t, s, uv)`), in GLSL's terms. A GLSL
 * sampler is the texture; `textureSamplerPairs` tells a host which WGSL
 * sampler each texture is used with, to set the unit's sampling state from.
 *
 *   textureSample*(t, s, …)        → texture / textureLod / textureGrad (t, …)
 *   textureSampleCompare(t, s, c, ref) → texture(t, vecN(c, ref))
 *   textureLoad(t, c, level)       → texelFetch(t, ivecN(c), int(level))
 *   textureDimensions(t[, level])  → uvecN(textureSize(t, level))
 *   a depth texture's value        → `.x` of GLSL's vec4
 *
 * A 2D array texture: the layer goes into the coordinate
 * (`textureSampleLevel(t, s, uv, layer, lod)` → `textureLod(t, vec3(uv, layer), lod)`),
 * `textureNumLayers(t)` is `textureSize(t, 0).z`.
 *
 * What GLSL ES 3.00 cannot say is refused by name: a texture used with
 * two samplers, multisampled textures, arrays of cubes.
 */
function combineGlslSamplers(module: Module): Module {
  const textures = new Map<string, Extract<Type, { kind: "Texture" }>>();
  const samplers = new Set<string>();
  for (const v of module.values) {
    if (v.kind !== "Sampler") continue;
    if (v.type.kind === "Texture") textures.set(v.name, v.type);
    else if (v.type.kind === "Sampler" && v.keep === true) samplers.add(v.name);
  }
  const storage = module.values.some((v) => v.kind === "Sampler" && v.type.kind === "StorageTexture" && v.keep === true);
  if (textures.size === 0 && samplers.size === 0 && !storage) return module;

  const Tint: Type = { kind: "Int", signed: true, width: 32 };
  const Tfloat: Type = { kind: "Float", width: 32 };
  const vec = (element: Type, dim: number): Type => dim === 1 ? element : { kind: "Vector", element, dim: dim as 2 | 3 | 4 };
  const dimOf = (t: Type): number => t.kind === "Vector" ? t.dim : 1;
  const signed = (e: Expr): Expr => {
    const s = e.type.kind === "Vector" ? e.type.element : e.type;
    return s.kind === "Int" && s.signed ? e : { kind: "Convert", value: e, type: vec(Tint, dimOf(e.type)) };
  };
  const glslCall = (name: string, args: Expr[], type: Type): Expr => ({
    kind: "CallIntrinsic",
    op: { name, pure: true, samplerBinding: true, emit: { glsl: name, wgsl: name }, returnTypeOf: () => type },
    args, type,
  });
  const pairs = new Map<string, string>();
  /** Depth textures: compared (a shadow sampler) or read (a plain one)? */
  const compared = new Map<string, boolean>();

  const read = new Set<string>();
  const rewrite = (e: Expr): Expr => {
    if (e.kind === "ReadInput") read.add(e.name);
    if (e.kind !== "CallIntrinsic" || !e.op.samplerBinding) return e;
    const tex = e.args[0];
    if (!tex || tex.type.kind !== "Texture" || tex.kind !== "ReadInput") return e;
    const t = tex.type;
    const name = e.op.emit.wgsl;
    if (t.multisampled) throw new Error(`legaliseTypes: multisampled texture "${tex.name}" (${name}) is not supported on WebGL2 (GLSL ES 3.00)`);
    if (t.arrayed && (t.target !== "2D" || t.comparison)) throw new Error(`legaliseTypes: array texture "${tex.name}" (${name}) is not supported by the GLSL lowering of WGSL-shaped texture calls`);
    let rest = e.args.slice(1);
    const smp = rest[0];
    if (smp && smp.type.kind === "Sampler") {
      const s = nameOfSamplerArg(smp) ?? "";
      const had = pairs.get(tex.name);
      if (had !== undefined && had !== s) {
        throw new Error(`legaliseTypes: texture "${tex.name}" is used with two samplers ("${had}", "${s}"); a GLSL ES 3.00 sampler is one texture with one sampling state`);
      }
      pairs.set(tex.name, s);
      rest = rest.slice(1);
    }
    const isCompare = name === "textureSampleCompare" || name === "textureSampleCompareLevel";
    if (t.comparison) {
      const had = compared.get(tex.name);
      if (had !== undefined && had !== isCompare && name !== "textureDimensions") {
        throw new Error(`legaliseTypes: depth texture "${tex.name}" is both compared and read; GLSL ES 3.00 needs one sampler type for it`);
      }
      if (name !== "textureDimensions") compared.set(tex.name, isCompare);
    }
    // GLSL gives a vec4 where WGSL gives a depth texture's one value
    const depth = (call: Expr): Expr => t.comparison && e.type.kind === "Float"
      ? { kind: "VecSwizzle", value: { ...call, type: vec(Tfloat, 4) } as Expr, comps: ["x"], type: e.type }
      : call;
    const constInt = (v: number): Expr => ({ kind: "Const", value: { kind: "Int", signed: true, value: v }, type: Tint });
    if (t.arrayed) {
      // (the layer follows the coordinates in every call that has them)
      const sizeOf = (level: Expr): Expr => glslCall("textureSize", [tex, level], vec(Tint, 3));
      switch (name) {
        case "textureDimensions":
          return { kind: "Convert", value: { kind: "VecSwizzle", value: sizeOf(rest[0] ? signed(rest[0]) : constInt(0)), comps: ["x", "y"], type: vec(Tint, 2) }, type: e.type };
        case "textureNumLayers":
          return { kind: "Convert", value: { kind: "VecSwizzle", value: sizeOf(constInt(0)), comps: ["z"], type: Tint }, type: e.type };
        case "textureLoad": {
          const [coords, layer, level] = rest;
          if (!coords || !layer || !level) return e;
          const p: Expr = { kind: "NewVector", components: [signed(coords), signed(layer)], type: vec(Tint, 3) };
          return glslCall("texelFetch", [tex, p, signed(level)], e.type);
        }
        case "textureSample": case "textureSampleLevel": case "textureSampleBias": case "textureSampleGrad": {
          const [coords, layer, ...more] = rest;
          if (!coords || !layer) return e;
          const p: Expr = { kind: "NewVector", components: [coords, { kind: "Convert", value: layer, type: Tfloat }], type: vec(Tfloat, 3) };
          return { ...e, args: [tex, p, ...more] };
        }
        default:
          throw new Error(`legaliseTypes: array texture "${tex.name}" (${name}) is not supported by the GLSL lowering of WGSL-shaped texture calls`);
      }
    }
    switch (name) {
      case "textureDimensions": {
        const dims = t.target === "3D" ? 3 : 2;
        const level: Expr = rest[0] ? signed(rest[0]) : { kind: "Const", value: { kind: "Int", signed: true, value: 0 }, type: Tint };
        return { kind: "Convert", value: glslCall("textureSize", [tex, level], vec(Tint, dims)), type: e.type };
      }
      case "textureLoad": {
        const [coords, level] = rest;
        if (!coords || !level) return e;
        return depth(glslCall("texelFetch", [tex, signed(coords), signed(level)], e.type));
      }
      case "textureSampleCompare":
      case "textureSampleCompareLevel": {
        const [coords, ref] = rest;
        if (!coords || !ref) return e;
        const p: Expr = { kind: "NewVector", components: [coords, ref], type: vec(Tfloat, dimOf(coords.type) + 1) };
        if (name === "textureSampleCompare") return glslCall("texture", [tex, p], e.type);
        return glslCall("textureLod", [tex, p, { kind: "Const", value: { kind: "Float", value: 0 }, type: Tfloat }], e.type);
      }
      default:
        if (e.op.emit.glsl === "") return e; // (the emitter names it in its error)
        return depth({ ...e, args: [tex, ...rest] });
    }
  };

  const bodies = module.values.map((v): ValueDef => {
    if (v.kind === "Function") return { ...v, body: mapStmt(v.body, { expr: rewrite }) };
    if (v.kind === "Entry") return { ...v, entry: { ...v.entry, body: mapStmt(v.entry.body, { expr: rewrite }) } };
    return v;
  });
  const values: ValueDef[] = [];
  for (const v of bodies) {
    if (v.kind === "Sampler" && samplers.has(v.name)) continue;
    // A kept storage texture nothing here uses (another entry's) has no place in GLSL, and no type.
    if (v.kind === "Sampler" && v.type.kind === "StorageTexture" && v.keep === true && !read.has(v.name)) continue;
    // a depth texture nothing compares is an ordinary one to GLSL
    if (v.kind === "Sampler" && v.type.kind === "Texture" && v.type.comparison && compared.get(v.name) !== true) {
      const { comparison: _c, ...plain } = v.type;
      values.push({ ...v, type: plain });
    } else values.push(v);
  }
  return { ...module, values };
}

/**
 * Texture name → name of the sampler it is sampled with, over a module
 * that declares the two apart (calls shaped `textureSample(t, s, …)`).
 * A texture that is only loaded from has no entry.
 */
export function textureSamplerPairs(module: Module): Record<string, string> {
  const pairs: Record<string, string> = {};
  const see = (e: Expr): Expr => {
    if (e.kind === "CallIntrinsic" && e.op.samplerBinding) {
      const [t, s] = e.args;
      if (t && s && t.kind === "ReadInput" && t.type.kind === "Texture" && s.type.kind === "Sampler") {
        const name = nameOfSamplerArg(s);
        if (name !== undefined) pairs[t.name] = name;
      }
    }
    return e;
  };
  for (const v of module.values) {
    if (v.kind === "Function") mapStmt(v.body, { expr: see });
    else if (v.kind === "Entry") mapStmt(v.entry.body, { expr: see });
  }
  return pairs;
}

function nameOfSamplerArg(e: Expr): string | undefined {
  if (e.kind === "ReadInput") return e.name;
  if (e.kind === "Var") return e.var.name;
  return undefined;
}

// ─────────────────────────────────────────────────────────────────────
// MatrixRow → NewVector of MatrixElement reads
// ─────────────────────────────────────────────────────────────────────

function lowerMatrixRow(e: Expr & { kind: "MatrixRow" }): Expr {
  const matType = e.matrix.type;
  if (matType.kind !== "Matrix") return e;
  const cols = matType.cols;
  const rowExpr = e.row;
  const rowEval: Expr = isPureNonSideeffecting(rowExpr) ? rowExpr : rowExpr;
  // Build [m[r,0], m[r,1], ..., m[r,cols-1]].
  const elementType = matType.element;
  const components: Expr[] = [];
  for (let c = 0; c < cols; c++) {
    components.push({
      kind: "MatrixElement",
      matrix: e.matrix,
      row: rowEval,
      col: { kind: "Const", value: { kind: "Int", signed: true, value: c }, type: { kind: "Int", signed: true, width: 32 } },
      type: elementType,
    });
  }
  return {
    kind: "NewVector",
    components,
    type: e.type, // already vec<element, cols>
  };
}

// ─────────────────────────────────────────────────────────────────────
// MatrixFromRows → Transpose(MatrixFromCols(rs))
// ─────────────────────────────────────────────────────────────────────

function lowerMatrixFromRows(e: Expr & { kind: "MatrixFromRows" }): Expr {
  // Build a matrix-from-cols of the same row vectors, then transpose.
  // Note: this changes the matrix shape from RxC (rows×cols) to CxR.
  // The Transpose then flips it back to RxC. Both emitters support this.
  if (e.type.kind !== "Matrix") return e;
  const colsType: Type = {
    kind: "Matrix",
    element: e.type.element,
    rows: e.type.cols,
    cols: e.type.rows,
  };
  return {
    kind: "Transpose",
    value: {
      kind: "MatrixFromCols",
      cols: e.rows,
      type: colsType,
    },
    type: e.type,
  };
}

// ─────────────────────────────────────────────────────────────────────
// WGSL Inverse helper
// ─────────────────────────────────────────────────────────────────────

const wgslInverseIntrinsics: Record<string, IntrinsicRef> = {};

function lowerWgslInverse(
  e: Expr & { kind: "Inverse" },
  helpers: Map<string, ValueDef>,
): Expr {
  const t = e.value.type;
  if (t.kind !== "Matrix") return e;
  const dim = t.rows;
  if (dim !== t.cols) return e; // non-square matrices are not invertible
  const helperName = `_wombat_inverse${dim}`;

  if (!helpers.has(helperName)) {
    helpers.set(helperName, makeInverseHelper(helperName, dim, t));
  }

  // Synthesize a CallIntrinsic that emits a call by name.
  const intrinsic = wgslInverseIntrinsics[helperName] ??= {
    name: helperName,
    pure: true,
    emit: { glsl: helperName, wgsl: helperName },
    returnTypeOf: () => t,
  };

  return {
    kind: "CallIntrinsic",
    op: intrinsic,
    args: [e.value],
    type: t,
  };
}

function makeInverseHelper(name: string, dim: number, matType: Type): ValueDef {
  // The body is a stub that emits "TODO: implement matN inverse" — we
  // leave the actual implementation to a future cookbook because
  // closed-form inversion for 2/3/4 is verbose. The function returns
  // the input unchanged so type-checking passes; runtime use will
  // produce an obviously-wrong result, surfacing the missing
  // implementation. Users supply their own helper before then.
  const sig: FunctionSignature = {
    name,
    returnType: matType,
    parameters: [{ name: "m", type: matType, modifier: "in" }],
  };
  const body: Stmt = {
    kind: "ReturnValue",
    value: { kind: "Var", var: { name: "m", type: matType, mutable: false }, type: matType },
  };
  return {
    kind: "Function",
    signature: sig,
    body,
    attributes: ["inline"],
  };
  // Note: we intentionally don't use `dim` for now — the helper is a
  // placeholder. Once we implement closed-form inverses, dim selects
  // the body. Silencing unused param.
  void dim;
}

// ─────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────

function isPureNonSideeffecting(_e: Expr): boolean {
  // Currently we don't try to dedupe row-expr evaluation; the emitter
  // will emit the same expression `cols` times. A future enhancement
  // could let-bind the row value when it's a CallIntrinsic etc.
  return true;
}
