// WGSL built-in functions as IR intrinsics.
//
// The table of the TypeScript front end (frontend/intrinsics.ts) is
// reused wherever it has the function; what is listed here is what WGSL
// has beyond it. An empty GLSL spelling means GLSL ES 3.00 has nothing
// for it: the GLSL emitter refuses such a call by name.

import type { IntrinsicRef, Type } from "../ir/index.js";
import { INTRINSICS } from "../frontend/intrinsics.js";

const same = (args: readonly Type[]): Type => args[0] ?? { kind: "Float", width: 32 };

function extra(name: string, glsl: string, more: Partial<IntrinsicRef> = {}): IntrinsicRef {
  return { name, pure: true, emit: { glsl, wgsl: name }, returnTypeOf: same, ...more };
}

const EXTRA: Record<string, IntrinsicRef> = {
  // WGSL rounds halfway cases to even; GLSL's `round` may pick either.
  round: extra("round", "roundEven"),
  fma: extra("fma", ""),
  countLeadingZeros: extra("countLeadingZeros", ""),
  countTrailingZeros: extra("countTrailingZeros", ""),
  // select(f, t, cond) with a vector of bools: GLSL's mix takes one.
  select: extra("select", "mix"),
  // (texture[, level]); for GLSL `legaliseTypes` turns it into textureSize.
  textureDimensions: extra("textureDimensions", "", { samplerBinding: true }),
  textureNumLevels: extra("textureNumLevels", "", { samplerBinding: true }),
  textureNumLayers: extra("textureNumLayers", "", { samplerBinding: true }),
  textureNumSamples: extra("textureNumSamples", "", { samplerBinding: true }),
  textureGather: extra("textureGather", "", { samplerBinding: true }),
  textureSampleBias: extra("textureSampleBias", "texture", { samplerBinding: true }),
  textureSampleCompareLevel: extra("textureSampleCompareLevel", "", { samplerBinding: true }),
  // The WGSL emitter writes the `&` in front of the buffer.
  arrayLength: extra("arrayLength", ""),
};

/** WGSL name → name in the TypeScript front end's table, where they differ. */
const RENAMED: Record<string, string> = {
  inverseSqrt: "inversesqrt",
  faceForward: "faceforward",
  dpdx: "dFdx", dpdy: "dFdy",
  dpdxFine: "dFdxFine", dpdyFine: "dFdyFine",
  dpdxCoarse: "dFdxCoarse", dpdyCoarse: "dFdyCoarse",
  textureSample: "texture",
  textureSampleLevel: "textureLod",
  textureSampleGrad: "textureGrad",
};

/** The intrinsic a WGSL built-in function is in the IR. */
export function wgslIntrinsic(name: string): IntrinsicRef | undefined {
  return EXTRA[name] ?? INTRINSICS[RENAMED[name] ?? name];
}

/** Functions whose value is that of an argument: (x) → typeof x, component-wise. */
export const COMPONENTWISE = new Set([
  "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
  "exp", "exp2", "log", "log2", "sqrt", "inverseSqrt", "floor", "ceil", "round", "trunc", "fract",
  "abs", "sign", "degrees", "radians", "atan2", "pow", "min", "max", "clamp", "mix", "step",
  "smoothstep", "fma", "normalize", "reflect", "refract", "faceForward",
  "dpdx", "dpdy", "dpdxFine", "dpdyFine", "dpdxCoarse", "dpdyCoarse", "fwidth", "fwidthFine", "fwidthCoarse",
  "countOneBits", "reverseBits", "firstLeadingBit", "firstTrailingBit", "countLeadingZeros", "countTrailingZeros",
]);

/** Of those, the ones that also take integers (an all-integer call stays one). */
export const INTEGER_TOO = new Set([
  "abs", "sign", "min", "max", "clamp",
  "countOneBits", "reverseBits", "firstLeadingBit", "firstTrailingBit", "countLeadingZeros", "countTrailingZeros",
]);

/** What a call folds to when every argument is an abstract number. */
export const CONST_FOLD: Record<string, (...a: number[]) => number> = {
  abs: Math.abs, min: Math.min, max: Math.max, sign: Math.sign,
  clamp: (x, lo, hi) => Math.min(Math.max(x, lo), hi),
  floor: Math.floor, ceil: Math.ceil, trunc: Math.trunc,
  fract: (x) => x - Math.floor(x),
  sqrt: Math.sqrt, inverseSqrt: (x) => 1 / Math.sqrt(x), pow: Math.pow,
  exp: Math.exp, exp2: (x) => Math.pow(2, x), log: Math.log, log2: Math.log2,
  sin: Math.sin, cos: Math.cos, tan: Math.tan, asin: Math.asin, acos: Math.acos, atan: Math.atan,
  atan2: Math.atan2, sinh: Math.sinh, cosh: Math.cosh, tanh: Math.tanh,
  radians: (x) => x * Math.PI / 180, degrees: (x) => x * 180 / Math.PI,
  step: (edge, x) => x >= edge ? 1 : 0,
  mix: (a, b, t) => a * (1 - t) + b * t,
  saturate: (x) => Math.min(Math.max(x, 0), 1),
};
