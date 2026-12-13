// WGSL functions as GLSL text, for hosts that splice a library of helper
// functions into shaders they emit for both targets (wombat.rendering's
// heap renderer: the atlas sampling prelude).
//
// The source is WGSL module scope: functions, constants and the textures
// and samplers they use, no entry point. The result is what the GLSL
// emitter writes for them — the precision lines of the sampler types, the
// `uniform` declarations (a texture and its sampler are one GLSL sampler
// under the TEXTURE's name), constants, functions — to be put after a
// shader's own preamble. Nothing is optimised away or inlined: every
// function keeps its name and signature.

import { parseWgsl } from "../wgsl/index.js";
import { legaliseTypes, reverseMatrixOps } from "../passes/index.js";
import { emitGlsl } from "../glsl/index.js";

const ENTRY = "_wgsl_library_entry";

export function wgslLibraryToGlsl(source: string, stage: "vertex" | "fragment" = "fragment"): string {
  const entry = stage === "fragment"
    ? `@fragment fn ${ENTRY}() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }`
    : `@vertex fn ${ENTRY}() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }`;
  const module = parseWgsl(`${source}\n${entry}\n`, { label: "wgsl library" });
  // (the passes every shader gets that change what is written, and none that drops or inlines a function)
  const text = emitGlsl(legaliseTypes(reverseMatrixOps(module), "glsl"), ENTRY).source;
  const lines = text.split("\n");
  // the entry: its output's declaration and `void main` to the end
  const main = lines.findIndex((l) => /^void main\(\)/.test(l));
  if (main < 0) throw new Error("wgslLibraryToGlsl: the emitted text has no main");
  return lines.slice(0, main)
    .filter((l) => !/^#version\b/.test(l) && !/^precision highp (float|int);/.test(l) && !/^layout\(location = 0\) out vec4 \w+;$/.test(l))
    .join("\n").trim() + "\n";
}
