import { describe, expect, it } from "vitest";
import { wgslLibraryToGlsl } from "@aardworx/wombat.shader";

describe("wgslLibraryToGlsl", () => {
  it("functions, constants and an array texture with its sampler", () => {
    const glsl = wgslLibraryToGlsl(`
@group(0) @binding(1) var pages: texture_2d_array<f32>;
@group(0) @binding(2) var smp: sampler;
const GAP: f32 = 4.0;
fn halve(x: f32) -> f32 { return x * 0.5 + GAP; }
fn pick(uv: vec2<f32>, layer: u32) -> vec4<f32> {
  let dims = vec2<f32>(textureDimensions(pages));
  if (layer >= textureNumLayers(pages)) { return vec4<f32>(0.0); }
  return textureSampleLevel(pages, smp, uv / dims, layer, halve(0.0));
}`);
    expect(glsl).not.toContain("#version");
    expect(glsl).not.toContain("void main");
    expect(glsl).toContain("precision highp sampler2DArray;");
    expect(glsl).toContain("uniform sampler2DArray pages;");
    expect(glsl).not.toContain("smp");
    expect(glsl).toMatch(/float halve\(float x\)/);
    expect(glsl).toMatch(/vec4 pick\(vec2 uv, uint layer\)/);
    expect(glsl).toMatch(/textureLod\(pages, vec3\(.*, float\(layer\)\), halve\(0\.0\)\)/);
    expect(glsl).toMatch(/textureSize\(pages, 0\)\.z/);
    expect(glsl).toMatch(/textureSize\(pages, 0\)\.xy/);
  });
});
