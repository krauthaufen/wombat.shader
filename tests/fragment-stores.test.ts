import { describe, expect, it } from "vitest";
import { parseWgsl } from "@aardworx/wombat.shader/wgsl";
import { splitFragmentStores } from "@aardworx/wombat.shader/passes";
import { compileModule } from "@aardworx/wombat.shader";

const src = (coord: string) => /* wgsl */`
@group(0) @binding(0) var pick: texture_2d<f32>;
@group(0) @binding(1) var outp: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var ids: texture_storage_2d<r32uint, write>;
struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) vi: u32) -> VOut { var o: VOut; o.pos = vec4f(0.0); o.uv = vec2f(0.0); return o; }
@fragment fn fs(i: VOut) -> @location(0) vec4f {
  let px = ${coord};
  let own = textureLoad(pick, px, 0);
  if (own.x > 0.5) { textureStore(outp, px, own); }
  textureStore(ids, px, vec4u(7u, 0u, 0u, 0u));
  if (own.y > 0.5) { discard; }
  return own;
}`;
const glsl = (m: Parameters<typeof compileModule>[0]) => compileModule(m, { target: "glsl" }).stages.find((s) => s.stage === "fragment")!.source;

describe("splitFragmentStores", () => {
  it("a module without the stores, and one a storage texture putting out its value", () => {
    const split = splitFragmentStores(parseWgsl(src("vec2i(i.pos.xy)"), { entryPoints: ["vs", "fs"] }))!;
    expect(split.stores.map((s) => [s.name, s.group, s.binding, s.format])).toEqual([["outp", 0, 1, "rgba32float"], ["ids", 0, 2, "r32uint"]]);
    const main = glsl(split.main);
    expect(main).not.toContain("imageStore");
    expect(main).toContain("discard");
    const out = glsl(split.stores[0]!.module);
    if (process.env.SHOW) console.log(out);
    expect(out).toMatch(/out vec4 _fs_store/);
    expect(out).toContain("_fs_stored");
    expect(glsl(split.stores[1]!.module)).toMatch(/out uvec4 _fs_store/);
  });
  it("none without stores; a store at another pixel is refused", () => {
    expect(splitFragmentStores(parseWgsl(`@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }`))).toBeUndefined();
    expect(() => splitFragmentStores(parseWgsl(src("vec2i(i.pos.xy) + vec2i(1, 0)"), { entryPoints: ["vs", "fs"] }))).toThrow(/another pixel/);
  });
});
