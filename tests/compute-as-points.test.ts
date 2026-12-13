// computeAsPoints: a compute module as vertex + fragment modules, one a
// write site, and the IR it needs (module variables, struct constructors,
// bit casts).
import { describe, expect, it } from "vitest";
import { parseWgsl } from "@aardworx/wombat.shader/wgsl";
import { parseShader } from "@aardworx/wombat.shader/frontend";
import { stage, compileModule } from "@aardworx/wombat.shader";
import { computeAsPoints, COMPUTE_POINTS, deferredLayout } from "@aardworx/wombat.shader/passes";
import type { Module, Type, ValueDef } from "@aardworx/wombat.shader/ir";

const Tf32: Type = { kind: "Float", width: 32 };
const Tu32: Type = { kind: "Int", signed: false, width: 32 };
const Cell: Type = { kind: "Struct", name: "Cell", fields: [
  { name: "v", type: { kind: "Vector", element: Tf32, dim: 3 } }, { name: "n", type: Tu32 },
] } as Type;
const cells: Type = { kind: "Array", element: Cell, length: "runtime" };
const words: Type = { kind: "Array", element: Tu32, length: "runtime" };

function compute(source: string): Module {
  const sb = (name: string, slot: number, layout: Type): ValueDef => ({ kind: "StorageBuffer", binding: { group: 0, slot }, name, layout, access: "read" });
  const uniform: ValueDef = { kind: "Uniform", uniforms: [{ name: "count", type: Tu32, group: 0, slot: 3, buffer: "params" }] };
  const parsed = parseShader({
    source, entries: [{ name: "csMain", stage: "compute" }],
    externalTypes: new Map<string, Type>([["cells", cells], ["Cell", Cell], ["sums", words], ["out", words], ["count", Tu32]]),
  });
  return { ...parsed, values: [sb("cells", 0, cells), sb("sums", 1, words), sb("out", 2, words), uniform, ...parsed.values] };
}

describe("computeAsPoints", () => {
  const source = `
    declare const cells: Cell[];
    declare const sums: number[];
    declare const out: number[];
    declare const count: u32;
    /** @workgroupSize 4 2 1 */
    export function csMain(b: ComputeBuiltins): void {
      const i = b.globalInvocationId.x as i32;
      const n = count as i32;
      out[i] = sums[i];
      for (let j = 1; j < n; j++) { sums[i * 8 + j] = sums[i * 8 + j - 1] + sums[i * 8 + j]; }
      const c = cells[i];
      if (c.n == (0 as u32)) { return; }
      cells[i].v = new V3f(c.v.y, c.v.x, c.n as f32);
    }`;

  it("finds the sites, what they cost and what has to be logged", () => {
    const p = computeAsPoints(compute(source), { widthLog2: 12 });
    expect(p.workgroupSize).toEqual([4, 2, 1]);
    expect(p.sites.map((s) => [s.target, s.kind, s.points, s.logged])).toEqual([
      ["out", "buffer", 1, false],
      ["sums", "buffer", 1, true],   // read again in the next round of the loop
      ["cells", "buffer", 3, false], // only read before it is written
    ]);
    expect(p.logged).toEqual(["sums"]);
    expect(p.sites.map((s) => s.runs((name) => name === "count" ? 6 : undefined))).toEqual([1, 5, 1]);
  });

  it("a loop without bounds it can read needs maxLoopWrites", () => {
    const src = `
      declare const out: number[];
      /** @workgroupSize 1 1 1 */
      export function csMain(b: ComputeBuiltins): void {
        let k = b.globalInvocationId.x as i32;
        while (k > 0) { out[k] = 1 as u32; k = k / 2; }
      }`;
    expect(() => computeAsPoints(compute(src), { widthLog2: 12 })).toThrow(/maxLoopWrites/);
    expect(computeAsPoints(compute(src), { widthLog2: 12, maxLoopWrites: 9 }).sites[0]!.runs(() => undefined)).toBe(9);
  });

  it("each site compiles to a vertex and a fragment stage, for both targets", () => {
    const p = computeAsPoints(compute(source), { widthLog2: 12 });
    for (let k = 0; k < p.sites.length; k++) {
      const glsl = stage(p.module(k, 16)).compile({ target: "glsl" });
      expect(glsl.stages.map((s) => s.stage)).toEqual(["vertex", "fragment"]);
      const vs = glsl.stages[0]!.source;
      // the compute body is a function of its own (it may return early), its state module variables
      expect(vs).toContain("void _cs_body()");
      expect(vs).toMatch(/^bool _cs_on;$/m);
      expect(vs).toMatch(/^flat out uvec4 _cs_out;$/m);
      // loads are loads of words: a logged buffer through its log, a struct from its members
      expect(vs).toContain("uint _cs_load_sums(uint w)");
      expect(vs).toContain("struct Cell {");
      expect(vs).toMatch(/Cell\(vec3\(uintBitsToFloat\(/);
      expect(glsl.interface.uniformBlocks.map((b) => b.name)).toContain(COMPUTE_POINTS.block);

      const wgsl = stage(p.module(k, 16)).compile({ target: "wgsl" }).stages[0]!.source;
      expect(wgsl).toContain("var<private> _cs_on: bool;");
      expect(wgsl).toContain("var<private> _cs_lw_sums: array<u32, 16>;");
      expect(wgsl).toMatch(/Cell\(vec3<f32>\(bitcast<f32>\(/);
      expect(wgsl).toMatch(/var<storage, read> cells: array<u32>;/);
    }
  });

  it("refuses what cannot be drawn", () => {
    const helper = `
      declare const out: number[];
      function put(i: i32): void { out[i] = 1 as u32; }
      /** @workgroupSize 1 1 1 */
      export function csMain(b: ComputeBuiltins): void { put(b.globalInvocationId.x as i32); }`;
    const sb: ValueDef = { kind: "StorageBuffer", binding: { group: 0, slot: 0 }, name: "out", layout: words, access: "read" };
    const parsed = parseShader({
      source: helper, entries: [{ name: "csMain", stage: "compute" }], helpers: ["put"],
      externalTypes: new Map<string, Type>([["out", words]]),
    });
    expect(() => computeAsPoints({ ...parsed, values: [sb, ...parsed.values] }, { widthLog2: 12 })).toThrow(/other than the entry/);
  });
});

describe("computeAsPoints: a storage buffer that is one struct", () => {
  it("is written whole and by member, and read back", async () => {
    const { parseWgsl } = await import("@aardworx/wombat.shader/wgsl");
    const { computeAsPoints } = await import("@aardworx/wombat.shader/passes");
    const { compileModule } = await import("@aardworx/wombat.shader");
    const module = parseWgsl(`
      struct Result { found: u32, px: i32, d: f32, v: vec2<f32> };
      @group(0) @binding(0) var<storage, read_write> result: Result;
      @group(0) @binding(1) var<storage, read> src: array<u32>;
      @compute @workgroup_size(1)
      fn main() {
        var r: Result;
        r.found = src[0];
        r.px = 3;
        result = r;
        result.d = f32(result.px) * 2.0;
      }`);
    const points = computeAsPoints(module, { widthLog2: 12 });
    expect(points.sites.map((s) => [s.target, s.points])).toEqual([["result", 5], ["result", 1]]);
    expect(points.logged).toEqual(["result"]);
    for (let k = 0; k < points.sites.length; k++) {
      const glsl = compileModule(points.module(k, 16), { target: "glsl" });
      expect(glsl.stages.length).toBe(2);
    }
  });
});

describe("computeAsPoints: deferred buffers", () => {
  const src = `
struct P { n: u32 };
@group(0) @binding(0) var<uniform> params: P;
@group(0) @binding(1) var<storage, read_write> heap: array<f32>;
@group(0) @binding(2) var<storage, read> recs: array<u32>;
fn store(at: u32, v: vec4<f32>) {
  heap[at] = v.x; heap[at + 1u] = v.y; heap[at + 2u] = v.z; heap[at + 3u] = v.w;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.n) { return; }
  let a = recs[gid.x * 2u];
  let o = recs[gid.x * 2u + 1u];
  store(o, vec4<f32>(heap[a], heap[a + 1u], heap[a + 2u], heap[a + 3u]) * 2.0);
}`;
  it("a write inside a function needs deferredWrites", () => {
    expect(() => computeAsPoints(parseWgsl(src, { entryPoints: ["main"] }), { widthLog2: 12 })).toThrow(/deferredWrites/);
  });
  it("one deferred site; log pass and scatter pass emit GLSL", () => {
    const p = computeAsPoints(parseWgsl(src, { entryPoints: ["main"] }), { widthLog2: 12, deferredWrites: 4 });
    expect(p.sites.length).toBe(1);
    expect(p.sites[0]!.deferred).toBe(true);
    const log = compileModule(p.module(0, 16, { attachments: 4, wide: false }), { target: "glsl" });
    const fs = log.stages.find((s) => s.stage === "fragment")!.source;
    expect(fs).toContain("gl_FragCoord");
    expect(fs).toContain("_cs_o3");
    const sc = compileModule(p.scatter(), { target: "glsl" });
    const vs = sc.stages.find((s) => s.stage === "vertex")!.source;
    expect(vs).toContain("_cs_sa");
    expect(vs).toContain("texelFetch");
    if (process.env.SHOW) console.log(fs, vs);
  });
  it("four words a texel: entries are texels; a buffer with limit 0 is not drawn", () => {
    const p = computeAsPoints(parseWgsl(src, { entryPoints: ["main"] }), { widthLog2: 12, deferredWrites: { heap: 2 } });
    const t = { attachments: 8, wide: true };
    expect(deferredLayout(t)).toEqual({ headers: 2, values: 6, entries: 6 });
    const log = compileModule(p.module(0, 16, t), { target: "glsl" });
    const fs = log.stages.find((s) => s.stage === "fragment")!.source;
    expect(fs).toContain("_cs_put_heap");
    expect(fs).toContain("_cs_o7");
    expect(fs).not.toContain("_cs_o8");
    const vs = compileModule(p.scatter(t), { target: "glsl" }).stages.find((s) => s.stage === "vertex")!.source;
    expect(vs).toContain("_cs_h1");
    expect(vs).toContain("_cs_v5");
    if (process.env.SHOW) console.log(fs, vs);
    expect(computeAsPoints(parseWgsl(src, { entryPoints: ["main"] }), { widthLog2: 12, deferredWrites: { heap: 0 } }).sites.length).toBe(0);
  });
});
