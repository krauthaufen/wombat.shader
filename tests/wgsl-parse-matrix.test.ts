// parseWgsl and the matrix convention: a parsed module is in the IR's
// convention (the transpose of the target's), so that compiling it gives
// back what the source said. Checked on text and, on Dawn, on numbers:
// the source and what it compiles to compute the same values.
import { describe, expect, it } from "vitest";
import { parseWgsl } from "@aardworx/wombat.shader/wgsl";
import { compileModule } from "@aardworx/wombat.shader";
import { getDevice, validateWgsl, formatFailure } from "./_wgsl-validator.js";

const SOURCE = /* wgsl */ `
struct U {
  m: mat4x4<f32>,
  n: mat3x2<f32>,   // 3 columns of 2
  k: mat2x3<f32>,   // 2 columns of 3
  v: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> ms: array<mat3x3<f32>>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@group(0) @binding(3) var<storage, read_write> mo: array<mat2x3<f32>>;

const C = mat2x2<f32>(1.0, 2.0, 3.0, 4.0);
const D = mat2x2<f32>(vec2<f32>(5.0, 6.0), vec2<f32>(7.0, 8.0));
const CD = C * D;
const C1 = C[1];
var<private> at: u32 = 0u;

fn put(x: f32) { o[at] = x; at += 1u; }
fn put2(x: vec2<f32>) { put(x.x); put(x.y); }
fn put3(x: vec3<f32>) { put(x.x); put(x.y); put(x.z); }
fn put4(x: vec4<f32>) { put(x.x); put(x.y); put(x.z); put(x.w); }
fn put33(x: mat3x3<f32>) { put3(x[0]); put3(x[1]); put3(x[2]); }
fn put44(x: mat4x4<f32>) { put4(x[0]); put4(x[1]); put4(x[2]); put4(x[3]); }
fn twice(a: mat3x3<f32>, x: vec3<f32>) -> vec3<f32> { return a * (a * x); }

@compute @workgroup_size(1)
fn main() {
  let v3 = u.v.xyz;
  // matrix * vector, vector * matrix
  put4(u.m * u.v);
  put4(u.v * u.m);
  put3(ms[0] * v3);
  put3(v3 * ms[1]);
  put2(u.n * v3);              // mat3x2 * vec3 -> vec2
  put3(u.v.xy * u.n);          // vec2 * mat3x2 -> vec3
  put3(u.k * u.v.xy);          // mat2x3 * vec2 -> vec3
  // matrix * matrix, also not square, and chains
  put44(u.m * u.m);
  put33(ms[0] * ms[1]);
  put33(u.k * u.n);            // mat2x3 * mat3x2 -> mat3x3
  let nk = u.n * u.k;          // mat3x2 * mat2x3 -> mat2x2
  put2(nk[0]); put2(nk[1]);
  put3(ms[0] * ms[1] * v3);
  put3(v3 * ms[0] * ms[1]);
  put3(twice(ms[1], v3));
  // columns and elements
  put4(u.m[1]);
  put(u.m[2][3]);
  put(u.n[2][1]);
  put(ms[1][0][2]);
  var i = 1;
  put3(ms[0][i]);
  // constructors: from columns, from numbers, from a matrix's parts
  let a = mat3x3<f32>(vec3<f32>(1.0, 2.0, 3.0), vec3<f32>(4.0, 5.0, 6.0), vec3<f32>(7.0, 8.0, 10.0));
  let b = mat3x3<f32>(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0);
  put33(a); put33(b); put3(a * v3); put3(v3 * b);
  let up = mat3x3<f32>(u.m[0].xyz, u.m[1].xyz, u.m[2].xyz);
  put33(up);
  let r = mat2x3<f32>(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);
  put3(r[1]); put3(r * vec2<f32>(1.0, 10.0));
  // transpose
  put44(transpose(u.m));
  put4(transpose(u.m) * u.v);
  let tn = transpose(u.n);     // mat2x3
  put3(tn[0]); put3(tn[1]);
  put3(transpose(u.n) * u.v.xy);
  put33(transpose(ms[0] * ms[1]));
  put(determinant(ms[1]));
  // writes: a column, an element, a whole matrix
  var w = ms[0];
  w[1] = vec3<f32>(9.0, 8.0, 7.0);
  w[2][0] = 42.0;
  put33(w);
  w = ms[1] * w;
  put33(w);
  // component-wise
  put33(ms[0] + ms[1]);
  put33(ms[0] * 2.0);
  put33(0.5 * ms[1] - ms[0]);
  // module-scope constants
  put2(C[0]); put2(C[1]); put2(D[1]); put2(CD[0]); put2(CD[1]); put2(C1);
  put2(C * vec2<f32>(1.0, 10.0)); put2(vec2<f32>(1.0, 10.0) * D);
  // matrices written to a buffer
  mo[0] = u.k;
  mo[1] = mat2x3<f32>(ms[0][2], ms[1][0]);
  mo[2] = transpose(u.n);
  mo[3][1] = v3;
  mo[3][0][2] = 5.0;
}
`;

const f32s = (n: number, f: (i: number) => number): Float32Array => Float32Array.from({ length: n }, (_, i) => f(i));

/** Runs `main` of `code` over the same buffers and returns what it wrote. */
async function run(code: string): Promise<{ o: Float32Array; mo: Float32Array }> {
  const dev = await getDevice();
  dev.pushErrorScope("validation");
  const module = dev.createShaderModule({ code });
  // U: m at 0 (64), n at 64 (3 columns of 8), k at 96 (2 columns of 16), v at 128; size 144
  const ub = new Float32Array(36);
  ub.set(f32s(16, (i) => ((i * 7) % 11) - 4 + (i % 3) * 0.25), 0);
  ub.set([1.5, -2, 0.5, 3, 4, -1], 16);
  ub.set([2, -1, 0.5, 0, 3, 1.5, -2, 0], 24);
  ub.set([1, -2, 3, 0.5], 32);
  // two mat3x3 (3 columns of vec3 padded to 16 bytes)
  const sb = f32s(24, (i) => (i % 4 === 3 ? 0 : ((i * 5) % 7) - 3 + (i % 2) * 0.5));
  const mk = (data: Float32Array | number, usage: number): GPUBuffer => {
    const size = typeof data === "number" ? data : data.byteLength;
    const b = dev.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    if (typeof data !== "number") dev.queue.writeBuffer(b, 0, data);
    return b;
  };
  const buffers = [mk(ub, GPUBufferUsage.UNIFORM), mk(sb, GPUBufferUsage.STORAGE), mk(4 * 512, GPUBufferUsage.STORAGE), mk(4 * 32, GPUBufferUsage.STORAGE)];
  const types: GPUBufferBindingType[] = ["uniform", "read-only-storage", "storage", "storage"];
  const layout = dev.createBindGroupLayout({ entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
  const pipeline = dev.createComputePipeline({ layout: dev.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module, entryPoint: "main" } });
  const group = dev.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const enc = dev.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(1); pass.end();
  const read = [2, 3].map((k) => {
    const r = dev.createBuffer({ size: buffers[k]!.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    enc.copyBufferToBuffer(buffers[k]!, 0, r, 0, r.size);
    return r;
  });
  dev.queue.submit([enc.finish()]);
  const out: Float32Array[] = [];
  for (const r of read) { await r.mapAsync(GPUMapMode.READ); out.push(new Float32Array(r.getMappedRange().slice(0))); r.unmap(); }
  const err = await dev.popErrorScope();
  if (err) throw new Error(err.message);
  return { o: out[0]!, mo: out[1]! };
}

function close(a: Float32Array, b: Float32Array): number {
  let worst = 0;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i]! - b[i]!) / Math.max(1, Math.abs(a[i]!)));
  return worst;
}

describe("parseWgsl: matrices", () => {
  it("the source and what it compiles to compute the same numbers (Dawn)", async () => {
    const want = await run(SOURCE);
    // the reference run did something: values written, not all alike
    expect(new Set(want.o.slice(0, 300)).size).toBeGreaterThan(60);
    for (const skipOptimisations of [true, false]) {
      const compiled = compileModule(parseWgsl(SOURCE), { target: "wgsl", skipOptimisations }).stages[0]!.source;
      const v = await validateWgsl(compiled);
      expect(v.ok, formatFailure(v)).toBe(true);
      const got = await run(compiled);
      expect(close(want.o, got.o)).toBeLessThan(1e-5);
      expect(close(want.mo, got.mo)).toBeLessThan(1e-5);
      // … and once more through the front end
      const again = await run(compileModule(parseWgsl(compiled), { target: "wgsl", skipOptimisations }).stages[0]!.source);
      expect(close(want.o, again.o)).toBeLessThan(1e-5);
      expect(close(want.mo, again.mo)).toBeLessThan(1e-5);
    }
  }, 60000);

  it("skipMatrixReversal gives the transposed program: not for parsed modules", async () => {
    // (square matrices only, so that the transposed program is still a valid one)
    const src = `
      struct U { m: mat4x4<f32>, n: mat3x2<f32>, k: mat2x3<f32>, v: vec4<f32> }
      @group(0) @binding(0) var<uniform> u: U;
      @group(0) @binding(2) var<storage, read_write> o: array<f32>;
      @compute @workgroup_size(1) fn main() { let r = u.m * u.v; o[0] = r.x; o[1] = r.y; o[2] = r.z; o[3] = r.w; }`;
    const want = await run(src);
    const compile = (skipMatrixReversal: boolean): string => compileModule(parseWgsl(src), { target: "wgsl", skipMatrixReversal }).stages[0]!.source;
    expect(close(want.o, (await run(compile(false))).o)).toBeLessThan(1e-5);
    expect(close(want.o, (await run(compile(true))).o)).toBeGreaterThan(1e-2);
  }, 60000);

  const body = (code: string, target: "wgsl" | "glsl"): string => {
    const src = `
      struct U { m: mat4x4<f32>, n: mat3x2<f32>, v: vec4<f32> }
      @group(0) @binding(0) var<uniform> u: U;
      @group(0) @binding(1) var<storage, read_write> o: array<vec4<f32>>;
      @compute @workgroup_size(1) fn main() { ${code} }`;
    return compileModule(parseWgsl(src), { target, skipOptimisations: true }).stages[0]!.source;
  };

  it("every form reads back as written, in WGSL", () => {
    expect(body("o[0] = u.m * u.v;", "wgsl")).toContain("o[0i] = (u.u_m * u.u_v);");
    expect(body("o[0] = u.v * u.m;", "wgsl")).toContain("o[0i] = (u.u_v * u.u_m);");
    expect(body("o[0] = (u.m * u.m)[1];", "wgsl")).toContain("o[0i] = (u.u_m * u.u_m)[1i];");
    expect(body("o[0] = u.m[2];", "wgsl")).toContain("o[0i] = u.u_m[2i];");
    expect(body("o[0].x = u.m[2][3];", "wgsl")).toContain("o[0i].x = u.u_m[2i][3i];");
    expect(body("o[0].x = u.n[2][1];", "wgsl")).toContain("o[0i].x = u.u_n[2i][1i];");
    expect(body("let a = mat2x2<f32>(u.v.xy, u.v.zw); o[0] = vec4<f32>(a[1], 0.0, 0.0);", "wgsl"))
      .toContain("let a: mat2x2<f32> = mat2x2<f32>(u.u_v.xy, u.u_v.zw);");
    expect(body("let a = mat3x2<f32>(1.0, 2.0, 3.0, 4.0, 5.0, 6.0); o[0] = vec4<f32>(a[2], 0.0, 0.0);", "wgsl"))
      .toContain("let a: mat3x2<f32> = mat3x2<f32>(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f);");
    expect(body("let t = transpose(u.n); o[0] = vec4<f32>(t[1], 0.0);", "wgsl")).toContain("let t: mat2x3<f32> = transpose(u.u_n);");
    expect(body("var w = u.m; w[1] = u.v; w[2][0] = 1.0; o[0] = w[1];", "wgsl")).toMatch(/w\[1i\] = u\.u_v;\s+w\[2i\]\[0i\] = 1\.0f;/);
  });

  it("… and in GLSL, whose matrices are WGSL's", () => {
    const glsl = (code: string): string => {
      const src = `
        struct U { m: mat4x4<f32>, n: mat3x2<f32>, v: vec4<f32> }
        @group(0) @binding(0) var<uniform> u: U;
        @fragment fn fs() -> @location(0) vec4<f32> { ${code} }`;
      return compileModule(parseWgsl(src), { target: "glsl", skipOptimisations: true }).stages[0]!.source;
    };
    expect(glsl("return u.m * u.v;")).toContain("fragColor0 = (u_m * u_v);");
    expect(glsl("return u.v * u.m;")).toContain("fragColor0 = (u_v * u_m);");
    expect(glsl("return (u.m * u.m)[1];")).toContain("fragColor0 = (u_m * u_m)[1];");
    expect(glsl("return u.m[2];")).toContain("fragColor0 = u_m[2];");
    expect(glsl("return vec4<f32>(u.m[2][3], u.n[2][1], 0.0, 0.0);")).toContain("vec4(u_m[2][3], u_n[2][1], 0.0, 0.0)");
    expect(glsl("let a = mat2x2<f32>(u.v.xy, u.v.zw); return vec4<f32>(a[1], 0.0, 0.0);")).toContain("mat2 a = mat2(u_v.xy, u_v.zw);");
    expect(glsl("let a = mat3x2<f32>(1.0, 2.0, 3.0, 4.0, 5.0, 6.0); return vec4<f32>(a[2], 0.0, 0.0);")).toContain("mat3x2 a = mat3x2(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);");
    expect(glsl("let t = transpose(u.n); return vec4<f32>(t[1], 0.0);")).toContain("mat2x3 t = transpose(u_n);");
    expect(glsl("return vec4<f32>(u.n * u.v.xyz, (u.v.xy * u.n).xy);")).toContain("vec4((u_n * u_v.xyz), (u_v.xy * u_n).xy)");
    expect(glsl("return u.m * u.v;")).toMatch(/uniform u \{\s+mat4 u_m;\s+mat3x2 u_n;\s+vec4 u_v;/);
  });
});
