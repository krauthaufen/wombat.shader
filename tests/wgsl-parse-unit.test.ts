// parseWgsl: declarations, resources, entry points, textures, errors.
import { describe, expect, it } from "vitest";
import { parseWgsl, textureSamplerPairs, WgslSyntaxError } from "@aardworx/wombat.shader/wgsl";
import { compileModule } from "@aardworx/wombat.shader";
import { computeAsPoints } from "@aardworx/wombat.shader/passes";
import type { EntryDef, Module, ValueDef } from "@aardworx/wombat.shader/ir";
import { validateWgsl, formatFailure } from "./_wgsl-validator.js";

const entry = (m: Module, name: string): EntryDef => {
  const v = m.values.find((x) => x.kind === "Entry" && x.entry.name === name);
  if (v?.kind !== "Entry") throw new Error(`no entry ${name}`);
  return v.entry;
};
const kinds = (m: Module): string[] => m.values.map((v) => v.kind);
const wgsl = (src: string, o: Parameters<typeof parseWgsl>[1] = {}, skipOptimisations = false): string =>
  compileModule(parseWgsl(src, o), { target: "wgsl", skipOptimisations }).stages.map((s) => s.source).join("\n// ----\n");
const glsl = (src: string, o: Parameters<typeof parseWgsl>[1] = {}): string[] =>
  compileModule(parseWgsl(src, o), { target: "glsl" }).stages.map((s) => s.source);
const valid = async (source: string): Promise<void> => {
  for (const part of source.split("\n// ----\n")) { const v = await validateWgsl(part); expect(v.ok, formatFailure(v)).toBe(true); }
};
const dec = (p: { decorations: readonly { kind: string; value?: unknown; mode?: unknown }[] }): unknown[] =>
  p.decorations.map((d) => d.kind === "Interpolation" ? d.mode : d.value);

describe("parseWgsl: lexing and parsing", () => {
  it("comments, template lists, operators next to them", async () => {
    const src = `
      /* a /* nested */ comment */
      struct S { a: array<vec2<f32>, 2>, b: vec2<u32>, }   // trailing comma, no semicolon
      @group(0) @binding(0) var<storage, read_write> o: array<array<vec2<f32>,2>>;
      const N: u32 = 3u;;
      enable f16_would_be_skipped;
      diagnostic(off, derivative_uniformity);
      @compute @workgroup_size(1)
      fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let a = gid.x < N; let b = gid.x > 1u; let c = (gid.x >> 1u) >= N; var d = gid.y; d >>= 1u;
        let e = array<vec2<f32>, 2>(vec2<f32>(f32(d)), vec2<f32>(1.0));
        if (a && b || c) { o[gid.x] = e; }
        let s = S(e, vec2<u32>(d)); o[N] = s.a;
      }`;
    const out = wgsl(src);
    await valid(out);
    expect(out).toContain("var<storage, read_write> o: array<array<vec2<f32>, 2>>;");
  });

  it("reports where a syntax error is", () => {
    const bad = (src: string, re: RegExp): void => {
      let err: unknown;
      try { parseWgsl(src, { label: "x.wgsl" }); } catch (e) { err = e; }
      expect(err).toBeInstanceOf(WgslSyntaxError);
      expect((err as Error).message).toMatch(re);
    };
    bad("fn f() {\n  let x = ;\n}", /^x\.wgsl:2:11: /);
    bad("fn f() { return 1 }", /x\.wgsl:1:19: /);
    bad("fn f() { let x = y; }", /unknown name 'y'/);
    bad("fn f() { let x = g(1); }", /unknown function 'g'/);
    bad("fn f() -> f32 { return 1u; }", /expected a value of type f32, found u32/);
    bad("fn f() { var x: i32 = 1.5; }", /expected a value of type i32, found f32/);
    bad("fn f(a: f32) -> f32 { return f(a); }", /calls itself/);
    bad("struct S { a: T }", /unknown type 'T'/);
  });
});

describe("parseWgsl: module-scope declarations", () => {
  it("const: scalars are written where used, anything else is a Constant", () => {
    const m = parseWgsl(`
      const N = 4; const K: u32 = 2u * 3u + 1u; const H = 0.5;
      const V = vec3<f32>(1.0, H, 2.0);
      const A = array<u32, N>(1u, 2u, 3u, K);
      var<private> counter: i32 = N * 2;
      var<private> seed: vec2<f32>;
      fn f(i: i32) -> f32 { counter += i; return V[i] * f32(A[i]) * H + seed.x; }`);
    expect(kinds(m)).toEqual(["Constant", "Constant", "Variable", "Variable", "Function"]);
    const [v, a, counter] = m.values as [ValueDef & { kind: "Constant" }, ValueDef & { kind: "Constant" }, ValueDef & { kind: "Variable" }];
    expect(v.name).toBe("V");
    expect(a.varType).toMatchObject({ kind: "Array", length: 4, element: { kind: "Int", signed: false } });
    expect(counter.init).toMatchObject({ kind: "Const", value: { kind: "Int", signed: true, value: 8 } });
    const f = m.values[4] as ValueDef & { kind: "Function" };
    // a function that writes a module variable is not pure
    expect(JSON.stringify(f.body)).toContain('"value":0.5');
  });

  it("override: from options, else the default, else an error", async () => {
    const src = `
      override WIDTH: u32 = 8u;
      override GAIN = 1.5;
      override ON: bool = false;
      @id(7) override NEEDED: i32;
      @group(0) @binding(0) var<storage, read_write> o: array<f32, WIDTH>;
      @compute @workgroup_size(WIDTH, 2) fn main() { if ON { o[0] = GAIN * f32(NEEDED); } }`;
    expect(() => parseWgsl(src)).toThrow(/override 'NEEDED' has no default: give it a value in options\.overrides/);
    const a = wgsl(src, { overrides: { NEEDED: 3 } }, true);
    expect(a).toContain("@compute @workgroup_size(8, 2, 1)");
    expect(a).toContain("o: array<f32, 8>;");
    expect(a).toContain("if (false)");
    const b = wgsl(src, { overrides: { NEEDED: 3, WIDTH: 16, GAIN: 2, ON: true } }, true);
    expect(b).toContain("@compute @workgroup_size(16, 2, 1)");
    expect(b).toContain("o[0i] = (2.0f * 3.0f);");
    await valid(b);
  });

  it("alias and the predeclared ones", async () => {
    const out = wgsl(`
      alias Color = vec4<f32>; alias Row = array<Color, 2>; alias M = mat3x3f;
      @fragment fn fs() -> @location(0) Color {
        let r: Row = Row(Color(1.0), vec4f(0.5)); let m = M(1, 0, 0, 0, 1, 0, 0, 0, 1);
        let i = vec2i(1, 2); let u = vec3u(1u); let h = mat2x2f(1, 2, 3, 4);
        return r[1] * (m * vec3f(1.0)).x * f32(i.y) * f32(u.z) * h[1].y;
      }`, {}, true);
    await valid(out);
    expect(out).toContain("let r: array<vec4<f32>, 2> = array<vec4<f32>, 2>(vec4<f32>(1.0f), vec4<f32>(0.5f));");
  });

  it("what the IR cannot say is refused by name", () => {
    expect(() => parseWgsl("var<workgroup> shared: array<u32, 64>;")).toThrow(/var<workgroup> \('shared'\) is not supported/);
    expect(() => parseWgsl("fn f(p: ptr<function, f32>) { *p = 1.0; }")).toThrow(/pointer types \(ptr<…>\) are not supported/);
    expect(() => parseWgsl("fn f() { var x = 1.0; let p = &x; }")).toThrow(/pointers \(let p = &x\) are not supported/);
    expect(() => parseWgsl("struct S { @align(16) a: f32 } fn f(s: S) {}")).toThrow(/@align on a struct member is not supported/);
    expect(() => parseWgsl("struct S { @size(32) a: f32 } fn f(s: S) {}")).toThrow(/@size on a struct member is not supported/);
    expect(() => parseWgsl("fn f() -> f16 { return 1.0; }")).toThrow(/f16 is not supported/);
    expect(() => parseWgsl("fn f() { var v = vec3<f32>(1.0); v.xy = vec2<f32>(0.0); }")).toThrow(/cannot be assigned to/);
    expect(() => parseWgsl(`
      fn f() { var i = 0; loop { if i > 3 { continue; } i++; continuing { i += 2; i *= 2; } } }`)).toThrow(/`continuing` block .* cannot be said in the IR/);
  });
});

describe("parseWgsl: resources and their bindings", () => {
  const src = `
    struct Globals { viewProj: mat4x4<f32>, tint: vec4<f32>, globals_time: f32, _pad: f32 }
    @group(2) @binding(7) var<uniform> globals: Globals;
    @group(1) @binding(3) var<uniform> step: vec4<f32>;
    @group(0) @binding(5) var<storage, read> cells: array<vec4<u32>>;
    @group(0) @binding(9) var<storage, read_write> counts: array<atomic<u32>>;
    @group(3) @binding(1) var<storage, read> never: array<f32>;
    @group(1) @binding(0) var tex: texture_2d<f32>;
    @group(1) @binding(1) var smp: sampler;
    @group(1) @binding(2) var img: texture_storage_2d<rgba16float, write>;
    @group(1) @binding(4) var ms: texture_multisampled_2d<f32>;
    @group(1) @binding(5) var itex: texture_2d<u32>;
    @group(1) @binding(6) var unusedTex: texture_cube<f32>;
    @compute @workgroup_size(4, 4)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
      let n = arrayLength(&cells);
      let c = cells[gid.x % n];
      let old = atomicAdd(&counts[c.x], 1u);
      atomicStore(&counts[c.y], atomicLoad(&counts[c.z]) + old);
      let uv = vec2<f32>(gid.xy) / vec2<f32>(textureDimensions(tex)) + step.xy * globals.globals_time;
      let v = textureSampleLevel(tex, smp, uv, 0.0) * globals.tint + textureLoad(ms, vec2<i32>(gid.xy), 2)
        + vec4<f32>(textureLoad(itex, gid.xy, 0)) + globals.viewProj[3] * f32(lid);
      textureStore(img, gid.xy, v);
      workgroupBarrier(); storageBarrier();
    }`;

  it("uniform structs flatten to members of a buffer; everything keeps its group and binding", () => {
    const m = parseWgsl(src);
    const u = m.values.filter((v): v is ValueDef & { kind: "Uniform" } => v.kind === "Uniform");
    expect(u.map((x) => x.uniforms.map((d) => [d.name, d.buffer, d.group, d.slot, d.keep]))).toEqual([
      [["globals_viewProj", "globals", 2, 7, true], ["globals_tint", "globals", 2, 7, true], ["globals_time", "globals", 2, 7, true], ["globals_pad", "globals", 2, 7, true]],
      [["step_value", "step_", 1, 3, true]],
    ]);
    const sb = m.values.filter((v): v is ValueDef & { kind: "StorageBuffer" } => v.kind === "StorageBuffer");
    expect(sb.map((b) => [b.name, b.binding, b.access, b.keep, b.fixedAccess])).toEqual([
      ["cells", { group: 0, slot: 5 }, "read", true, true],
      ["counts", { group: 0, slot: 9 }, "read_write", true, true],
      ["never", { group: 3, slot: 1 }, "read", true, true],
    ]);
    expect(sb[1]!.layout).toEqual({ kind: "Array", element: { kind: "AtomicU32" }, length: "runtime" });
    const res = m.values.filter((v): v is ValueDef & { kind: "Sampler" } => v.kind === "Sampler");
    expect(res.map((r) => [r.name, r.binding.group, r.binding.slot, r.type.kind, r.keep])).toEqual([
      ["tex", 1, 0, "Texture", true], ["smp", 1, 1, "Sampler", true], ["img", 1, 2, "StorageTexture", true],
      ["ms", 1, 4, "Texture", true], ["itex", 1, 5, "Texture", true], ["unusedTex", 1, 6, "Texture", true],
    ]);
    expect(res[3]!.type).toMatchObject({ multisampled: true });
    expect(res[2]!.type).toMatchObject({ format: "rgba16float", access: "write", target: "2D" });
  });

  it("they survive the optimiser and come out where they were, used or not", async () => {
    for (const skip of [true, false]) {
      const out = wgsl(src, {}, skip);
      await valid(out);
      for (const line of [
        "@group(2) @binding(7) var<uniform> globals: _UB_globals;",
        "@group(1) @binding(3) var<uniform> step_: _UB_step_;",
        "@group(0) @binding(5) var<storage, read> cells: array<vec4<u32>>;",
        "@group(0) @binding(9) var<storage, read_write> counts: array<atomic<u32>>;",
        "@group(3) @binding(1) var<storage, read> never: array<f32>;",
        "@group(1) @binding(0) var tex: texture_2d<f32>;",
        "@group(1) @binding(1) var smp: sampler;",
        "@group(1) @binding(2) var img: texture_storage_2d<rgba16float, write>;",
        "@group(1) @binding(4) var ms: texture_multisampled_2d<f32>;",
        "@group(1) @binding(5) var itex: texture_2d<u32>;",
        "@group(1) @binding(6) var unusedTex: texture_cube<f32>;",
      ]) expect(out).toContain(line);
      expect(out).not.toMatch(/\w_view\b/);
      expect(out).toMatch(/globals_viewProj: mat4x4<f32>,\s+globals_tint: vec4<f32>,\s+globals_time: f32,\s+globals_pad: f32,/);
      expect(out).toContain("arrayLength(&cells)");
      expect(out).toContain("atomicAdd(&counts[");
      expect(out).toContain("workgroupBarrier();");
      expect(out).toContain("storageBarrier();");
      expect(out).toContain("fn main(@builtin(global_invocation_id) global_invocation_id: vec3<u32>, @builtin(local_invocation_index) local_invocation_index: u32)");
    }
  });

  it("the interface the runtime reports has the same numbers", () => {
    const c = compileModule(parseWgsl(src), { target: "wgsl" });
    expect(c.interface.uniformBlocks.map((b) => [b.name, b.group, b.slot])).toEqual([["globals", 2, 7], ["step_", 1, 3]]);
    expect(c.interface.textures.map((t) => [t.name, t.group, t.slot])).toContainEqual(["itex", 1, 5]);
    expect(c.interface.samplers.map((t) => [t.name, t.group, t.slot])).toContainEqual(["smp", 1, 1]);
    expect(c.interface.storageBuffers.map((t) => [t.name, t.group, t.slot, t.access])).toEqual([
      ["cells", 0, 5, "read"], ["counts", 0, 9, "read_write"], ["never", 3, 1, "read"],
    ]);
  });

  it("a declared access mode stays, whatever the body does", () => {
    const out = wgsl(`
      @group(0) @binding(0) var<storage, read_write> a: array<u32>;
      @group(0) @binding(1) var<storage, read> b: array<u32>;
      @compute @workgroup_size(1) fn main() { let x = a[0] + b[0]; _ = x; }`);
    expect(out).toContain("var<storage, read_write> a: array<u32>;");
    expect(out).toContain("var<storage, read> b: array<u32>;");
  });
});

describe("parseWgsl: entry points", () => {
  const pair = `
    struct Camera { viewProj: mat4x4<f32> }
    @group(0) @binding(0) var<uniform> camera: Camera;
    @group(0) @binding(1) var tex: texture_2d<f32>;
    @group(0) @binding(2) var smp: sampler;
    struct VsIn { @location(0) position: vec3<f32>, @location(2) uv: vec2<f32>, @builtin(instance_index) inst: u32 }
    struct VsOut {
      @builtin(position) clip: vec4<f32>,
      @location(0) uv: vec2<f32>,
      @location(1) @interpolate(flat) id: u32,
      @location(2) @interpolate(linear, centroid) w: f32,
    }
    @vertex fn vs(in: VsIn, @builtin(vertex_index) vi: u32, @location(1) normal: vec3<f32>) -> VsOut {
      var out: VsOut;
      out.clip = camera.viewProj * vec4<f32>(in.position + normal * 0.0, 1.0);
      out.uv = in.uv;
      out.id = in.inst + vi;
      out.w = normal.z;
      return out;
    }
    struct FsOut { @location(0) color: vec4<f32>, @location(1) pick: vec4<u32>, @builtin(frag_depth) depth: f32 }
    @fragment fn fs(@location(0) tc: vec2<f32>, @location(1) @interpolate(flat) id: u32, @builtin(position) frag: vec4<f32>,
                    @builtin(front_facing) ff: bool, @location(2) @interpolate(linear, centroid) w: f32) -> FsOut {
      if (!ff) { discard; }
      return FsOut(textureSample(tex, smp, tc) * w, vec4<u32>(id), frag.z * 0.5);
    }`;

  it("vertex: struct and plain parameters, a struct of outputs", () => {
    const e = entry(parseWgsl(pair), "vs");
    expect(e.stage).toBe("vertex");
    expect(e.returnType).toEqual({ kind: "Void" });
    expect(e.inputs.map((p) => [p.name, p.semantic, dec(p)])).toEqual([
      ["position", "position", [0]], ["uv", "uv", [2]], ["instance_index", "instance_index", ["instance_index"]],
      ["vertex_index", "vertex_index", ["vertex_index"]], ["normal", "normal", [1]],
    ]);
    expect(e.arguments).toEqual([]);
    // (an output named like an input gets a prefix: they are globals in GLSL)
    expect(e.outputs.map((p) => [p.name, p.semantic, dec(p)])).toEqual([
      ["clip", "clip", ["position"]], ["v_uv", "Location0", [0]], ["id", "Location1", [1, "flat"]], ["w", "Location2", [2, "no-perspective"]],
    ]);
    expect(JSON.stringify(e.body)).toContain('"kind":"WriteOutput","name":"clip"');
    expect(JSON.stringify(e.body)).not.toContain('"kind":"Declare"');
  });

  it("fragment: decorated parameters, a returned struct constructor", () => {
    const e = entry(parseWgsl(pair), "fs");
    expect(e.inputs.map((p) => [p.name, p.semantic, dec(p)])).toEqual([
      ["tc", "Location0", [0]], ["id", "Location1", [1, "flat"]], ["position", "position", ["position"]],
      ["front_facing", "front_facing", ["front_facing"]], ["w", "Location2", [2, "no-perspective"]],
    ]);
    expect(e.outputs.map((p) => [p.name, dec(p)])).toEqual([["color", [0]], ["pick", [1]], ["depth", ["frag_depth"]]]);
  });

  it("the pair compiles to both targets; the stages are linked by location", async () => {
    const out = wgsl(pair);
    await valid(out);
    expect(out).toContain("@group(0) @binding(0) var<uniform> camera: _UB_camera;");
    expect(out).toContain("(camera.camera_viewProj * vec4<f32>(");
    const [vs, fs] = glsl(pair) as [string, string];
    expect(vs).toContain("gl_Position = (camera_viewProj * vec4(");
    expect(vs).toMatch(/layout\(location = \d\) in vec3 position;/);
    expect(vs).toContain("out vec2 v_uv;");
    expect(fs).toContain("in vec2 v_uv;");                       // `tc` in the source: same location
    expect(fs).toContain("texture(tex, v_uv)");
    expect(fs).toMatch(/flat in uint id;/);
    expect(fs).toContain("uniform sampler2D tex;");
    expect(fs).not.toContain("smp");
    expect(fs).toContain("gl_FragDepth = (gl_FragCoord.z * 0.5);");
    expect(fs).toContain("gl_FrontFacing");
  });

  it("single return values: position, a colour, a depth", () => {
    const m = parseWgsl(`
      @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(i), 0.0, 0.0, 1.0); }
      @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`);
    expect(entry(m, "vs").outputs.map((o) => [o.name, dec(o)])).toEqual([["gl_Position", ["position"]]]);
    expect(entry(m, "fs").outputs.map((o) => [o.name, dec(o)])).toEqual([["fragColor0", [0]]]);
    const d = parseWgsl("@fragment fn fs() -> @builtin(frag_depth) f32 { return 0.5; }");
    expect(entry(d, "fs").outputs.map((o) => o.name)).toEqual(["gl_FragDepth"]);
  });

  it("a returned struct that is not built member by member", async () => {
    const src = `
      struct Out { @builtin(position) p: vec4<f32>, @location(0) c: vec3<f32> }
      fn make(x: f32) -> Out { var o: Out; o.p = vec4<f32>(x); o.c = vec3<f32>(x); return o; }
      @vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
        var o = make(f32(i));
        if i > 2u { o.c.x = 1.0; return o; }
        return make(2.0);
      }
      @fragment fn fs(@location(0) c: vec3<f32>) -> @location(0) vec4<f32> { return vec4<f32>(c, 1.0); }`;
    const out = wgsl(src);
    await valid(out);
    expect(glsl(src)[0]).toContain("gl_Position = ");
  });

  it("compute: builtins are arguments named by their semantic", () => {
    const e = entry(parseWgsl(`
      const WG = 8;
      @group(0) @binding(0) var<storage, read_write> o: array<u32>;
      struct In { @builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32> }
      @compute @workgroup_size(WG, WG / 2)
      fn work(i: In, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
        o[i.gid.x] = lid.y + wid.z + i.nw.x;
      }`), "work");
    expect(e.stage).toBe("compute");
    expect(e.inputs).toEqual([]);
    expect(e.arguments.map((a) => [a.name, a.semantic, dec(a)])).toEqual([
      ["global_invocation_id", "global_invocation_id", ["global_invocation_id"]], ["num_workgroups", "num_workgroups", ["num_workgroups"]],
      ["local_invocation_id", "local_invocation_id", ["local_invocation_id"]], ["workgroup_id", "workgroup_id", ["workgroup_id"]],
    ]);
    expect(e.decorations).toEqual([{ kind: "WorkgroupSize", x: 8, y: 4 }]);
    expect(JSON.stringify(e.body)).toContain('"kind":"ReadInput","scope":"Builtin","name":"global_invocation_id"');
  });

  it("entryPoints keeps the chosen entries of a module with several", async () => {
    const src = `
      @group(0) @binding(0) var<storage, read_write> o: array<u32>;
      fn twice(x: u32) -> u32 { return x * 2u; }
      fn onlyB(x: u32) -> u32 { return x + 1u; }
      @compute @workgroup_size(1) fn a() { o[0] = twice(1u); }
      @compute @workgroup_size(2) fn b() { o[1] = onlyB(twice(2u)); }
      @fragment fn fa() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }
      @fragment fn fb() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }`;
    const all = parseWgsl(src);
    expect(all.values.filter((v) => v.kind === "Entry")).toHaveLength(4);
    const b = parseWgsl(src, { entryPoints: ["b"] });
    expect(b.values.flatMap((v) => v.kind === "Entry" ? [v.entry.name] : v.kind === "Function" ? [v.signature.name] : [])).toEqual(["onlyB", "twice", "b"]);
    const out = compileModule(b, { target: "wgsl", skipOptimisations: true }).stages;
    expect(out.map((s) => s.entryName)).toEqual(["b"]);
    await valid(out[0]!.source);
    expect(() => parseWgsl(src, { entryPoints: ["twice"] })).toThrow(/no entry point 'twice'/);
  });
});

describe("parseWgsl: textures and samplers", () => {
  const fs = (body: string, decls = ""): string => `
    @group(0) @binding(0) var t: texture_2d<f32>;
    @group(0) @binding(1) var s: sampler;
    @group(0) @binding(2) var s2: sampler;
    @group(0) @binding(3) var d: texture_depth_2d;
    @group(0) @binding(4) var sc: sampler_comparison;
    @group(0) @binding(5) var u: texture_2d<u32>;
    @group(0) @binding(6) var c: texture_cube<f32>;
    @group(0) @binding(7) var v3: texture_3d<f32>;
    ${decls}
    @fragment fn fs(@location(0) uv: vec2<f32>, @builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> { ${body} }`;

  it("WGSL: the calls come out as they went in", async () => {
    const out = wgsl(fs(`
      let a = textureSample(t, s, uv) + textureSampleLevel(t, s, uv, 2.0) + textureSampleBias(t, s, uv, 0.5)
        + textureSampleGrad(t, s, uv, dpdx(uv), dpdy(uv)) + textureSample(c, s, vec3<f32>(uv, 1.0)) + textureSampleLevel(v3, s, vec3<f32>(uv, 0.5), 0.0);
      let b = textureLoad(t, vec2<i32>(p.xy), 0) + vec4<f32>(textureLoad(u, vec2<u32>(p.xy), 1u));
      let n = textureDimensions(t) + textureDimensions(u, 1) + vec2<u32>(textureNumLevels(t));
      let sh = textureSampleCompare(d, sc, uv, 0.5) + textureSampleCompareLevel(d, sc, uv, 0.5) + textureGather(1, t, s, uv).x;
      return a + b + vec4<f32>(vec2<f32>(n), sh, f32(textureDimensions(v3).z));`), {}, true);
    await valid(out);
    for (const call of [
      "textureSample(t, s, in.uv)", "textureSampleLevel(t, s, in.uv, 2.0f)", "textureSampleBias(t, s, in.uv, 0.5f)",
      "textureSampleGrad(t, s, in.uv, dpdx(in.uv), dpdy(in.uv))", "textureLoad(t, vec2<i32>(position.xy), 0i)",
      "textureLoad(u, vec2<u32>(position.xy), 1u)", "textureDimensions(u, 1i)", "textureNumLevels(t)",
      "textureSampleCompare(d, sc, in.uv, 0.5f)", "textureSampleCompareLevel(d, sc, in.uv, 0.5f)",
    ]) expect(out).toContain(call);
  });

  it("GLSL: a texture is the sampler; the WGSL sampler goes", () => {
    const src = fs(`
      let a = textureSample(t, s, uv) + textureSampleLevel(t, s, uv, 2.0) + textureSampleBias(t, s, uv, 0.5)
        + textureSampleGrad(t, s, uv, dpdx(uv), dpdy(uv)) + textureSample(c, s2, vec3<f32>(uv, 1.0));
      let b = textureLoad(t, vec2<i32>(p.xy), 0) + vec4<f32>(textureLoad(u, vec2<u32>(p.xy), 1u));
      let n = textureDimensions(t) + textureDimensions(u, 1u);
      let sh = textureSampleCompare(d, sc, uv, 0.5) + textureSampleCompareLevel(d, sc, uv, 0.25);
      return a + b + vec4<f32>(vec2<f32>(n), sh, f32(textureDimensions(v3).z));`);
    const out = glsl(src)[0]!;
    for (const line of [
      "uniform sampler2D t;", "uniform sampler2DShadow d;", "uniform usampler2D u;", "uniform samplerCube c;", "uniform sampler3D v3;",
      "texture(t, uv)", "textureLod(t, uv, 2.0)", "texture(t, uv, 0.5)", "textureGrad(t, uv, dFdx(uv), dFdy(uv))", "texture(c, vec3(uv, 1.0))",
      "texelFetch(t, ivec2(gl_FragCoord.xy), 0)", "texelFetch(u, ivec2(uvec2(gl_FragCoord.xy)), int(1u))",
      "uvec2(textureSize(t, 0))", "uvec2(textureSize(u, int(1u)))", "uvec3(textureSize(v3, 0))",
      "texture(d, vec3(uv, 0.5))", "textureLod(d, vec3(uv, 0.25), 0.0)",
    ]) expect(out).toContain(line);
    expect(out).not.toMatch(/uniform sampler \w+;|\bs2?\b[,)]|\bsc\b/);
    expect(textureSamplerPairs(parseWgsl(src))).toEqual({ t: "s", c: "s2", d: "sc" });
  });

  it("GLSL: a depth texture that is read, not compared, is an ordinary one", () => {
    const out = glsl(fs("return vec4<f32>(textureLoad(d, vec2<i32>(p.xy), 0) + textureSample(d, s, uv));"))[0]!;
    expect(out).toContain("uniform sampler2D d;");
    expect(out).toContain("texelFetch(d, ivec2(gl_FragCoord.xy), 0).x");
    expect(out).toContain("texture(d, uv).x");
  });

  it("GLSL: what ES 3.00 has no form for is refused by name", () => {
    expect(() => glsl(fs("return textureSample(t, s, uv) + textureSample(t, s2, uv);"))).toThrow(/texture "t" is used with two samplers \("s", "s2"\)/);
    expect(() => glsl(fs("return vec4<f32>(textureLoad(d, vec2<i32>(p.xy), 0) + textureSampleCompare(d, sc, uv, 0.5));"))).toThrow(/depth texture "d" is both compared and read/);
    expect(() => glsl(fs("return textureLoad(m, vec2<i32>(p.xy), 1);", "@group(1) @binding(0) var m: texture_multisampled_2d<f32>;"))).toThrow(/multisampled texture "m"/);
    expect(() => glsl(fs("return textureSample(a, s, uv, 1);", "@group(1) @binding(0) var a: texture_2d_array<f32>;"))).toThrow(/array texture "a"/);
    expect(() => glsl(fs("return vec4<f32>(f32(textureNumLevels(t)));"))).toThrow(/"textureNumLevels" has no GLSL ES 3\.00 form/);
    expect(() => glsl(fs("return textureGather(0, t, s, uv);"))).toThrow(/textureGather/);
    expect(() => glsl(fs("return vec4<f32>(fma(uv.x, uv.y, 1.0));"))).toThrow(/"fma" has no GLSL ES 3\.00 form/);
    expect(() => glsl(`
      @group(0) @binding(0) var<storage, read_write> a: array<atomic<u32>>;
      @compute @workgroup_size(1) fn main() { atomicStore(&a[0], 1u); }`)).toThrow(/atomic/);
  });
});

describe("parseWgsl: compute shaders as points", () => {
  it("a parsed compute module is one computeAsPoints takes; the size of a storage texture is the host's", () => {
    const m = parseWgsl(`
      struct P { gain: f32 }
      @group(0) @binding(0) var src: texture_2d<f32>;
      @group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
      @group(0) @binding(2) var ids: texture_storage_2d<r32uint, write>;
      @group(0) @binding(3) var<uniform> p: P;
      @group(0) @binding(4) var<storage, read> weights: array<f32>;
      @group(0) @binding(5) var<storage, read_write> sums: array<f32>;
      const TAPS = 3u;
      @compute @workgroup_size(8, 8)
      fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let size = textureDimensions(dst);
        if (gid.x >= size.x || gid.y >= size.y) { return; }
        var acc = vec4<f32>(0.0);
        for (var i = 0u; i < TAPS; i++) { acc += textureLoad(src, vec2<i32>(gid.xy) + vec2<i32>(i32(i), 0), 0) * weights[i]; }
        textureStore(dst, vec2<i32>(gid.xy), acc * p.gain);
        textureStore(ids, gid.xy, vec4<u32>(textureDimensions(ids).x + textureDimensions(src).y, 0u, 0u, 0u));
        for (var i = 0u; i < TAPS; i++) { sums[gid.x * TAPS + i] = acc.x * weights[i]; }
      }`);
    const p = computeAsPoints(m, { widthLog2: 12 });
    expect(p.workgroupSize).toEqual([8, 8, 1]);
    expect(p.sites.map((s) => [s.target, s.kind, s.format, s.runs(() => undefined)])).toEqual([
      ["dst", "texture", "rgba8unorm", 1], ["ids", "texture", "r32uint", 1], ["sums", "buffer", undefined, 3],
    ]);
    const site = (k: number): string => compileModule(p.module(k, 16), { target: "glsl" }).stages[0]!.source;
    // the texture drawn into: the size the host passes; another: the texture it is read as
    expect(site(0)).toContain("_cs_tgt.xy");
    expect(site(0)).not.toContain("textureSize(dst");
    expect(site(1)).toContain("uvec2(textureSize(dst, 0))");
    expect(site(1)).toMatch(/_cs_tgt\.xy\.x \+ uvec2\(textureSize\(src, 0\)\)\.y/);
    expect(site(2)).toContain("p_gain");
    for (let k = 0; k < 3; k++) expect(site(k)).toContain("texelFetch(src, ");
  });
});
