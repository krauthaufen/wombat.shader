// A fragment output named like an input (`Colors` in, `Colors` out) is two
// declarations of one name in GLSL: the output gets its own name there.

import { describe, expect, it } from "vitest";
import type { EntryDef, Module, Type } from "@aardworx/wombat.shader/ir";
import { compileModule } from "@aardworx/wombat.shader";
import { emitGlsl } from "@aardworx/wombat.shader/glsl";

const Tf32: Type = { kind: "Float", width: 32 };
const Tvec4f: Type = { kind: "Vector", element: Tf32, dim: 4 };

describe("GLSL: a fragment output named like an input", () => {
  it("is declared under its own name and written under it", () => {
    const entry: EntryDef = {
      name: "fsMain", stage: "fragment",
      inputs: [{ name: "Colors", type: Tvec4f, semantic: "Colors", decorations: [{ kind: "Location", value: 0 }] }],
      outputs: [{ name: "Colors", type: Tvec4f, semantic: "Colors", decorations: [{ kind: "Location", value: 0 }] }],
      arguments: [], returnType: { kind: "Void" }, decorations: [],
      body: { kind: "WriteOutput", name: "Colors", value: { kind: "Expr", value: { kind: "ReadInput", scope: "Input", name: "Colors", type: Tvec4f } } },
    };
    const module: Module = { types: [], values: [{ kind: "Entry", entry }] };
    const fs = compileModule(module, { target: "glsl" }).stages.find((s) => s.stage === "fragment")!.source;
    expect(fs).toContain("in vec4 Colors;");
    expect(fs).toContain("layout(location = 0) out vec4 _out_Colors;");
    expect(fs).toContain("_out_Colors = Colors;");
  });
});

describe("GLSL: a vertex input named like an output", () => {
  it("is declared under its own name and read under it", () => {
    const Tvec4 = Tvec4f;
    const x: Type = Tf32;
    const atan2 = { name: "atan2", pure: true, emit: { glsl: "atan2", wgsl: "atan2" } };
    const v = { name: "arg0__79", type: x, mutable: false };
    const entry: EntryDef = {
      name: "vsMain", stage: "vertex",
      inputs: [{ name: "Colors", type: Tvec4, semantic: "Colors", decorations: [{ kind: "Location", value: 1 }] }],
      outputs: [{ name: "Colors", type: Tvec4, semantic: "Colors", decorations: [{ kind: "Location", value: 0 }] }],
      arguments: [], returnType: { kind: "Void" }, decorations: [],
      body: { kind: "Sequential", body: [
        { kind: "Declare", var: v, init: { kind: "Expr", value: { kind: "CallIntrinsic", op: atan2, type: x, args: [
          { kind: "Const", value: { kind: "Float", value: 1 }, type: x }, { kind: "Const", value: { kind: "Float", value: 2 }, type: x }] } } },
        { kind: "WriteOutput", name: "Colors", value: { kind: "Expr", value: { kind: "Mul", type: Tvec4,
          lhs: { kind: "ReadInput", scope: "Input", name: "Colors", type: Tvec4 }, rhs: { kind: "Var", var: v, type: x } } } },
      ] },
    };
    const module: Module = { types: [], values: [{ kind: "Entry", entry }] };
    // (emitted as it is: compileModule would drop an output no fragment stage reads)
    const vs = emitGlsl(module).source;
    expect(vs).toContain("layout(location = 1) in vec4 _in_Colors;");
    expect(vs).toContain("out vec4 Colors;");
    expect(vs).toMatch(/Colors = \(_in_Colors \* arg0_0_79\)/);
    expect(vs).toContain("atan(1.0, 2.0)");
  });
});

describe("GLSL: names GLSL keeps for itself", () => {
  it("locals, parameters, functions and members get a _", async () => {
    const { parseWgsl } = await import("@aardworx/wombat.shader/wgsl");
    const { compileModule } = await import("@aardworx/wombat.shader");
    const src = `
struct S { filter: f32, v: f32 }
@group(0) @binding(0) var<uniform> u: S;
fn sample(half: f32) -> f32 { let input = half * 2.0; return input + u.filter; }
@fragment fn fs() -> @location(0) vec4f { let half = sample(u.v); return vec4f(half); }`;
    const glsl = compileModule(parseWgsl(src), { target: "glsl" }).stages[0]!.source;
    expect(glsl).not.toMatch(/\bfloat half\b|\bsample\(|\binput\b\s*=/);
    expect(glsl).toMatch(/half_/);
  });
});
