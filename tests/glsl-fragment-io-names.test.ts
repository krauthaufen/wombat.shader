// A fragment output named like an input (`Colors` in, `Colors` out) is two
// declarations of one name in GLSL: the output gets its own name there.

import { describe, expect, it } from "vitest";
import type { EntryDef, Module, Type } from "@aardworx/wombat.shader/ir";
import { compileModule } from "@aardworx/wombat.shader";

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
