// A storage buffer whose elements are structs: members have the struct's
// types (not f32).
import { describe, expect, it } from "vitest";
import { parseShader } from "@aardworx/wombat.shader/frontend";
import { computeShader } from "@aardworx/wombat.shader";
import type { Type, ValueDef } from "@aardworx/wombat.shader/ir";

const Tf32: Type = { kind: "Float", width: 32 };
const Tu32: Type = { kind: "Int", signed: false, width: 32 };
const Cell: Type = { kind: "Struct", name: "Cell", fields: [
  { name: "v", type: { kind: "Vector", element: Tf32, dim: 3 } }, { name: "n", type: Tu32 },
] } as Type;
const layout: Type = { kind: "Array", element: Cell, length: "runtime" };

describe("struct elements of a storage buffer", () => {
  it("members are typed by the struct", () => {
    const source = `
      declare const cells: Cell[];
      declare const res: number[];
      /** @workgroupSize 8 1 1 */
      export function csMain(b: ComputeBuiltins): void {
        const i = b.globalInvocationId.x as i32;
        const c = cells[i];
        const k = (c.n + (1 as u32)) as f32;
        cells[i].v = new V3f(c.v.y, c.v.x, k);
        res[i] = c.n;
      }`;
    const out: Type = { kind: "Array", element: Tu32, length: "runtime" };
    const parsed = parseShader({
      source, entries: [{ name: "csMain", stage: "compute" }],
      externalTypes: new Map<string, Type>([["cells", layout], ["Cell", Cell], ["res", out]]),
    });
    const sb = (name: string, slot: number, l: Type): ValueDef => ({ kind: "StorageBuffer", binding: { group: 0, slot }, name, layout: l, access: "read" });
    const wgsl = computeShader({ ...parsed, values: [sb("cells", 0, layout), sb("res", 1, out), ...parsed.values] })
      .compile({ target: "wgsl" }).stages[0]!.source;
    // the u32 member is converted where a float is asked for, and written as it is where a u32 is
    expect(wgsl).toMatch(/f32\(\(\w+\.n \+ /);
    expect(wgsl).toMatch(/res\[i\] = \w+\.n;/);
    expect(wgsl).toMatch(/vec3<f32>\(\w+\.v\.y, \w+\.v\.x, /);
  });

  it("a buffer that is written is loaded again after the write (no common subexpression across it)", () => {
    const source = `
      declare const a: number[];
      /** @workgroupSize 8 1 1 */
      export function csMain(b: ComputeBuiltins): void {
        const i = b.globalInvocationId.x as i32;
        const x = a[i];
        a[i] = x + (1 as u32);
        a[i + 1] = a[i] + x;
      }`;
    const l: Type = { kind: "Array", element: Tu32, length: "runtime" };
    const parsed = parseShader({ source, entries: [{ name: "csMain", stage: "compute" }], externalTypes: new Map<string, Type>([["a", l]]) });
    const sb: ValueDef = { kind: "StorageBuffer", binding: { group: 0, slot: 0 }, name: "a", layout: l, access: "read" };
    const wgsl = computeShader({ ...parsed, values: [sb, ...parsed.values] }).compile({ target: "wgsl" }).stages[0]!.source;
    expect(wgsl).toContain("= (a[i] + x);");
  });
});
