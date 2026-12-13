// parseWgsl over the hand-written WGSL of wombat.dom and wombat.rendering
// (tests/fixtures/wgsl-corpus: their template strings, interpolations
// filled in). For every shader:
//
//   - it parses, and compiles back to WGSL that Dawn accepts;
//   - that WGSL parses again to the same text (optimiser off: the front
//     end and the emitter alone), and with the optimiser on reaches a text
//     that no longer changes within a few rounds;
//   - render shaders compile to GLSL ES 3.00;
//   - compute shaders are accepted by computeAsPoints, and every write
//     site compiles to GLSL.
//
// What does not hold is listed in UNSUPPORTED with the reason; the test
// fails when a listed shader starts to work as much as when another stops.
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { parseWgsl } from "@aardworx/wombat.shader/wgsl";
import { compileModule } from "@aardworx/wombat.shader";
import { computeAsPoints } from "@aardworx/wombat.shader/passes";
import type { Module, ValueDef } from "@aardworx/wombat.shader/ir";
import { validateWgsl, formatFailure } from "./_wgsl-validator.js";

const dir = path.join(__dirname, "fixtures/wgsl-corpus");
const fixtures = fs.readdirSync(dir).filter((f) => f.endsWith(".wgsl")).sort();

/** Shader → why it does not parse. */
const NO_PARSE: Record<string, RegExp> = {
  "gridFill.QUERYCS_WGSL": /var<workgroup> \('shN'\) is not supported/,
  "scanKernel.HEAP_SCAN_WGSL": /var<workgroup> \('sdata'\) is not supported/,
};
/** "shader" or "shader:entry" → why computeAsPoints (or the GLSL of its sites) refuses it. */
const NO_POINTS: Record<string, RegExp> = {
  // atomics
  "gridFill.APPEND_WGSL": /AtomicU32/,
  "gridFill.CLEAR_WGSL": /AtomicU32/,
  "partition.PARTITION_HISTOGRAM_WGSL": /AtomicU32/,
  "partition.PARTITION_SCATTER_WGSL": /AtomicU32/,
  // writes in helper functions
  "atlasMipGutterKernel.WGSL": /writes inside functions other than the entry/,
  "derivedUniforms.uberKernel": /writes inside functions other than the entry/,
  // a struct buffer assigned as a whole (`result = res;`)
  "pickArgminCompute.argmin:decode": /this use of storage buffer "result" cannot be drawn/,
  // texture_multisampled_2d has no form in GLSL ES 3.00
  "pickResolveCompute.ms4": /multisampled texture "srcMS"/,
};
/** Render shaders GLSL ES 3.00 cannot say: their fragment stage writes a storage texture (textureStore). */
const NO_GLSL: Record<string, RegExp> = {
  "gridFill.QUERY_WGSL": /storage textures \(texture_storage_\*\) are not supported on WebGL2/,
  "surfelFill.WGSL": /storage textures \(texture_storage_\*\) are not supported on WebGL2/,
  "voronoiFill.RESOLVE_WGSL": /storage textures \(texture_storage_\*\) are not supported on WebGL2/,
  "voronoiFill.SPHERE_Y_WGSL": /storage textures \(texture_storage_\*\) are not supported on WebGL2/,
};
/** Shaders whose compiled text the optimiser still changes when it is read back (rounds until it is stable). */
const OPTIMISER_ROUNDS: Record<string, number> = {
  "derivedUniforms.uberKernel": 2,   // cse finds the shared zero initialisers only in the written-out text
  "planeFit.FIT_WGSL": 2,
  "surfelFill.WGSL": 2,
  "voronoiFill.INIT_WGSL": 3,        // the inliner takes one more helper a round
};

interface Group { readonly label: string; readonly module: Module; readonly compute: boolean }

/** What a host compiles: a vertex with one fragment entry, or one compute entry. */
function groups(source: string, label: string): Group[] {
  const all = parseWgsl(source, { label });
  const entries = all.values.flatMap((v) => v.kind === "Entry" ? [v.entry] : []);
  const of = (stage: string): string[] => entries.filter((e) => e.stage === stage).map((e) => e.name);
  const out: Group[] = [];
  for (const c of of("compute")) out.push({ label: c, module: parseWgsl(source, { label, entryPoints: [c] }), compute: true });
  const vs = of("vertex"), fragments = of("fragment");
  for (const f of fragments) out.push({ label: f, module: parseWgsl(source, { label, entryPoints: [...vs.slice(0, 1), f] }), compute: false });
  if (fragments.length === 0 && vs.length > 0) out.push({ label: vs[0]!, module: parseWgsl(source, { label, entryPoints: [vs[0]!] }), compute: false });
  return out;
}

/** The stages of a compiled module read back as one module. */
function readBack(sources: readonly string[], label: string): Module {
  const seen = new Set<string>();
  const values = sources.flatMap((s) => parseWgsl(s, { label }).values).filter((v: ValueDef) => {
    if (v.kind === "Entry") return true;
    const key = `${v.kind}:${v.kind === "Uniform" ? v.uniforms[0]?.buffer : v.kind === "Function" ? v.signature.name : v.name}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  return { types: [], values };
}

const wgsl = (m: Module, skipOptimisations: boolean): string[] => compileModule(m, { target: "wgsl", skipOptimisations }).stages.map((s) => s.source);

describe("parseWgsl: the corpus", () => {
  it("has the shaders", () => { expect(fixtures.length).toBeGreaterThanOrEqual(32); });

  for (const file of fixtures) {
    const name = file.replace(/\.wgsl$/, "");
    const source = fs.readFileSync(path.join(dir, file), "utf8");

    if (NO_PARSE[name] !== undefined) {
      it(`${name}: refused, by name`, () => { expect(() => parseWgsl(source, { label: file })).toThrow(NO_PARSE[name]); });
      continue;
    }

    it(`${name}: WGSL → IR → WGSL`, async () => {
      for (const g of groups(source, file)) {
        for (const skip of [true, false]) {
          const first = wgsl(g.module, skip);
          for (const s of first) { const v = await validateWgsl(s); expect(v.ok, `${g.label}: ${formatFailure(v)}`).toBe(true); }
          let prev = first, rounds = 0;
          for (;;) {
            rounds++;
            const next = wgsl(readBack(prev, `${file}#${rounds}`), skip);
            if (next.join("\n") === prev.join("\n")) break;
            for (const s of next) { const v = await validateWgsl(s); expect(v.ok, `${g.label}, round ${rounds}: ${formatFailure(v)}`).toBe(true); }
            expect(rounds, `${g.label}: the text keeps changing`).toBeLessThan(5);
            prev = next;
          }
          expect(rounds, `${g.label} (skipOptimisations=${skip}): rounds until the text is stable`).toBe(skip ? 1 : OPTIMISER_ROUNDS[name] ?? 1);
        }
      }
    }, 60000);

    it(`${name}: to GLSL`, () => {
      for (const g of groups(source, file)) {
        const key = NO_POINTS[`${name}:${g.label}`] ?? NO_POINTS[name];
        if (!g.compute) {
          if (NO_GLSL[name] !== undefined) { expect(() => compileModule(g.module, { target: "glsl" }), g.label).toThrow(NO_GLSL[name]); continue; }
          const out = compileModule(g.module, { target: "glsl" });
          expect(out.stages.map((s) => s.stage)).toEqual(g.module.values.flatMap((v) => v.kind === "Entry" ? [v.entry.stage] : []));
          for (const s of out.stages) expect(s.source).toContain("#version 300 es");
          continue;
        }
        const points = (): number => {
          const p = computeAsPoints(g.module, { widthLog2: 12, maxLoopWrites: 64 });
          for (let k = 0; k < p.sites.length; k++) {
            const c = compileModule(p.module(k, 16), { target: "glsl" });
            expect(c.stages.map((s) => s.stage)).toEqual(["vertex", "fragment"]);
          }
          return p.sites.length;
        };
        if (key !== undefined) expect(points, g.label).toThrow(key);
        else expect(points(), g.label).toBeGreaterThan(0);
      }
    });
  }
});
