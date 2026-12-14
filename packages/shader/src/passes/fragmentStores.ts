// A fragment stage that stores to storage textures (`textureStore`), split
// for hosts whose fragment stage has no such store (GLSL ES 3.00): a
// module without the stores, and one a storage texture whose fragment
// stage puts out what the original would store there, so that the host
// draws it with that texture as the colour target.
//
// That needs every store to be at the fragment's own pixel
// (`vec2i(position.xy)` or `vec2u(…)`, through `let`s), and in the entry
// itself. A store variant follows WGSL's order of things: the last store
// wins, a `discard` after a store keeps it, and a fragment that stores
// nothing is discarded (its texel is left as it was).

import type { EntryDef, Expr, Module, Stmt, Type, ValueDef, Var } from "../ir/index.js";
import { visitStmt } from "../ir/index.js";
import { mapStmt } from "./transform.js";

export interface FragmentStore {
  /** The storage texture, as the module declares it. */
  readonly name: string;
  readonly group: number;
  readonly binding: number;
  readonly format: string;
  /** The module whose fragment stage puts out what would be stored, at location 0. */
  readonly module: Module;
}

export interface FragmentStoreSplit {
  /** The module with the fragment stage's stores and the storage textures taken out. */
  readonly main: Module;
  readonly stores: readonly FragmentStore[];
}

const isStore = (e: Expr): e is Expr & { kind: "CallIntrinsic" } =>
  e.kind === "CallIntrinsic" && e.op.name === "textureStore" && e.args[0]?.type.kind === "StorageTexture";
const targetOf = (e: Expr & { kind: "CallIntrinsic" }): string => {
  const t = e.args[0]!;
  if (t.kind !== "ReadInput") throw new Error("fragmentStores: a textureStore whose texture is not a module's");
  return t.name;
};

/** The module's fragment entry stores (to whatever texture), anywhere in its functions. */
function storesIn(s: Stmt): (Expr & { kind: "CallIntrinsic" })[] {
  const found: (Expr & { kind: "CallIntrinsic" })[] = [];
  visitStmt(s, { preStmt: (x) => { if (x.kind === "Expression" && isStore(x.value)) found.push(x.value); } });
  return found;
}

/**
 * Splits the module's fragment stage when it stores to storage textures.
 * Undefined when it does not. Throws where a store is not at the
 * fragment's own pixel or not in the entry.
 */
export function splitFragmentStores(module: Module, label = "shader"): FragmentStoreSplit | undefined {
  const at = module.values.findIndex((v) => v.kind === "Entry" && v.entry.stage === "fragment");
  if (at < 0) return undefined;
  const entry = (module.values[at] as ValueDef & { kind: "Entry" }).entry;
  for (const v of module.values) {
    if (v.kind === "Function" && storesIn(v.body).length > 0) {
      throw new Error(`${label}: a fragment stage's textureStore inside a function other than the entry ("${v.signature.name}") cannot be drawn`);
    }
  }
  const stores = storesIn(entry.body);
  if (stores.length === 0) return undefined;

  // the fragment's own pixel: vec2i / vec2u of position.xy, through immutable declarations of the entry
  const lets = new Map<Var, Expr>();
  visitStmt(entry.body, { preStmt: (x) => { if (x.kind === "Declare" && !x.var.mutable && x.init?.kind === "Expr") lets.set(x.var, x.init.value); } });
  const own = (e: Expr): boolean => {
    while (e.kind === "Var" && lets.has(e.var)) e = lets.get(e.var)!;
    if (e.kind !== "Convert") return false;
    const s = e.value;
    return s.kind === "VecSwizzle" && s.comps.length === 2 && s.comps[0] === "x" && s.comps[1] === "y"
      && s.value.kind === "ReadInput" && s.value.scope === "Builtin" && s.value.name === "position";
  };
  for (const s of stores) {
    if (!own(s.args[1]!)) throw new Error(`${label}: a fragment stage's textureStore to "${targetOf(s)}" at another pixel than its own cannot be drawn`);
  }

  const textures = module.values.filter((v): v is ValueDef & { kind: "Sampler" } => v.kind === "Sampler" && v.type.kind === "StorageTexture");
  const without = (body: Stmt): Stmt => mapStmt(body, { stmt: (x) => x.kind === "Expression" && isStore(x.value) ? { kind: "Nop" } : x });
  const others = module.values.filter((v) => !textures.includes(v as ValueDef & { kind: "Sampler" }));
  const withEntry = (e: EntryDef): Module => ({ ...module, values: others.map((v, i) => i === others.indexOf(module.values[at]!) ? { kind: "Entry", entry: e } : v) });

  const main = withEntry({ ...entry, body: without(entry.body) });
  const used = [...new Set(stores.map(targetOf))];
  return {
    main,
    stores: used.map((name): FragmentStore => {
      const t = textures.find((v) => v.name === name);
      if (t === undefined || t.type.kind !== "StorageTexture") throw new Error(`${label}: no storage texture "${name}"`);
      const valueType: Type = stores.find((s) => targetOf(s) === name)!.args[2]!.type;
      const value: Var = { name: "_fs_value", type: valueType, mutable: true };
      const hit: Var = { name: "_fs_stored", type: { kind: "Bool" }, mutable: true };
      const bool = (b: boolean): Expr => ({ kind: "Const", value: { kind: "Bool", value: b }, type: { kind: "Bool" } });
      // what ends the invocation: the value where it stored, else nothing
      const finish = (): Stmt => ({
        kind: "Sequential", body: [
          { kind: "If", cond: { kind: "Not", value: { kind: "Var", var: hit, type: hit.type }, type: { kind: "Bool" } }, then: { kind: "Discard" } },
          { kind: "WriteOutput", name: "_fs_store", value: { kind: "Expr", value: { kind: "Var", var: value, type: valueType } } },
          { kind: "Return" },
        ],
      });
      const body = mapStmt(entry.body, {
        stmt: (x) => {
          if (x.kind === "Expression" && isStore(x.value)) {
            if (targetOf(x.value) !== name) return { kind: "Nop" };
            return { kind: "Sequential", body: [
              { kind: "Write", target: { kind: "LVar", var: value, type: valueType }, value: x.value.args[2]! },
              { kind: "Write", target: { kind: "LVar", var: hit, type: hit.type }, value: bool(true) },
            ] };
          }
          if (x.kind === "WriteOutput") return { kind: "Nop" };
          if (x.kind === "Return" || x.kind === "Discard") return finish();
          return x;
        },
      });
      if (valueType.kind !== "Vector") throw new Error(`${label}: a textureStore to "${name}" of a ${valueType.kind}`);
      const el = valueType.element;
      const zero: Expr = { kind: "NewVector", type: valueType, components: Array.from({ length: valueType.dim }, (): Expr => ({
        kind: "Const", type: el,
        value: el.kind === "Float" ? { kind: "Float", value: 0 } : { kind: "Int", signed: el.kind === "Int" && el.signed, value: 0 },
      } as Expr)) };
      return {
        name, group: t.binding.group, binding: t.binding.slot, format: t.type.format,
        module: withEntry({
          ...entry,
          outputs: [{ name: "_fs_store", type: valueType, semantic: "_fs_store", decorations: [{ kind: "Location", value: 0 }] }],
          body: { kind: "Sequential", body: [
            { kind: "Declare", var: value, init: { kind: "Expr", value: zero } },
            { kind: "Declare", var: hit, init: { kind: "Expr", value: bool(false) } },
            body,
            finish(),
          ] },
        }),
      };
    }),
  };
}
