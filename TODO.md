# wombat.shader — TODO

Status: ✅ stable (0.5.9). TS → WGSL/GLSL compiler with IR optimisation
(inlining, cross-stage I/O elimination, const-fold, CSE, DCE, helper-fusion
linker, matrix row/col reversal). All 12 planned phases shipped; 182+ tests.

Reference docs kept: `docs/INTRINSICS.md`, `docs/IR.md`.

## Open

- **Re-export substitution passes from the root entry** (minor nicety) — the IR
  substitution passes (`substituteUniforms` / `substituteAttributes` /
  `substituteInputs`) already ship via the `./passes` subpath and are used by
  wombat.rendering's heap rewriter; the decoder VS is composed with `effect()` +
  `composeStages` (no new shader API was needed). Just re-export the passes from
  the root entry too for discoverability.
- **`NewStruct` IR node** — construct struct values in the IR. Unblocks
  wombat.fable storage-buffer record writeback + `arrayLength` (central TODO #4).
- **Structs in storage buffers** (general gap, found 2026-11-25 from
  wombat.rendering's heap-managed storage buffers) — the inline-marker frontend
  cannot declare a struct-typed storage array: `declare const Lamps: Storage<{
  Position: V3f; Strength: number }[], "read">` fails with "unresolved identifier
  'Lamps'", because `tsTypeToIR` (wombat.shader-vite `typeMapper`) maps only
  scalars, vectors, matrices and arrays and returns `undefined` for an object
  type. Needs: object type / interface → `Struct` IR type (with the struct
  emitted into `Module.types`), member access on such values, and the
  `NewStruct` node above. Today a struct-typed storage buffer can only be built
  as hand-written IR (`parseShader` + an explicit `StorageBuffer` ValueDef), and
  wombat.rendering constructs struct values with a `CallIntrinsic` named after
  the struct as a stand-in for `NewStruct`.
- **Intrinsic ergonomics** (low priority) — (a) a ships-with-package
  ambient-global types pattern so users don't `import { abs, max, … }` per file;
  (b) `.d.ts` gaps confirmed: the vec/mat constructors (`vec2..4`, `ivec*`,
  `uvec*`, `mat2..4` / `matNxM`), `textureGather`, and `any` / `all` are in
  `SHIPPED_INTRINSIC_NAMES` but have no type declaration. (`dot` / `length` /
  `cross` / `distance` / `normalize` are intentionally methods on wombat.base
  vectors — not gaps.)

## Out of scope (not planned)

- Tessellation / geometry / raytracing stages (no web surface).
- SPIR-V (no web surface).
- Surface composition (belongs to the rendering framework).
- Bindless / texture arrays (deferred until a concrete need).
- aval-driven adaptive uniforms (deliberately out of scope).
