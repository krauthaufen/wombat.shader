# The WGSL front end

`parseWgsl` reads WGSL source text into the IR, so that hand-written
WGSL can go through the same passes and emitters as shaders written in
TypeScript: to GLSL ES 3.00 for a WebGL2 backend, through
`computeAsPoints` for compute shaders there, or back to WGSL.

```ts
import { parseWgsl, textureSamplerPairs } from "@aardworx/wombat.shader/wgsl";
import { compileModule } from "@aardworx/wombat.shader";

const module = parseWgsl(source, {
  overrides: { WIDTH: 16 },        // values of `override` declarations, by name
  label: "edl.wgsl",               // for messages: `edl.wgsl:12:7: …`
  entryPoints: ["vs", "fs"],       // keep only these entries and what they use
});
const glsl = compileModule(module, { target: "glsl" });   // stages[i].source
```

It is its own lexer, parser (`src/wgsl/lex.ts`, `parse.ts`) and typed
lowering (`lower.ts`); errors are `WgslSyntaxError`s with line and
column. It does not validate WGSL the way a WGSL compiler does: it
accepts some programs Tint rejects (operator mixes that need
parentheses, for example). Feed it WGSL that compiles.

## Calling it

- **A vertex + fragment pair**: `compileModule(parseWgsl(src, { entryPoints: [vs, fs] }), { target: "glsl" })`.
  The stages are linked by `@location`: a fragment input takes the name
  of the vertex output at its location.
- **A compute entry**: `computeAsPoints(parseWgsl(src, { entryPoints: [name] }), { widthLog2, maxLoopWrites? })`,
  then `compileModule(points.module(site, logWords), { target: "glsl" })`
  for each site.
- **`entryPoints` is needed** whenever the source has more than one
  entry of a stage: `compileModule` fuses same-stage entries into one
  (that is how effects compose), and `computeAsPoints` takes the first
  compute entry. With one entry a stage it can be left out.
- **Never pass `skipMatrixReversal`** (see Matrices). `skipOptimisations`
  is fine. No other option is needed: resources of a parsed module are
  pinned (below), so the optimiser neither drops nor renumbers them.
- `override` declarations become constants at parse time: from
  `options.overrides`, else their default, else an error. A different
  value is a different module.

## What the module looks like

| WGSL | IR |
|---|---|
| `struct`, `alias` | types; `alias` and the predeclared ones (`vec3f`, `mat4x4f`) resolve away |
| `const` / `override` of a scalar | the literal, wherever it is used (loop bounds, array sizes and `@workgroup_size` read as numbers) |
| other `const` | `Constant` |
| `var<private>` | `Variable` |
| `var<uniform> u: U` | one `Uniform` value: a member a field, `buffer: "u"`, pinned to the group and binding |
| `var<storage, …>` | `StorageBuffer`, `keep` and `fixedAccess` (the declared access mode stays); `atomic<u32>` elements are `AtomicU32` |
| `var t: texture_*`, `var s: sampler` | `Sampler` values typed `Texture` / `StorageTexture` / `Sampler`, pinned |
| `fn` | `Function`; `pure` is computed (no writes to buffers or module variables, no `discard`, no impure calls) |
| `@vertex` / `@fragment` / `@compute` | `Entry`, in the shape the TypeScript front end gives |

**Uniform members are renamed.** The IR has no uniform structs: a member
is a name of its own (and a global in GLSL). Member `f` of buffer `u`
is `u_f`, unless it already starts with `u_`. So `u.size` is `u.u_size`
in emitted WGSL and `u_size` in the GLSL block `u`. A uniform that is
not a struct, `var<uniform> step: vec4f`, is the one member `step_value`.

**Bindings survive.** Every resource keeps its `@group` and `@binding`
on the WGSL target, used or not, and `compiled.interface` reports the
same numbers. GLSL has neither; its names are the WGSL names.

**Names.** A declaration whose name GLSL keeps for itself (`texture`,
`sample`, `input`, `float`, …) gets a `_` appended; a local that shadows
another, or is named like something at module scope or like a name the
emitters use (`in`, `out`, the builtin names), gets a number
(`x_1`). Entry points keep their names.

**Entries.** Parameters and struct members with `@location` are
`inputs`, read as `ReadInput("Input", name)`; `@builtin` ones are read
by their semantic (`ReadInput("Builtin", "global_invocation_id")`) and
listed in `arguments` (compute) or `inputs` (vertex, fragment), named by
the semantic, which is the convention the emitters need. The return
value becomes `outputs` and `WriteOutput`s: a returned struct local that
is only assigned member by member (`var out: VsOut; out.pos = …; return out;`)
turns into those writes directly. A single returned value is named
`gl_Position`, `gl_FragDepth` or `fragColor<location>`. A vertex output
named like a vertex input is prefixed `v_`. `@interpolate` and
`@workgroup_size` carry over.

On the WGSL target the emitter numbers vertex attributes itself, in
declaration order (`interface.attributes` has them); on GLSL the
declared locations stay.

**Statements.** All of WGSL's; three are reshaped. `switch` cases get
the `break` that WGSL implies (the IR's fall through). A variable
without an initialiser gets WGSL's zero value written out (GLSL has
none). `loop { … continuing { … } }` has no IR form: without a
`continue` in the body the block is appended to it; with one, and a
single simple statement in the block, the loop is a `for (; true; step)`;
anything else is refused.

**Typing.** Abstract numbers stay abstract while they are folded
(`const N = 4; const M = N * 2 + 1;`) and take a type where they are
used: the declared one, the other operand's, the parameter's, else `i32`
/ `f32`. `let` and `var` take their initialiser's type. Built-in
functions resolve by argument type and use the intrinsic table of the
TypeScript front end (`frontend/intrinsics.ts`); `wgsl/builtins.ts` adds
what only WGSL has.

## Matrices

WGSL text is in the target's convention, the IR is in the transpose of
it, and `reverseMatrixOps` converts when a module is compiled. A parsed
module is in the IR's convention: inside functions the front end writes
every matrix operation the other way round, so that the pass gives the
source's operation back.

| WGSL | IR | compiled |
|---|---|---|
| `M * v` | `MulVecMat(v, M)` | `M * v` |
| `v * M` | `MulMatVec(M, v)` | `v * M` |
| `A * B` | `MulMatMat(B, A)` | `A * B` |
| `m[c]`, `m[c][r]` | `MatrixRow(m, c)`, `VecItem(MatrixRow(m, c), r)` | `m[c]`, `m[c][r]` |
| `matCxR(c0, c1, …)` | `MatrixFromRows` | `matCxR(c0, c1, …)` |
| `matCxR(s, s, …)` | `NewMatrix`, same order | the same |
| `transpose(m)` | `Transpose` | `transpose(m)` |

Types are the target's (`mat3x2<f32>` is 3 columns of 2 on both sides),
and so is data: a matrix in a uniform or storage buffer is laid out as
the WGSL source says. Module-scope initialisers are not visited by the
pass and stay literal (column constructors become `NewMatrix` there).

Applying `reverseMatrixOps` to a literally parsed module instead would
not do: the pass tags the module it returns so that `compileModule`
does not run it again, and it leaves module-scope initialisers alone.
`skipMatrixReversal` on a parsed module emits the transposed program.

`tests/wgsl-parse-matrix.test.ts` runs a shader with every form above
(square and not, in uniform and storage buffers, at module scope) on
Dawn, as written and as compiled, and compares the numbers.

## Textures and samplers

They stay apart, as declared, and calls keep WGSL's argument shape:
`CallIntrinsic(texture, [t, s, uv])` for `textureSample(t, s, uv)`. On
the WGSL target they are emitted as they were. For GLSL, `legaliseTypes`
folds them: the texture is the GLSL sampler (`sampler2D t`), the sampler
argument and the sampler declaration go.

| WGSL | GLSL ES 3.00 |
|---|---|
| `textureSample(t, s, uv)` / `…Level` / `…Bias` / `…Grad` | `texture(t, uv)` / `textureLod` / `texture(t, uv, bias)` / `textureGrad` |
| `textureLoad(t, c, level)` | `texelFetch(t, ivecN(c), int(level))` |
| `textureDimensions(t[, level])` | `uvecN(textureSize(t, level))` |
| `textureSampleCompare(d, s, uv, ref)` | `texture(d, vec3(uv, ref))`, `d` a `sampler2DShadow` |
| a depth texture that is only read | an ordinary sampler, `.x` of the result |

`textureSamplerPairs(module)` gives texture name → sampler name, for the
host to set the sampling state of the texture's unit from the WGSL
sampler's.

## Not supported

Refused with a message that names the construct:

- at parse time: `var<workgroup>` (the IR has no variables shared by a
  workgroup; `workgroupBarrier()` itself is a `Barrier`), pointers
  (`ptr<…>` parameters, `&x` / `*p` outside the atomics and
  `arrayLength`), `@align` / `@size`, `f16`, `atomicCompareExchangeWeak`,
  `loop`s whose `continuing` cannot be reshaped, assignment to a swizzle
  that names a component twice (a swizzle of several different components
  is taken: this library's own WGSL emitter writes it);
- on the GLSL target: atomics, storage textures outside
  `computeAsPoints`, multisampled and array textures, one texture with
  two samplers, a depth texture both compared and read, `textureGather`,
  `textureNumLevels` / `…Layers` / `…Samples`, `arrayLength`, `fma`,
  `countLeadingZeros`, `countTrailingZeros`.

## The corpus

`tests/fixtures/wgsl-corpus/` holds the hand-written WGSL of wombat.dom
and wombat.rendering (32 shaders, template interpolations filled in);
`tests/wgsl-parse-corpus.test.ts` parses each, compiles it back to WGSL
(checked by Dawn, and stable when read back), to GLSL, and through
`computeAsPoints`, and lists what does not hold and why.
