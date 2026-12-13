// parseWgsl: statements, expressions, typing. The source and what the
// parsed module compiles to run on Dawn and must leave the same values.
import { describe, expect, it } from "vitest";
import { parseWgsl } from "@aardworx/wombat.shader/wgsl";
import { compileModule } from "@aardworx/wombat.shader";
import { validateWgsl, formatFailure } from "./_wgsl-validator.js";
import { runCompute, worst } from "./_wgsl-run.js";

const HEAD = /* wgsl */ `
struct P { a: f32, n: u32, v: vec3<f32>, k: array<i32, 4> }
struct Params { scale: f32, count: u32, bias: vec2<f32>, mask: vec4<u32> }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> o: array<u32>;
var<private> at: u32 = 0u;
fn pu(x: u32) { o[at] = x; at++; }
fn pi(x: i32) { pu(bitcast<u32>(x)); }
fn pf(x: f32) { pu(bitcast<u32>(x)); }
fn pb(x: bool) { pu(select(0u, 1u, x)); }
fn p3(x: vec3<f32>) { pf(x.x); pf(x.y); pf(x.z); }
`;

const CASES: Record<string, string> = {
  "literals and abstract numbers": `
    const N = 4;                 // abstract: i32 here, u32 there
    const H: f32 = 0.5;
    const BIG = 0xFFFFFFFFu;
    const E = 1e-2 + 2.5E1 + .5 + 3. + 0x1p4 + 0x.8p1;
    alias Idx = u32;
    @compute @workgroup_size(1) fn main() {
      let a = 1; let b = 1.0; let c = 1u; var d: u32 = 3; let e: f32 = 2;
      pi(a); pf(b); pu(c); pu(d); pf(e);
      pi(N + a); pu(N + c); pf(N * H); pf(f32(N) / 3); pi(7 / 2); pf(7 / 2.0); pi(-7 / 2); pi(-7 % 3); pi(7 % -3);
      pu(BIG); pu(0x10u); pi(0x7FFFFFFF); pf(E); pf(1e3f); pf(2f); pi(3i);
      let v = vec3(1, 2, 3); let w = vec3(1.5, 2, 3); let x = vec3<f32>(1); let y = vec2f(0.25) + 1;
      pi(v.z); p3(w); p3(x); pf(y.x); pf(y.y);
      let i: Idx = 2; pu(i + 1);
      pu(1u << 3); pi(1 << c); pi(-8 >> 1u); pu(0x80000000u >> 4u); pi(~5); pu(~5u); pi(-(-3));
      pu(u32(3.9)); pi(i32(-3.9)); pf(f32(7u)); pu(u32(true)); pb(bool(0u)); pb(bool(2.5)); pf(f32(c) * 2);
      pf(max(1, 2.5)); pi(max(1, 2)); pu(min(c, 7)); pf(clamp(5, 0.0, 2)); pf(abs(-2)); pi(abs(-2)); pf(sqrt(4));
      var arr = array<f32, N>(1, 2, 3, 4); arr[N - 1] = 9; pf(arr[3]); pf(arr[a]);
      let arr2 = array(1u, 2u, 3u); pu(arr2[2]);
    }`,
  "operators": `
    @compute @workgroup_size(1) fn main() {
      let a = src[0]; let b = src[1]; let fa = f32(src[2]) * params.scale; let fb = params.bias.y;
      let ia = i32(src[3]) - 5;
      pu(a + b * 3u - 1u); pu((a + b) * 3u); pu(a / 3u); pu(a % 5u); pu(a & b); pu(a | b); pu(a ^ b); pu(a << 2u); pu(a >> 1u);
      pi(ia * -3); pi(ia / 2); pi(ia % 3); pi(ia >> 1u); pi(ia << 3u); pi(-ia);
      pf(fa + fb); pf(fa - fb); pf(fa * fb); pf(fa / fb); pf(-fa); pf(fa % 3.0); pf(-7.5 % 2.0);
      pb(a < b); pb(a <= b); pb(a > b); pb(a >= b); pb(a == b); pb(a != b);
      pb(a < b && fa > 0.0); pb(a > b || fa > 0.0); pb(!(a < b)); pb((a < b) != (fa > 0.0));
      pb((a < b) & (b < a)); pb((a < b) | (b < a));
      let v = vec3<f32>(fa, fb, 2.0); let w = vec3<f32>(1.0, fa, fb);
      p3(v + w); p3(v - w); p3(v * w); p3(v / w); p3(v * 2.0); p3(2.0 * v); p3(v + 1.0); p3(1.0 - v); p3(-v); p3(v / 2.0);
      let m = vec3<u32>(a, b, 7u) & params.mask.xyz; pu(m.x); pu(m.y); pu(m.z);
      let s = vec3<u32>(a, b, 7u) << vec3<u32>(1u, 2u, 3u); pu(s.x); pu(s.y); pu(s.z);
      let lt = v < w; pb(lt.x); pb(lt.y); pb(lt.z); pb(any(lt)); pb(all(lt)); pb(all(v == v)); pb(any(v != v));
      pu(((a + b) << 2u) >> 1u);
      pb(a + 1u < b * 2u);
      var c = a; c += b; c *= 3u; c -= 1u; c /= 2u; c %= 100u; c <<= 2u; c >>= 1u; c |= 0x100u; c &= 0xFFFu; c ^= 5u; pu(c);
      var f = fa; f += 1.0; f *= 2.0; f -= 0.5; f /= 4.0; pf(f);
      var i = ia; i++; i++; i--; i += 1; i -= 1; pi(i);
    }`,
  "control flow": `
    fn classify(x: i32) -> i32 {
      switch x {
        case 0 { return 10; }
        case 1, 2 { return 20; }
        case 3: { }
        default { return -1; }
      }
      return 30;
    }
    fn collatz(n: u32) -> u32 {
      var x = n; var steps = 0u;
      while x != 1u { if x % 2u == 0u { x = x / 2u; } else { x = 3u * x + 1u; } steps++; }
      return steps;
    }
    fn early(x: f32) -> f32 { if x < 0.0 { return 0.0; } else if x > 1.0 { return 1.0; } return x * x; }
    @compute @workgroup_size(1) fn main() {
      for (var i = 0; i < 5; i++) { pi(classify(i)); }
      pu(collatz(27u)); pf(early(-1.0)); pf(early(0.5)); pf(early(3.0));
      var sum = 0u;
      for (var i = 0u; i < params.count; i += 2u) { if i == 4u { continue; } if i > 12u { break; } sum += src[i]; }
      pu(sum);
      var j = 0; var acc = 0;
      loop { if j >= 6 { break; } j++; if j == 3 { continue; } acc += j * j; }
      pi(acc);
      var k = 0u; var total = 0u;
      loop { total += k; continuing { k++; break if k > 5u; } }
      pu(total);
      var q = 0;
      loop { if q > 20 { break; } if q % 2 == 0 { q += 3; continue; } q += 1; continuing { q += 2; } }
      pi(q);
      var w = 10; var t = 0;
      for (; w > 0; ) { w -= 3; t++; }
      pi(t);
      var sw = 0u;
      for (var i = 0u; i < 6u; i++) {
        switch i % 4u { case 0u { sw += 1u; } case 1u { sw += 10u; continue; } case 2u { if i > 3u { break; } sw += 100u; } default { sw += 1000u; } }
        sw += 7u;
      }
      pu(sw);
      { let scoped = 5; pi(scoped); }
      { let scoped = 6.5; pf(scoped); }
      if params.count > 3u { pu(1u); } else { pu(2u); }
      _ = collatz(3u);
    }`,
  "scopes and names": `
    const texture = 3;           // free in WGSL, taken in GLSL
    fn mix_(a: f32) -> f32 { let sample = a * 2.0; return sample; }
    fn shadow(x: i32) -> i32 {
      var r = x;
      { let x = r * 2; r += x; { let x = 100; r += x; } r += x; }
      for (var x = 0; x < 3; x++) { r += x; }
      if r > 0 { let r2 = r; let x = 7; r = r2 + x; }
      return r + x;
    }
    @compute @workgroup_size(1) fn main() {
      let out = 3; let in = 4; let position = 5; let input = 6; let output = 7; let main_ = 8;
      pi(out + in * position + input - output + main_ + texture);
      pf(mix_(1.25)); pi(shadow(2));
      let o2 = shadow(out); pi(o2);
      var float = 1.5; float += 1.0; pf(float);
      let params_scale = 2.0; pf(params_scale * params.scale);
      let i = 1; { let i = i + 1; pi(i); { let i = i * 10; pi(i); } pi(i); } pi(i);
    }`,
  "structs, arrays, swizzles": `
    struct Inner { p: vec2<f32>, id: u32 }
    struct Outer { a: Inner, list: array<Inner, 2>, w: f32 }
    const TABLE = array<vec2<f32>, 3>(vec2<f32>(1.0, 2.0), vec2<f32>(3.0, 4.0), vec2<f32>(5.0, 6.0));
    const UNIT = vec3<f32>(0.0, 1.0, 0.0);
    fn make(id: u32) -> Inner { return Inner(vec2<f32>(f32(id), 0.5), id); }
    fn sum(o: Outer) -> f32 { return o.a.p.x + o.list[0].p.y + o.list[1].p.x + o.w; }
    fn bump(i: Inner) -> Inner { var r = i; r.p.y += 1.0; r.id *= 2u; return r; }
    @compute @workgroup_size(1) fn main() {
      var s: Outer;
      pf(s.w); pu(s.list[1].id);                    // starts at zero
      s.a = make(3u); s.list[0] = bump(s.a); s.list[1].p = vec2<f32>(7.0, 8.0); s.list[1].id = 9u; s.w = 0.25;
      pf(sum(s)); pu(s.list[0].id); pf(s.list[0].p.y);
      let t = s; s.w = 5.0; pf(t.w); pf(s.w);
      var v = vec4<f32>(1.0, 2.0, 3.0, 4.0);
      v.x = 9.0; v.z = v.x; v.w = v.y; let u = v.wzyx; pf(u.x); pf(u.y); pf(u.z); pf(u.w); pf(v.bgr.x); pf(v[2]); v[1] = 6.0; pf(v.y);
      let i = 2; pf(TABLE[i].y); pf(TABLE[1].x); p3(UNIT * 3.0); p3(UNIT.zyx);
      var grid: array<array<u32, 3>, 2>; grid[1][2] = 5u; grid[0][1] = grid[1][2] + 1u; pu(grid[0][1]); pu(grid[1][0]);
      var e = Inner(); pu(e.id); e = Inner(vec2<f32>(1.0), 4u); pf(e.p.y);
      var z = vec3<u32>(); z.y = 2u; pu(z.x + z.y); let zf = vec2<f32>(); pf(zf.x);
      let whole = params; pf(whole.scale); pu(whole.mask.z); pf(params.bias.x);
      let vu = vec3<u32>(vec3<f32>(1.9, 2.1, 3.5)); pu(vu.x + vu.y + vu.z); let vf = vec2<f32>(vec2<u32>(3u, 4u)); pf(vf.y);
      let big = vec4<f32>(vec2<f32>(1.0, 2.0), 3.0, 4.0); let big2 = vec4<f32>(1.0, big.yz, 0.0); let big3 = vec4<f32>(big.xyz, 1.0); pf(big2.z + big3.w);
    }`,
  "built-in functions": `
    @compute @workgroup_size(1) fn main() {
      let x = f32(src[1]) * 0.37 + params.bias.x; let y = params.scale; let n = src[2]; let i = i32(src[3]) - 9;
      let v = vec3<f32>(x, y, 1.5); let w = vec3<f32>(y, 0.5, x);
      pf(sin(x)); pf(cos(x)); pf(tan(y)); pf(asin(0.5)); pf(acos(0.25)); pf(atan(x)); pf(atan2(x, y)); pf(sinh(y)); pf(cosh(y)); pf(tanh(x));
      pf(exp(y)); pf(exp2(y)); pf(log(x + 2.0)); pf(log2(x + 2.0)); pf(pow(x, 1.5)); pf(sqrt(x)); pf(inverseSqrt(x + 1.0));
      pf(abs(-x)); pf(sign(-x)); pf(floor(-x)); pf(ceil(-x)); pf(round(2.5)); pf(round(3.5)); pf(round(-x)); pf(trunc(-x)); pf(fract(x));
      pf(min(x, y)); pf(max(x, y)); pf(clamp(x, 0.2, 0.9)); pf(saturate(x * 3.0)); pf(mix(x, y, 0.25)); pf(step(0.5, x)); pf(smoothstep(0.0, 4.0, x));
      pf(degrees(x)); pf(radians(x)); pf(fma(x, y, 1.0));
      pf(dot(v, w)); p3(cross(v, w)); pf(length(v)); pf(distance(v, w)); p3(normalize(v)); p3(reflect(v, normalize(w))); p3(refract(normalize(v), normalize(w), 0.7));
      p3(faceForward(v, w, v)); p3(mix(v, w, 0.5)); p3(mix(v, w, vec3<f32>(0.1, 0.5, 0.9))); p3(clamp(v, vec3<f32>(0.0), vec3<f32>(1.0))); p3(saturate(v)); p3(min(v, w)); p3(abs(-v)); p3(floor(v * 1.7));
      pf(length(v.xy)); pi(dot(vec2<i32>(i, 2), vec2<i32>(3, i)));
      pi(min(i, 3)); pi(max(i, -2)); pi(clamp(i, -1, 1)); pi(abs(i)); pi(sign(i)); pu(min(n, 5u)); pu(max(n, 5u)); pu(clamp(n, 2u, 4u));
      pu(countOneBits(n * 7919u)); pu(reverseBits(n)); pu(firstLeadingBit(n + 40u)); pu(firstTrailingBit(n * 8u + 8u)); pu(countLeadingZeros(n + 1u)); pu(countTrailingZeros(n * 16u + 16u));
      pu(extractBits(0xABCD1234u, 8u, 12u)); pu(insertBits(0u, n, 4u, 8u)); pi(extractBits(-200, 4u, 6u));
      pu(pack4x8unorm(vec4<f32>(0.2, 0.4, 0.6, 1.0))); let un = unpack4x8unorm(0x80FF4020u); pf(un.x); pf(un.w);
      pf(select(x, y, n > 2u)); pf(select(x, y, n > 200u)); p3(select(v, w, vec3<bool>(true, false, true))); p3(select(v, w, x > 100.0));
      pu(select(1u, 2u, true)); pi(select(vec2<i32>(1, 2), vec2<i32>(3, 4), vec2<bool>(false, true)).y);
      pf(bitcast<f32>(0x40490FDBu)); pu(bitcast<u32>(1.0f)); pi(bitcast<i32>(0xFFFFFFFEu)); let bv = bitcast<vec2<u32>>(vec2<f32>(1.0, 2.0)); pu(bv.y);
      pu(arrayLength(&src)); pf(determinant(mat2x2<f32>(1.0, 2.0, 3.0, 4.0)));
    }`,
};

const UNIFORM = new Uint32Array(12);
new Float32Array(UNIFORM.buffer).set([1.75], 0);
UNIFORM[1] = 9;
new Float32Array(UNIFORM.buffer).set([0.625, -2.5], 2);
UNIFORM.set([0xFF, 0xF0F0, 0x3, 0x1], 4);
const STORAGE = Uint32Array.from({ length: 64 }, (_, i) => (i * 2654435761) >>> 28);

describe("parseWgsl: the compiled module computes what the source does (Dawn)", () => {
  for (const [name, code] of Object.entries(CASES)) {
    it(name, async () => {
      const source = HEAD + code;
      const input = { uniform: UNIFORM, storage: STORAGE, out: [4 * 512, 16] as const };
      const [want] = await runCompute(source, input);
      expect(new Set(want).size).toBeGreaterThan(8);
      for (const skipOptimisations of [true, false]) {
        const compiled = compileModule(parseWgsl(source), { target: "wgsl", skipOptimisations }).stages[0]!.source;
        const v = await validateWgsl(compiled);
        expect(v.ok, formatFailure(v)).toBe(true);
        const [got] = await runCompute(compiled, input);
        expect(worst(want, got), `skipOptimisations=${skipOptimisations}`).toBeLessThan(1e-5);
        // what was written out reads back as the same module
        const again = compileModule(parseWgsl(compiled), { target: "wgsl", skipOptimisations }).stages[0]!.source;
        if (skipOptimisations) expect(again).toBe(compiled);
        const [got2] = await runCompute(again, input);
        expect(worst(want, got2)).toBeLessThan(1e-5);
        // GLSL: no check but that it has a form (fma and the bit counts aside)
        if (name !== "built-in functions") compileModule(parseWgsl(source), { target: "glsl", skipOptimisations });
      }
    }, 60000);
  }
});
