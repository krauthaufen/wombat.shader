@group(0) @binding(0) var<storage, read_write> Constituents: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> MainHeap:     array<f32>;
@group(0) @binding(2) var<storage, read>       RecordData:   array<u32>;
struct CountUniform { count: u32, zeroBits: u32, one: f32, negOne: f32 }
@group(0) @binding(3) var<uniform>             Count: CountUniform;

const RECORD_STRIDE: u32 = 8u;


// launder: value-preserving, but an opaque integer op the optimizer
// cannot trace through (Count.zeroBits == 0 at runtime).
fn ln_(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ Count.zeroBits); }
fn two_sum(a: f32, b: f32) -> vec2<f32> {
  let s  = a + b;
  let bb = fma(Count.one, s, -a);
  let t1 = fma(Count.one, s, -bb);
  let t2 = fma(Count.one, a, -t1);
  let t3 = fma(Count.one, b, -bb);
  return vec2<f32>(s, t2 + t3);
}
fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
  let s = a + b;
  let t = fma(Count.one, s, -a);
  return vec2<f32>(s, fma(Count.one, b, -t));
}
// Veltkamp split with LAUNDERED halves. The laundering is load-bearing on
// two fronts: Apple's fast-math distributes Dekker's partial products into
// exact symbolic cancellation (err ≡ a*b - p ≡ 0) unless the halves are
// opaque; and an fma-based two_prod (err = fma(a,b,-p)) is NOT an option —
// Qualcomm Adreno and Intel Xe lower fma() to an unfused multiply-add,
// which makes that error term exactly zero. Laundered Dekker needs no fma
// at all, so it is exact on every backend probed (NVIDIA/Vulkan, Apple
// M-series/Metal, Adreno/Android, Intel Xe/D3D).
fn lsplit12(a: f32) -> vec2<f32> {
  // 12/12 mantissa split (11 explicit + implicit high bits): every partial
  // product below is <= 24 bits, i.e. exactly representable in f32.
  let hi = bitcast<f32>(bitcast<u32>(a) & 0xFFFFF000u);
  return vec2<f32>(ln_(hi), ln_(a - hi));
}
fn two_prod(a: f32, b: f32) -> vec2<f32> {
  let p = a * b;
  let A = lsplit12(a);
  let B = lsplit12(b);
  let err = ((A.x * B.x - p) + A.x * B.y + A.y * B.x) + A.y * B.y;
  return vec2<f32>(p, err);
}
fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let s = two_sum(a.x, b.x);
  let t = two_sum(a.y, b.y);
  let s3 = quick_two_sum(s.x, s.y + t.x);
  return quick_two_sum(s3.x, s3.y + t.y);
}
fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let p      = two_prod(a.x, b.x);
  let cross1 = fma(a.x, b.y, p.y);
  let cross  = fma(a.y, b.x, cross1);
  return quick_two_sum(p.x, cross);
}


const SLOT_PAYLOAD_MASK: u32 = 0x1FFFFFFFu;
fn slot_tag(h: u32) -> u32 { return h >> 29u; }
fn slot_payload(h: u32) -> u32 { return h & SLOT_PAYLOAD_MASK; }

// One df32 mat4 entry (r,c) of the matrix referenced by handle h.
//   tag 0 = constituent slot: Constituents[idx*16 + r*4 + c]   (df32 hi/lo)
//   tag 1 = host drawHeader:  MainHeap[(byte>>2) + r*4 + c]     (plain f32 → (v, 0))
fn load_entry_mat4(h: u32, r: u32, c: u32) -> vec2<f32> {
  let tag = slot_tag(h);
  let p   = slot_payload(h);
  if (tag == 0u) {
    return Constituents[p * 16u + r * 4u + c];
  }
  return vec2<f32>(MainHeap[(p >> 2u) + r * 4u + c], 0.0);
}

fn write_mat4_entry(out_byte: u32, r: u32, c: u32, v: f32) {
  MainHeap[(out_byte >> 2u) + r * 4u + c] = v;
}
// Write one df32 mat4 entry (r,c) into a constituent slot — keeps both hi+lo
// so a downstream §7 pass reads it at full df32 precision. Used by the chain
// pass, whose output IS a per-RO Model constituent (not a collapsed uniform).
fn write_constituent_entry(slot: u32, r: u32, c: u32, e: vec2<f32>) {
  Constituents[slot * 16u + r * 4u + c] = e;
}
fn write_mat3_entry(out_byte: u32, r: u32, c: u32, v: f32) {
  // std140 mat3<f32>: 3 rows × 4-float stride; the 4th column per row is left untouched.
  MainHeap[(out_byte >> 2u) + r * 4u + c] = v;
}


fn wr_upper3(m: mat4x4<f32>) -> mat3x3<f32> { return mat3x3<f32>(m[0].xyz, m[1].xyz, m[2].xyz); }
fn wr_face(m: mat4x4<f32>) -> mat4x4<f32> {
  return mat4x4<f32>(
    vec4<f32>(length(m[0].xyz), 0.0, 0.0, 0.0),
    vec4<f32>(0.0, length(m[1].xyz), 0.0, 0.0),
    vec4<f32>(0.0, 0.0, length(m[2].xyz), 0.0),
    m[3]);
}
fn wr_pixel(m: mat4x4<f32>, p: mat4x4<f32>, k: mat4x4<f32>, face: f32) -> mat4x4<f32> {
  let t = m[3];
  let c0 = p * t;
  let c1 = p * (t + vec4<f32>(0.0, 1.0, 0.0, 0.0));
  let per = abs(c1.y / max(c1.w, 1.0e-5) - c0.y / max(c0.w, 1.0e-5));
  let s = k[0][0] / max(per, 1.0e-20);
  if (face > 0.5) {
    return mat4x4<f32>(vec4<f32>(s, 0.0, 0.0, 0.0), vec4<f32>(0.0, s, 0.0, 0.0), vec4<f32>(0.0, 0.0, s, 0.0), t);
  }
  let a0 = m[0].xyz / max(length(m[0].xyz), 1.0e-20);
  let a1 = m[1].xyz / max(length(m[1].xyz), 1.0e-20);
  let a2 = m[2].xyz / max(length(m[2].xyz), 1.0e-20);
  return mat4x4<f32>(vec4<f32>(a0 * s, 0.0), vec4<f32>(a1 * s, 0.0), vec4<f32>(a2 * s, 0.0), t);
}
fn wr_inv_ortho(m: mat4x4<f32>) -> mat4x4<f32> {
  let r0 = m[0].xyz / max(dot(m[0].xyz, m[0].xyz), 1.0e-30);
  let r1 = m[1].xyz / max(dot(m[1].xyz, m[1].xyz), 1.0e-30);
  let r2 = m[2].xyz / max(dot(m[2].xyz, m[2].xyz), 1.0e-30);
  let t = m[3].xyz;
  return mat4x4<f32>(
    vec4<f32>(r0.x, r1.x, r2.x, 0.0),
    vec4<f32>(r0.y, r1.y, r2.y, 0.0),
    vec4<f32>(r0.z, r1.z, r2.z, 0.0),
    vec4<f32>(-dot(r0, t), -dot(r1, t), -dot(r2, t), 1.0));
}

fn dfchain_2(in0: u32, in1: u32) -> mat4x4<f32> {
  var P: array<vec2<f32>, 16>;
  for (var r: u32 = 0u; r < 4u; r = r + 1u) {
    for (var c: u32 = 0u; c < 4u; c = c + 1u) { P[r * 4u + c] = load_entry_mat4(in0, r, c); }
  }
  {
    var Q: array<vec2<f32>, 16>;
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
      for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        var acc = vec2<f32>(0.0, 0.0);
        for (var t: u32 = 0u; t < 4u; t = t + 1u) {
          acc = df_add(acc, df_mul(P[r * 4u + t], load_entry_mat4(in1, t, c)));
        }
        Q[r * 4u + c] = acc;
      }
    }
    P = Q;
  }
  var m: mat4x4<f32>;
  for (var r: u32 = 0u; r < 4u; r = r + 1u) {
    for (var c: u32 = 0u; c < 4u; c = c + 1u) { let e = P[r * 4u + c]; m[c][r] = e.x + e.y; }
  }
  return m;
}


fn arm_1(in0: u32, out_byte: u32) {
  for (var r: u32 = 0u; r < 4u; r = r + 1u) {
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
      let e = load_entry_mat4(in0, r, c);
      write_mat4_entry(out_byte, r, c, e.x + e.y);
    }
  }
}

fn arm_2(in0: u32, out_byte: u32) {
  for (var i: u32 = 0u; i < 3u; i = i + 1u) {
    for (var j: u32 = 0u; j < 3u; j = j + 1u) {
      let e = load_entry_mat4(in0, j, i);
      write_mat3_entry(out_byte, i, j, e.x + e.y);
    }
  }
}

fn arm_3(in0: u32, in1: u32, in2: u32, out_byte: u32) {
  var P: array<vec2<f32>, 16>;
  for (var r: u32 = 0u; r < 4u; r = r + 1u) {
    for (var c: u32 = 0u; c < 4u; c = c + 1u) { P[r * 4u + c] = load_entry_mat4(in0, r, c); }
  }
  {
    var Q: array<vec2<f32>, 16>;
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
      for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        var acc = vec2<f32>(0.0, 0.0);
        for (var t: u32 = 0u; t < 4u; t = t + 1u) {
          acc = df_add(acc, df_mul(P[r * 4u + t], load_entry_mat4(in1, t, c)));
        }
        Q[r * 4u + c] = acc;
      }
    }
    P = Q;
  }
  {
    var Q: array<vec2<f32>, 16>;
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
      for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        var acc = vec2<f32>(0.0, 0.0);
        for (var t: u32 = 0u; t < 4u; t = t + 1u) {
          acc = df_add(acc, df_mul(P[r * 4u + t], load_entry_mat4(in2, t, c)));
        }
        Q[r * 4u + c] = acc;
      }
    }
    P = Q;
  }
  for (var r: u32 = 0u; r < 4u; r = r + 1u) {
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
      let e = P[r * 4u + c];
      write_mat4_entry(out_byte, r, c, e.x + e.y);
    }
  }
}


fn arm_chain(base: u32, out_slot: u32) {
  let count = RecordData[base + 2u];
  var P: array<vec2<f32>, 16>;
  for (var i: u32 = 0u; i < 16u; i = i + 1u) { P[i] = vec2<f32>(0.0, 0.0); }
  P[0] = vec2<f32>(1.0, 0.0); P[5] = vec2<f32>(1.0, 0.0);
  P[10] = vec2<f32>(1.0, 0.0); P[15] = vec2<f32>(1.0, 0.0);
  for (var k: u32 = 0u; k < count; k = k + 1u) {
    let h = RecordData[base + 3u + k];
    var Q: array<vec2<f32>, 16>;
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
      for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        var acc = vec2<f32>(0.0, 0.0);
        for (var t: u32 = 0u; t < 4u; t = t + 1u) {
          acc = df_add(acc, df_mul(P[r * 4u + t], load_entry_mat4(h, t, c)));
        }
        Q[r * 4u + c] = acc;
      }
    }
    P = Q;
  }
  for (var r: u32 = 0u; r < 4u; r = r + 1u) {
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
      write_constituent_entry(out_slot, r, c, P[r * 4u + c]);
    }
  }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= Count.count) { return; }
  let base = gid.x * RECORD_STRIDE;
  let rule_id = RecordData[base];
  let out_byte = RecordData[base + 1u] & SLOT_PAYLOAD_MASK;
  switch rule_id {
    case 2147483647u: { arm_chain(base, out_byte); }
    case 1u: { arm_1(RecordData[base + 2u], out_byte); }
    case 2u: { arm_2(RecordData[base + 2u], out_byte); }
    case 3u: { arm_3(RecordData[base + 2u], RecordData[base + 3u], RecordData[base + 4u], out_byte); }
    default: { return; }
  }
}
