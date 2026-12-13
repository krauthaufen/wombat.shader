const INVALID: u32 = 0xffffffffu;

// The 18 depth bits hold log2 of the DISTANCE PROXY, not the raw NDC z.
//
// Reversed-Z is hyperbolic (ndc = near/zView), so quantising it linearly
// spends nearly all its precision on the first few metres: at 300 m the
// step is 2.3% of the value, larger than the comparator's 2% "same
// surface" tolerance — depth collapses into buckets and the fill shows
// iso-depth contour banding. A log scale gives CONSTANT relative
// precision instead: 40 octaves over 18 bits is ~0.01% everywhere.
//
// Offsets get 10 bits per axis (+-511 px), depth 12. The old split was
// 7/7/18, which capped the seed offset at 63 px -- so wherever the
// nearest point was farther than that the fill COULD NOT reference it
// and the pixel stayed background, drawing black borders around every
// Voronoi cell as soon as density dropped. Raising maxRadius did
// nothing because 63 was the encoding limit, not a tuning choice.
// 12 bits of log2 depth is still 40/4095 octaves = 0.68% relative,
// well inside the comparator's 2% same-surface tolerance.
fn packSeedQ(dx: i32, dy: i32, q: u32) -> u32 {
  return (u32(dx + 512) << 22u) | (u32(dy + 512) << 12u) | (q & 0xfffu);
}
fn quantProxy(proxy: f32) -> u32 {
  let l = clamp((log2(max(proxy, 1e-9)) + 20.0) / 40.0, 0.0, 1.0);
  return u32(l * 4095.0);
}
fn proxyOf(z: f32, revZ: f32) -> f32 {
  if (revZ != 0.0) { return 1.0 / max(z, 1e-9); }
  return z;
}
fn packSeed(dx: i32, dy: i32, z: f32, revZ: f32) -> u32 {
  return packSeedQ(dx, dy, quantProxy(proxyOf(z, revZ)));
}
fn seedOffset(s: u32) -> vec2i {
  return vec2i(i32((s >> 22u) & 1023u) - 512, i32((s >> 12u) & 1023u) - 512);
}
/// log2 of the distance proxy — this is literally what the bits hold, so
/// reading it costs nothing and plane maths in log space is scale-free
fn seedLog(s: u32) -> f32 {
  return (f32(s & 0xfffu) / 4095.0) * 40.0 - 20.0;
}
/// monotone distance proxy (bigger = farther), as stored
fn seedProxy(s: u32) -> f32 {
  return exp2((f32(s & 0xfffu) / 4095.0) * 40.0 - 20.0);
}
/// back to an NDC depth for downstream shading
fn seedZ(s: u32, revZ: f32) -> f32 {
  let p = seedProxy(s);
  if (revZ != 0.0) { return 1.0 / p; }
  return p;
}

struct IU { reversedZ: f32, pickGroup: f32, _p1: f32, _p2: f32 }
@group(0) @binding(0) var pick: texture_2d<f32>;
@group(0) @binding(1) var seedOut: texture_storage_2d<r32uint, write>;
@group(0) @binding(2) var<uniform> iu: IU;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dim = textureDimensions(seedOut);
  if (gid.x >= dim.x || gid.y >= dim.y) { return; }
  let s = textureLoad(pick, vec2i(gid.xy), 0);
  let z = s.z;
  // Seeding EVERY pixel with depth is right when the frame is one point
  // cloud and wrong otherwise: a mesh edge becomes a seed and the fill
  // spreads it, so thin geometry (a wireframe, a line) grows into solid
  // bars. A dataset tags its fragments with a group number through a
  // uniform - the integer part of the G-buffer's .w - and the pass is
  // given the number it owns, so the fill stays inside the dataset that
  // wants it. Non-seed pixels still act as occluders downstream; they
  // simply do not spread.
  let isCloud = iu.pickGroup < 0.0 || floor(s.w) == iu.pickGroup;
  if (z > 0.0 && z < 1.0 && isCloud) {
    textureStore(seedOut, vec2i(gid.xy), vec4u(packSeed(0, 0, z, iu.reversedZ), 0, 0, 0));
  } else {
    textureStore(seedOut, vec2i(gid.xy), vec4u(INVALID, 0, 0, 0));
  }
}
