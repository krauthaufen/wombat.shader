struct U {
  projInv: mat4x4f,
  radiusWorld: f32,
  intensity: f32,
  projM11: f32,
  pickGroup: f32,   // >= 0 = occlude only this group (floor of pick .w)
  size: vec2u,
}
@group(0) @binding(0) var pick: texture_2d<f32>;
@group(0) @binding(1) var outAo: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> u: U;

fn viewPosAt(px: vec2i) -> vec4f {
  let s = textureLoad(pick, px, 0);
  let z = s.z;
  if (z <= 0.0 || z >= 1.0) { return vec4f(0.0); }
  // Group filter. A screen-space pass belongs to a DATASET, not to the
  // frame: run unfiltered over a scene holding several and it fits a
  // plane across depths from different surfaces, seeds a fill from a
  // mesh edge, or occludes one dataset with another's geometry.
  //
  // The G-buffer already carries a per-fragment value the scene chooses
  // - PickPartIndex in .w - so a dataset tags its fragments with a
  // group number through a uniform and each pass is given the number it
  // owns. Cheaper than rendering the groups to separate targets: one
  // scene pass, no extra attachments, no compositing, and two datasets
  // can run the SAME effect with different settings by running the pass
  // twice with different group numbers.
  //
  // The integer part is the group; the fraction is left for the scene
  // to use (spacingScale reads .w as a world-space spacing, so a
  // scene wanting both packs group + spacing with spacing < 1).
  if (u.pickGroup >= 0.0 && floor(s.w) != u.pickGroup) { return vec4f(0.0); }
  let uv = (vec2f(px) + 0.5) / vec2f(u.size);
  let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
  let v = u.projInv * ndc;
  return vec4f(v.xyz / v.w, 1.0);
}

fn n24decode(e: f32) -> vec3f {
  let i = i32(e);
  let xi = (i >> 12) & 4095;
  let yi = i & 4095;
  var x = f32(xi) / 4095.0 * 2.0 - 1.0;
  var y = f32(yi) / 4095.0 * 2.0 - 1.0;
  let z0 = 1.0 - abs(x) - abs(y);
  if (z0 < 0.0) {
    let ox = x;
    x = (1.0 - abs(y)) * select(-1.0, 1.0, ox >= 0.0);
    y = (1.0 - abs(ox)) * select(-1.0, 1.0, y >= 0.0);
  }
  return normalize(vec3f(x, y, z0));
}

const DIRS = 8u;
const STEPS = 4u;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u.size.x || gid.y >= u.size.y) { return; }
  let px = vec2i(gid.xy);
  let p = viewPosAt(px);
  if (p.w == 0.0) { textureStore(outAo, px, vec4f(1.0)); return; }
  let s = textureLoad(pick, px, 0);
  let n = n24decode(s.y);

  // Screen-space step length for the world radius at this depth.
  let pixR = u.radiusWorld * u.projM11 * f32(u.size.y) / (2.0 * max(0.1, abs(p.z)));
  let stepPx = max(1.0, pixR / f32(STEPS));

  var occl = 0.0;
  // Per-pixel rotation to decorrelate direction sets (cheap hash).
  let rot = fract(sin(f32(gid.x) * 12.9898 + f32(gid.y) * 78.233) * 43758.5453) * 6.2831853;
  for (var d = 0u; d < DIRS; d++) {
    let a = rot + f32(d) * (6.2831853 / f32(DIRS));
    let dir = vec2f(cos(a), sin(a));
    var best = 0.0;
    for (var st = 1u; st <= STEPS; st++) {
      let q = vec2i(vec2f(px) + dir * stepPx * f32(st));
      if (q.x < 0 || q.y < 0 || q.x >= i32(u.size.x) || q.y >= i32(u.size.y)) { break; }
      let vq = viewPosAt(q);
      if (vq.w == 0.0) { continue; }
      let dl = vq.xyz - p.xyz;
      let dist = length(dl);
      if (dist < 1e-4 || dist > u.radiusWorld) { continue; }
      let h = dot(n, dl / dist) - 0.08;           // bias against self-shadowing
      if (h > best) { best = h; }
    }
    occl += max(0.0, best);
  }
  let ao = clamp(1.0 - occl / f32(DIRS) * u.intensity, 0.0, 1.0);
  textureStore(outAo, px, vec4f(ao, ao, ao, 1.0));
}
