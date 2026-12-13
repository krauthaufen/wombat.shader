struct U {
  projInv: mat4x4f, radiusPx: f32, tolerance: f32, ambient: f32,
  strength: f32, aoRadius: f32, aoIntensity: f32, projM11: f32,
  frame: f32, temporal: f32, tempTol: f32, denoise: f32, pickGroup: f32,
  size: vec2u, shadeSize: vec2u,
}
@group(0) @binding(0) var srcShade: texture_2d<f32>;
@group(0) @binding(1) var srcDepth: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<uniform> u: U;
@group(0) @binding(4) var srcNrm: texture_2d<f32>;
@group(0) @binding(5) var<uniform> step: vec4<f32>;   // .x = a-trous stride

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u.shadeSize.x || gid.y >= u.shadeSize.y) { return; }
  let px = vec2i(gid.xy);
  let c = textureLoad(srcShade, px, 0);
  if (c.w < 0.5) { textureStore(dst, px, c); return; }   // no geometry
  let z0 = textureLoad(srcDepth, px, 0).x;
  if (z0 == 0.0) { textureStore(dst, px, c); return; }

  // A-trous: a fixed 5x5 kernel whose taps are spread by the stride, run
  // several times with stride 1,2,4. Five passes of 25 taps reach the
  // radius a 33x33 box would, at a fraction of the cost — and each pass
  // re-evaluates the edge weights, so the stopping functions stay sharp
  // instead of smearing the way one wide blur does.
  let n0 = textureLoad(srcNrm, px, 0).xyz * 2.0 - 1.0;
  let st = i32(max(1.0, step.x));
  let ztol = max(0.02, u.tolerance * abs(z0) * 2.0 * f32(st));
  let kern = array<f32, 3>(0.375, 0.25, 0.0625);   // B3 spline row
  var acc = 0.0;
  var wsum = 0.0;
  for (var dy = -2; dy <= 2; dy++) {
    for (var dx = -2; dx <= 2; dx++) {
      let q = px + vec2i(dx, dy) * st;
      if (q.x < 0 || q.y < 0 || q.x >= i32(u.shadeSize.x) || q.y >= i32(u.shadeSize.y)) { continue; }
      let sc = textureLoad(srcShade, q, 0);
      if (sc.w < 0.5) { continue; }
      let z = textureLoad(srcDepth, q, 0).x;
      if (z == 0.0) { continue; }
      let dz = abs(z - z0);
      if (dz > ztol) { continue; }                       // different surface
      // Orientation stopping function: depth alone happily smooths across
      // a wall corner, where depth is continuous but the normal flips.
      let nq = textureLoad(srcNrm, q, 0);
      let wn = pow(max(dot(n0, nq.xyz * 2.0 - 1.0), 0.0), 32.0);
      let h = kern[abs(dx)] * kern[abs(dy)];
      let w = h * (1.0 - dz / ztol) * wn;
      if (w <= 0.0) { continue; }
      acc += sc.x * w;
      wsum += w;
    }
  }
  if (wsum <= 0.0) { textureStore(dst, px, c); return; }
  let v = acc / wsum;
  textureStore(dst, px, vec4f(v, v, v, 1.0));
}
