struct W {
  projInv: mat4x4f,
  near: f32, tol: f32, _p0: f32, _p1: f32,
  size: vec2u, fitSize: vec2u,
}
@group(0) @binding(0) var pickIn: texture_2d<f32>;
@group(0) @binding(1) var planeZ: texture_2d<f32>;
@group(0) @binding(2) var pickOut: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var<uniform> u: W;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u.size.x || gid.y >= u.size.y) { return; }
  let px = vec2i(gid.xy);
  let s = textureLoad(pickIn, px, 0);
  // Copy first, unconditionally: this is a different texture from the
  // input, so a pixel that is not corrected still has to carry its
  // original G-buffer across or it would read as empty.
  textureStore(pickOut, px, s);
  let z = s.z;
  if (z <= 0.0 || z >= 1.0) { return; }

  let uv = (vec2f(px) + 0.5) / vec2f(u.size);
  let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
  let v = u.projInv * ndc;
  let vz = v.z / v.w;

  let q = vec2i(vec2f(px) * (vec2f(u.fitSize) / vec2f(u.size)));
  let pz = textureLoad(planeZ, q, 0).x;
  if (pz >= 0.0) { return; }                       // 0 = no fit here
  if (abs(pz - vz) > max(0.05, u.tol * abs(vz))) { return; }

  // Reversed-Z with an infinite far plane: ndc = near / distance.
  let nz = u.near / max(-pz, 1e-6);
  if (nz <= 0.0 || nz >= 1.0) { return; }
  textureStore(pickOut, px, vec4f(s.x, s.y, nz, s.w));
}
