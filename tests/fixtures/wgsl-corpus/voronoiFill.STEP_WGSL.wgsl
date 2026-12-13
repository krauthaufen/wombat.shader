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

struct U { step: i32, reversedZ: i32, reach2: f32, tol: f32,
           nearRatio2: f32, _p0: f32, _p1: f32, _p2: f32 }
@group(0) @binding(0) var seedIn: texture_2d<u32>;
@group(0) @binding(1) var seedOut: texture_storage_2d<r32uint, write>;
@group(0) @binding(2) var<uniform> u: U;

// monotone proxy for view distance from NDC depth: reversed-Z -> 1/z
// grows with distance; classic -> z grows with distance. We only ever
// COMPARE, so any monotone map works.
fn distProxy(z: f32) -> f32 {
  if (u.reversedZ != 0) { return 1.0 / max(z, 1e-6); }
  return z;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dim = vec2i(textureDimensions(seedOut));
  if (gid.x >= u32(dim.x) || gid.y >= u32(dim.y)) { return; }
  let px = vec2i(gid.xy);
  var best = INVALID;
  var bestD2 = 0x7fffffff;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let q = px + vec2i(dx, dy) * u.step;
      if (q.x < 0 || q.y < 0 || q.x >= dim.x || q.y >= dim.y) { continue; }
      let cand = textureLoad(seedIn, q, 0).x;
      if (cand == INVALID) { continue; }
      // the neighbour stores its seed relative to ITSELF; rebase to us
      let off = seedOffset(cand) + (q - px);
      if (off.x < -64 || off.x > 63 || off.y < -64 || off.y > 63) { continue; }
      let d2 = off.x * off.x + off.y * off.y;
      var take = false;
      if (best == INVALID) {
        take = true;
      } else {
        // DEPTH-AWARE comparison. A seed within the occlusion reach
        // plausibly represents a continuous surface at this pixel, so
        // among within-reach seeds the NEARER surface wins outright —
        // regardless of 2D distance (a close-up surface projects its
        // points sparsely while the background behind it is dense; pure
        // 2D-nearest would make it see-through). A within-reach seed
        // also beats any beyond-reach one. Only when both are beyond
        // reach (spacing coarser than the reach, e.g. distant overview)
        // does plain 2D Voronoi apply.
        let cw = f32(d2) <= u.reach2;
        let bw = f32(bestD2) <= u.reach2;
        let lc = seedProxy(cand);
        let lb = seedProxy(best);
        let cNearer = lc < lb * (1.0 - u.tol);
        let bNearer = lb < lc * (1.0 - u.tol);
        // "Nearer wins within reach" is what stops background specks
        // showing through a close surface — but unbounded it also lets a
        // near surface DILATE the full reach past its own silhouette,
        // which is the halo around every window reveal and rock ledge.
        // Bound it: a nearer seed may only take the pixel if it is not
        // dramatically farther away in 2D than the incumbent.
        let ok2 = u.nearRatio2 <= 0.0;
        let cWins = cNearer && (ok2 || f32(d2) <= f32(bestD2) * u.nearRatio2);
        let bWins = bNearer && (ok2 || f32(bestD2) <= f32(d2) * u.nearRatio2);
        if (cw && !bw) { take = true; }
        else if (bw && !cw) { take = false; }
        else if (cw && bw && cWins) { take = true; }
        else if (cw && bw && bWins) { take = false; }
        else { take = d2 < bestD2; }
      }
      if (take) {
        bestD2 = d2;
        // keep the candidate's depth bits verbatim — only the offset changes,
        // so propagation never re-quantises
        best = packSeedQ(off.x, off.y, cand);
      }
    }
  }
  textureStore(seedOut, px, vec4u(best, 0, 0, 0));
}
