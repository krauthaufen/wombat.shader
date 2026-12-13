struct U {
  projInv: mat4x4f,
  radiusPx: f32,
  strength: f32,
  pickGroup: f32,   // >= 0 = shade only this group (floor of pick .w)
  _pad: f32,
  size: vec2u,
}
@group(0) @binding(0) var pick: texture_2d<f32>;
@group(0) @binding(1) var<uniform> u: U;

// Eye distance at a pixel, or 0 where this pass has no business.
fn eyeDist(pxIn: vec2i) -> f32 {
  // CLAMP to the edge rather than reporting "no geometry" outside the
  // frame, as the reference's own sampler does. Reporting empty would
  // make the one-pixel border a false discontinuity and ring the whole
  // frame edge dark.
  let px = clamp(pxIn, vec2i(0, 0), vec2i(i32(u.size.x) - 1, i32(u.size.y) - 1));
  let s = textureLoad(pick, px, 0);
  let z = s.z;
  if (z <= 0.0 || z >= 1.0) { return 0.0; }
  // Group filter, for the same reason every other screen-space pass has
  // one: the pass belongs to a DATASET, not to the frame. Unfiltered, a
  // point cloud would be darkened against the terrain behind it and
  // every silhouette would gain a black fringe that belongs to neither.
  if (u.pickGroup >= 0.0 && floor(s.w) != u.pickGroup) { return 0.0; }
  let uv = (vec2f(px) + 0.5) / vec2f(u.size);
  let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
  let v = u.projInv * ndc;
  let vp = v.xyz / v.w;
  return max(length(vp), 1e-6);
}

struct VOut { @builtin(position) pos: vec4f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -3.0), vec2f(-1.0, 1.0), vec2f(3.0, 1.0));
  var o: VOut; o.pos = vec4f(p[i], 0.0, 1.0); return o;
}

@fragment fn fs(v: VOut) -> @location(0) vec4f {
  let px = vec2i(v.pos.xy);
  let d0 = eyeDist(px);
  // White = multiply by one. A pixel this pass does not own has to come
  // through the blend unchanged, so there is no discard here: a
  // discarded fragment would leave the colour alone too, but writing
  // the identity keeps the pass uniform and the blend state honest.
  if (d0 <= 0.0) { return vec4f(1.0, 1.0, 1.0, 1.0); }

  let l0 = log(d0);
  // Eight neighbours on a SQUARE: the four axes plus the four diagonals,
  // at integer offsets. Eight, not four, because a four-tap cross misses
  // every diagonal crease.
  let o = max(1, i32(floor(u.radiusPx + 0.5)));
  var sum = 0.0;
  // A neighbour with no geometry contributes NOTHING, but it is still
  // counted in the divisor -- the denominator is a fixed 8. Dividing by
  // the number of valid neighbours instead inflates the response exactly
  // where fewest of them exist, which is at silhouettes, and paints a
  // dark fringe around every object. This is the reference's convention
  // and it is the right one.
  for (var k = 0; k < 8; k++) {
    var q = vec2i(o, 0);
    if (k == 1) { q = vec2i(-o, 0); }
    else if (k == 2) { q = vec2i(0, o); }
    else if (k == 3) { q = vec2i(0, -o); }
    else if (k == 4) { q = vec2i(o, o); }
    else if (k == 5) { q = vec2i(-o, o); }
    else if (k == 6) { q = vec2i(o, -o); }
    else if (k == 7) { q = vec2i(-o, -o); }
    let d = eyeDist(px + q);
    if (d > 0.0) { sum = sum + max(0.0, l0 - log(d)); }
  }

  // The 32 is the reference's: it puts a useful amount of relief at
  // strength 1, so the knob reads the same here as it does there.
  let shade = exp(-32.0 * u.strength * (sum / 8.0));
  return vec4f(shade, shade, shade, 1.0);
}
