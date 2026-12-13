@group(0) @binding(0) var shade: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f }

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  var xy = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  let p = xy[vi];
  var o: VOut;
  o.pos = vec4f(p, 0.0, 1.0);
  o.uv = vec2f(p.x * 0.5 + 0.5, 1.0 - (p.y * 0.5 + 0.5));
  return o;
}

// Debug view: the fitted view-space normal (*0.5+0.5). Flat grey means
// no normal was produced there.
@fragment
fn fsNormal(i: VOut) -> @location(0) vec4f {
  let t = textureSample(shade, samp, i.uv);
  return vec4f(t.xyz, 1.0);
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
  let t = textureSample(shade, samp, i.uv);
  // alpha 0 = no geometry here. In multiply mode writing 1 is a no-op,
  // but white mode REPLACES the colour, so painting the background with
  // the default shade of 1 would turn the sky white.
  if (t.w < 0.5) { discard; }
  return vec4f(t.x, t.x, t.x, 1.0);
}
