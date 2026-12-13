@group(0) @binding(0) var src: texture_2d<f32>;
struct VOut { @builtin(position) pos: vec4f }
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  var xy = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: VOut; o.pos = vec4f(xy[vi], 0.0, 1.0); return o;
}
@fragment
fn fs(i: VOut) -> @location(0) vec4f {
  let c = textureLoad(src, vec2i(i.pos.xy), 0);
  if (c.a < 0.5) { discard; }
  return vec4f(c.rgb, 1.0);
}
