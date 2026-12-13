@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let dim = textureDimensions(src);
  if (gid.x >= dim.x || gid.y >= dim.y) { return; }
  var sum = 0.0;
  var cnt = 0.0;
  for (var dy = -2; dy <= 1; dy++) {
    for (var dx = -2; dx <= 1; dx++) {
      let q = vec2i(gid.xy) + vec2i(dx, dy);
      if (q.x < 0 || q.y < 0 || q.x >= i32(dim.x) || q.y >= i32(dim.y)) { continue; }
      sum += textureLoad(src, q, 0).x;
      cnt += 1.0;
    }
  }
  let v = sum / max(1.0, cnt);
  textureStore(dst, vec2i(gid.xy), vec4f(v, v, v, 1.0));
}
