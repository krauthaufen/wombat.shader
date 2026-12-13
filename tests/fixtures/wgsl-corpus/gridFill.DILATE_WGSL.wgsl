struct U { tiles: vec2u, radius: u32, _p: u32 }
@group(0) @binding(0) var<storage, read> fronts: array<u32>;
@group(0) @binding(1) var<storage, read_write> dilated: array<u32>;
@group(0) @binding(2) var<uniform> u: U;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let n = u.tiles.x * u.tiles.y;
  if (gid.x >= n) { return; }
  let tx = i32(gid.x % u.tiles.x);
  let ty = i32(gid.x / u.tiles.x);
  let r = i32(u.radius);
  var m = 0u;
  for (var y = max(0, ty - r); y <= min(i32(u.tiles.y) - 1, ty + r); y = y + 1) {
    for (var x = max(0, tx - r); x <= min(i32(u.tiles.x) - 1, tx + r); x = x + 1) {
      m = max(m, fronts[u32(y) * u.tiles.x + u32(x)]);
    }
  }
  dilated[gid.x] = m;
}
