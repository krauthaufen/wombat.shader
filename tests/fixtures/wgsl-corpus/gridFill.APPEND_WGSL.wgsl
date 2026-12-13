struct U {
  size: vec2u, tiles: vec2u,
  tileSize: u32, capacity: u32, reversedZ: u32, _p1: u32,
}
@group(0) @binding(0) var pick: texture_2d<f32>;
@group(0) @binding(1) var colorTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> points: array<vec4<u32>>;
@group(0) @binding(4) var<uniform> u: U;
@group(0) @binding(5) var<storage, read_write> fronts: array<atomic<u32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u.size.x || gid.y >= u.size.y) { return; }
  let px = vec2i(gid.xy);
  let z = textureLoad(pick, px, 0).z;
  if (z <= 0.0 || z >= 1.0) { return; }          // no point on this pixel
  let tile = gid.xy / u.tileSize;
  let ti = tile.y * u.tiles.x + tile.x;
  // "frontness": bigger = nearer, so one atomicMax per tile gives the
  // front-most surface in it. f32 bits are monotonic for positive floats,
  // so the integer max IS the float max. Used only as a THRESHOLD — no
  // identity has to survive it.
  var fness = z;
  if (u.reversedZ == 0u) { fness = 1.0 - z; }
  atomicMax(&fronts[ti], bitcast<u32>(fness));
  let slot = atomicAdd(&counters[ti], 1u);
  // Overflow drops the point. Safe by construction: a tile only overflows
  // when it is dense, and a dense tile's pixels are already covered — the
  // fill has nothing to do there, and any retained subset still provides
  // a near candidate for a neighbouring hole.
  if (slot >= u.capacity) { return; }
  let c = textureLoad(colorTex, px, 0);
  let rgba = (u32(clamp(c.r, 0.0, 1.0) * 255.0) << 24)
           | (u32(clamp(c.g, 0.0, 1.0) * 255.0) << 16)
           | (u32(clamp(c.b, 0.0, 1.0) * 255.0) << 8)
           | 255u;
  points[ti * u.capacity + slot] = vec4u((gid.x << 16u) | gid.y, bitcast<u32>(z), rgba, 0u);
}
