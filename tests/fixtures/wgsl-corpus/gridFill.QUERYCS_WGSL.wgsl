struct U {
  size: vec2u, tiles: vec2u,
  tileSize: u32, capacity: u32, maxR2: f32, reach2: f32,
  tol: f32, reversedZ: f32, writePick: f32, supportR2: f32,
}
@group(0) @binding(0) var pick: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> counters: array<u32>;
@group(0) @binding(3) var<storage, read> points: array<vec4<u32>>;
@group(0) @binding(4) var<uniform> u: U;
@group(0) @binding(5) var filledPick: texture_storage_2d<rgba32float, write>;
// the uniform shm scan needs no front/occupancy prunes — those existed to
// cut the average work, which is not what costs here
@group(0) @binding(9) var fillTex: texture_storage_2d<rgba8unorm, write>;

const CAP: u32 = 1900u;
var<workgroup> shN: atomic<u32>;
var<workgroup> shPts: array<vec2<u32>, CAP>;
var<workgroup> shOrigin: vec2i;

fn distProxy(z: f32) -> f32 {
  if (u.reversedZ != 0.0) { return 1.0 / max(z, 1e-6); }
  return z;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3u,
        @builtin(local_invocation_index) tid: u32,
        @builtin(global_invocation_id) gid: vec3u) {
  let ts = i32(u.tileSize);
  let origin = vec2i(i32(wg.x), i32(wg.y)) * ts;
  if (tid == 0u) { atomicStore(&shN, 0u); shOrigin = origin; }
  workgroupBarrier();

  let r = i32(ceil(sqrt(u.maxR2)));
  let tmax = vec2i(i32(u.tiles.x) - 1, i32(u.tiles.y) - 1);
  let t0 = max(vec2i(0), (origin - vec2i(r)) / ts);
  let t1 = min(tmax, (origin + vec2i(ts - 1 + r)) / ts);
  let nx = u32(t1.x - t0.x + 1);
  let ny = u32(t1.y - t0.y + 1);

  // cooperative gather of the whole neighbourhood
  for (var idx = tid; idx < nx * ny; idx = idx + 64u) {
    let tx = t0.x + i32(idx % nx);
    let ty = t0.y + i32(idx / nx);
    let ti = u32(ty) * u.tiles.x + u32(tx);
    let n = min(counters[ti], u.capacity);
    for (var k = 0u; k < n; k = k + 1u) {
      let pt = points[ti * u.capacity + k];
      let dx = i32(pt.x >> 16u) - origin.x;
      let dy = i32(pt.x & 0xffffu) - origin.y;
      if (dx < -128 || dx > 127 || dy < -128 || dy > 127) { continue; }
      let slot = atomicAdd(&shN, 1u);
      if (slot >= CAP) { continue; }
      let z16 = u32(clamp(bitcast<f32>(pt.y), 0.0, 1.0) * 65535.0);
      shPts[slot] = vec2u(
        (u32(dx + 128) << 24u) | (u32(dy + 128) << 16u) | z16,
        pt.z);
    }
  }
  workgroupBarrier();

  let total = atomicLoad(&shN);
  let n = min(total, CAP);

  let px = vec2i(gid.xy);
  if (px.x >= i32(u.size.x) || px.y >= i32(u.size.y)) { return; }
  let own = textureLoad(pick, px, 0);
  let ownValid = own.z > 0.0 && own.z < 1.0;

  var bestD2 = 1e30;
  var bestZ = 0.0;
  var bestC = 0u;
  var found = false;
  var bestNear = false;
  // Angular support: which 45deg sectors around this pixel actually have
  // a point in them. Filling is INTERPOLATION when the neighbours span
  // more than half the circle, and EXTRAPOLATION when they all sit on one
  // side — the latter is what lets an isolated point bloom into a disc.
  var sectors: u32 = 0u;

  // uniform scan: identical trip count for every thread in the workgroup
  for (var k = 0u; k < n; k = k + 1u) {
    let rec = shPts[k];
    let dx = f32(i32((rec.x >> 24u) & 0xffu) - 128 + shOrigin.x - px.x);
    let dy = f32(i32((rec.x >> 16u) & 0xffu) - 128 + shOrigin.y - px.y);
    let d2 = dx * dx + dy * dy;
    if (d2 > u.maxR2) { continue; }
    let cz = f32(rec.x & 0xffffu) / 65535.0;
    let cw = d2 <= u.reach2;
    var take = false;
    if (!found) {
      take = true;
    } else {
      let lc = distProxy(cz);
      let lb = distProxy(bestZ);
      let cNearer = lc < lb * (1.0 - u.tol);
      let bNearer = lb < lc * (1.0 - u.tol);
      if (cw && !bestNear) { take = true; }
      else if (bestNear && !cw) { take = false; }
      else if (cw && bestNear && cNearer) { take = true; }
      else if (cw && bestNear && bNearer) { take = false; }
      else { take = d2 < bestD2; }
    }
    if (take) { bestD2 = d2; bestZ = cz; bestC = rec.y; found = true; bestNear = cw; }
    if (u.supportR2 > 0.0 && d2 <= u.supportR2 && d2 > 0.25) {
      var ang = atan2(dy, dx);
      if (ang < 0.0) { ang = ang + 6.28318531; }
      sectors = sectors | (1u << (u32(ang * 1.27323954) & 7u));
    }
  }

  // all sectors inside SOME 180deg window -> the pixel is off the edge of
  // the point set, not inside it
  var supported = true;
  if (u.supportR2 > 0.0) {
    supported = sectors != 0u;
    for (var r = 0u; r < 8u; r = r + 1u) {
      let w = ((0xFu << r) | (0xFu >> (8u - r))) & 0xFFu;
      if ((sectors & ~w & 0xFFu) == 0u) { supported = false; }
    }
  }

  var outPick = own;
  var col = vec4f(0.0);
  if (found) {
    // NB: for a background pixel own.z is 0, so distProxy(own.z) is huge
    // and seedNearer is trivially true — the support test has to gate the
    // whole decision, not just the hole branch, or it never applies.
    let seedNearer = distProxy(bestZ) < distProxy(own.z) * (1.0 - u.tol);
    if ((!ownValid || seedNearer) && supported) {
      col = vec4f(
        f32((bestC >> 24u) & 0xffu) / 255.0,
        f32((bestC >> 16u) & 0xffu) / 255.0,
        f32((bestC >> 8u) & 0xffu) / 255.0,
        1.0);
      outPick = vec4f(own.x, own.y, bestZ, own.w);
    }
  }
  if (u.writePick != 0.0) { textureStore(filledPick, px, outPick); }
  textureStore(fillTex, px, col);   // alpha 0 == leave the canvas alone
}
