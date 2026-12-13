struct U {
  size: vec2u, tiles: vec2u,
  tileSize: u32, capacity: u32, maxR2: f32, reach2: f32,
  tol: f32, reversedZ: f32, writePick: f32, _p0: f32,
}
// colour comes packed out of the point buffer, so no colour texture here
@group(0) @binding(0) var pick: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> counters: array<u32>;
@group(0) @binding(3) var<storage, read> points: array<vec4<u32>>;
@group(0) @binding(4) var<uniform> u: U;
@group(0) @binding(5) var filledPick: texture_storage_2d<rgba32float, write>;
@group(0) @binding(6) var<storage, read> fronts: array<u32>;
@group(0) @binding(7) var<storage, read> dilated: array<u32>;
@group(0) @binding(8) var<storage, read> dilatedFar: array<u32>;

fn distProxy(z: f32) -> f32 {
  if (u.reversedZ != 0.0) { return 1.0 / max(z, 1e-6); }
  return z;
}

struct VOut { @builtin(position) pos: vec4f }

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  var xy = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: VOut;
  o.pos = vec4f(xy[vi], 0.0, 1.0);
  return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
  let px = vec2i(i.pos.xy);
  let own = textureLoad(pick, px, 0);
  let ownValid = own.z > 0.0 && own.z < 1.0;

  let ts = i32(u.tileSize);
  let tmax = vec2i(i32(u.tiles.x) - 1, i32(u.tiles.y) - 1);
  let reach = i32(ceil(sqrt(u.reach2)));

  // --- prune 1: is this pixel already ON the front surface? -------------
  // Nothing within reach can be distinctly nearer than the front-most
  // surface around us, and our own point sits at distance 0, so it wins
  // every same-depth tie. Reading ~25 tile fronts settles that without
  // touching a single point. Conservative (the tile range is a superset
  // of the reach disc), so a miss just falls through to the full scan.
  let r0 = max(vec2i(0), (px - vec2i(reach)) / ts);
  let r1 = min(tmax, (px + vec2i(reach)) / ts);
  let myTile = (px / ts);
  let mti = u32(myTile.y) * u.tiles.x + u32(myTile.x);

  // --- prune 0: is there ANY point within the search radius? ------------
  // Background pixels dominate a sparse view, and without this each one
  // walks every tile in the radius (~49) only to find nothing. One read
  // of the radius-dilated occupancy settles it.
  if (dilatedFar[mti] == 0u) {
    if (u.writePick != 0.0) { textureStore(filledPick, px, own); }
    discard;
  }
  let frontness = bitcast<f32>(dilated[mti]);
  var ownF = own.z;
  if (u.reversedZ == 0.0) { ownF = 1.0 - own.z; }
  if (ownValid && ownF >= frontness * (1.0 - u.tol)) {
    if (u.writePick != 0.0) { textureStore(filledPick, px, own); }
    discard;
  }

  var bestD2 = 1e30;
  var bestZ = 0.0;
  var bestC = 0u;
  var found = false;

  // nothing within reach at all -> skip straight to the outer ring
  let anyNear = dilated[mti] != 0u;
  // --- prune 2: scan the REACH disc first -------------------------------
  // A beyond-reach candidate can never beat a within-reach one (the
  // comparator returns "keep best" for that case), so if anything is
  // found here the outer ring cannot change the answer and is skipped.
  for (var ty = r0.y; ty <= r1.y && anyNear; ty = ty + 1) {
    for (var tx = r0.x; tx <= r1.x; tx = tx + 1) {
      let ti = u32(ty) * u.tiles.x + u32(tx);
      if (counters[ti] == 0u) { continue; }
      // --- prune 3: whole-tile depth reject ----------------------------
      // once we hold a within-reach best, a tile whose FRONT surface is
      // distinctly behind it cannot contain a winner: no point of it can
      // be depth-nearer, nor tie on depth and win on distance.
      if (found) {
        let tf = bitcast<f32>(fronts[ti]);
        var bf = bestZ;
        if (u.reversedZ == 0.0) { bf = 1.0 - bestZ; }
        if (tf < bf * (1.0 - u.tol)) { continue; }
      }
      let n = min(counters[ti], u.capacity);
      for (var k = 0u; k < n; k = k + 1u) {
        let pt = points[ti * u.capacity + k];
        let dx = f32(i32(pt.x >> 16u) - px.x);
        let dy = f32(i32(pt.x & 0xffffu) - px.y);
        let d2 = dx * dx + dy * dy;
        if (d2 > u.reach2) { continue; }
        let cz = bitcast<f32>(pt.y);
        var take = false;
        if (!found) {
          take = true;
        } else {
          // both candidates are within reach here, so the comparator
          // reduces to: nearer depth wins, else nearer in 2D
          let lc = distProxy(cz);
          let lb = distProxy(bestZ);
          if (lc < lb * (1.0 - u.tol)) { take = true; }
          else if (lb < lc * (1.0 - u.tol)) { take = false; }
          else { take = d2 < bestD2; }
        }
        if (take) { bestD2 = d2; bestZ = cz; bestC = pt.z; found = true; }
      }
    }
  }

  // --- outer ring: only reached when nothing is within reach ------------
  if (!found) {
    let r = i32(ceil(sqrt(u.maxR2)));
    let t0 = max(vec2i(0), (px - vec2i(r)) / ts);
    let t1 = min(tmax, (px + vec2i(r)) / ts);
    for (var ty = t0.y; ty <= t1.y; ty = ty + 1) {
      for (var tx = t0.x; tx <= t1.x; tx = tx + 1) {
        let ti = u32(ty) * u.tiles.x + u32(tx);
        let n = min(counters[ti], u.capacity);
        for (var k = 0u; k < n; k = k + 1u) {
          let pt = points[ti * u.capacity + k];
          let dx = f32(i32(pt.x >> 16u) - px.x);
          let dy = f32(i32(pt.x & 0xffffu) - px.y);
          let d2 = dx * dx + dy * dy;
          if (d2 > u.maxR2) { continue; }
          // beyond reach on both sides -> plain 2D nearest
          if (!found || d2 < bestD2) {
            bestD2 = d2; bestZ = bitcast<f32>(pt.y); bestC = pt.z; found = true;
          }
        }
      }
    }
  }

  var outPick = own;
  var color = vec4f(0.0);
  var fill = false;
  if (found) {
    // same resolve rule: fill holes, and overwrite rendered points that
    // sit distinctly BEHIND the winning surface (hidden-point removal)
    let seedNearer = distProxy(bestZ) < distProxy(own.z) * (1.0 - u.tol);
    if (!ownValid || seedNearer) {
      color = vec4f(
        f32((bestC >> 24u) & 0xffu) / 255.0,
        f32((bestC >> 16u) & 0xffu) / 255.0,
        f32((bestC >> 8u) & 0xffu) / 255.0,
        1.0);
      outPick = vec4f(own.x, own.y, bestZ, own.w);
      fill = true;
    }
  }
  if (u.writePick != 0.0) { textureStore(filledPick, px, outPick); }
  if (!fill) { discard; }
  return vec4f(color.rgb, 1.0);
}
