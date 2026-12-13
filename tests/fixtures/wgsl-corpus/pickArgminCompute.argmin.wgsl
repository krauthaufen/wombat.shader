// Pick argmin, a row of the disc an invocation. RMAX=127.
@group(0) @binding(0) var pickTex: texture_2d<f32>;

struct Params {
  cx: i32,        // cursor device-pixel x
  cy: i32,        // cursor device-pixel y
  width: i32,     // pick texture width
  height: i32,    // pick texture height
  radius: i32,    // search-window radius (≤ RMAX)
};
@group(0) @binding(1) var<uniform> params: Params;

// metadata[absId] = vec4(effectiveRadius, modeSign, priority, pad).
// radius<0 ⇒ invalid; priority clamped to [-8, 7], default 0.
@group(0) @binding(2) var<storage, read> metadata: array<vec4<f32>>;

// The best key of every row of the disc, written by findMin and read by
// decode. A key is two words compared in order: x = (prioritySlot << 14)
// | dist², y = discLocalIndex. Priority slot 0 is the highest priority
// (+7), 15 the lowest (-8), so the least key is the highest priority,
// then the nearest, then the least disc-local index. No atomics: every
// invocation writes its own element (this also runs on WebGL2, where
// wombat.rendering draws a compute pass with a vertex shader).
@group(0) @binding(3) var<storage, read_write> rowBest: array<vec2<u32>, 255>;

struct Result {
  found: u32,
  px: i32,
  py: i32,
  dist2: f32,
  slot0: f32,
  slot1: f32,
  slot2: f32,
  slot3: f32,
  centerSlot0: f32,
  _pad: f32,
};
@group(0) @binding(4) var<storage, read_write> result: Result;

const D2_BITS: u32 = 14u;
const NO_WINNER: u32 = 0xffffffffu;

// load slot0 at (x,y); out-of-bounds reads as 0 (= no hit).
fn loadSlot0(x: i32, y: i32) -> f32 {
  if (x < 0 || y < 0 || x >= params.width || y >= params.height) { return 0.0; }
  return textureLoad(pickTex, vec2<i32>(x, y), 0).x;
}

@compute @workgroup_size(64)
fn findMin(@builtin(global_invocation_id) gid: vec3<u32>) {
  let R: i32 = params.radius;
  let SIDE: i32 = 2 * R + 1;
  let row: i32 = i32(gid.x);
  if (row >= SIDE) { return; }
  let dy: i32 = row - R;
  var bestHi: u32 = NO_WINNER;
  var bestLo: u32 = NO_WINNER;
  for (var c: i32 = 0; c < SIDE; c = c + 1) {
    let dx: i32 = c - R;
    let d2i: i32 = dx * dx + dy * dy;
    if (d2i > R * R) { continue; }                 // reject the bounding square's corners
    let s0: f32 = loadSlot0(params.cx + dx, params.cy + dy);
    if (s0 == 0.0) { continue; }
    let absId: u32 = u32(abs(s0));
    let md: vec4<f32> = metadata[absId];
    let effR: f32 = md.x;
    if (effR < 0.0 || f32(d2i) > effR * effR) { continue; }   // snap radius (folds active/noEvents)
    let pixSign: f32 = select(1.0, -1.0, s0 < 0.0);
    if (pixSign != md.y) { continue; }                         // mode-sign gate
    let slot: u32 = u32(7 - clamp(i32(md.z), -8, 7));          // priority → key slot
    let hi: u32 = (slot << D2_BITS) | u32(d2i);
    // disc-local index is monotonic in (dy, dx) ⇒ matches a (py·W+px) tie-break.
    let lo: u32 = u32(row * SIDE + c);
    if (hi < bestHi || (hi == bestHi && lo < bestLo)) { bestHi = hi; bestLo = lo; }
  }
  rowBest[row] = vec2<u32>(bestHi, bestLo);
}

@compute @workgroup_size(1)
fn decode() {
  let R: i32 = params.radius;
  let SIDE: i32 = 2 * R + 1;
  var bestHi: u32 = NO_WINNER;
  var bestLo: u32 = NO_WINNER;
  for (var r: i32 = 0; r < SIDE; r = r + 1) {
    let k: vec2<u32> = rowBest[r];
    if (k.x < bestHi || (k.x == bestHi && k.y < bestLo)) { bestHi = k.x; bestLo = k.y; }
  }
  var res: Result;
  res.centerSlot0 = loadSlot0(params.cx, params.cy);
  if (bestHi != NO_WINNER) {
    let discIdx: i32 = i32(bestLo);
    let px: i32 = params.cx + (discIdx % SIDE) - R;
    let py: i32 = params.cy + (discIdx / SIDE) - R;
    let s: vec4<f32> = textureLoad(pickTex, vec2<i32>(clamp(px, 0, params.width - 1), clamp(py, 0, params.height - 1)), 0);
    res.found = 1u;
    res.px = px; res.py = py; res.dist2 = f32(bestHi & ((1u << D2_BITS) - 1u));
    res.slot0 = s.x; res.slot1 = s.y; res.slot2 = s.z; res.slot3 = s.w;
  }
  result = res;
}
