// Auto-generated MSAA pickId resolve. sampleCount=4.
@group(0) @binding(0) var srcMS: texture_multisampled_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba32float, write>;

struct Params {
  width: u32,
  height: u32,
};
@group(0) @binding(2) var<uniform> params: Params;

const SAMPLE_COUNT: u32 = 4u;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let p = vec2<i32>(i32(gid.x), i32(gid.y));

  // Load slot-0 (the signed pickId) for every sample.
  var slot0: array<f32, 4>;
  for (var i: u32 = 0u; i < SAMPLE_COUNT; i = i + 1u) {
    slot0[i] = textureLoad(srcMS, p, i32(i)).x;
  }

  // Majority vote with first-occurrence tie-break.
  // counts[i] holds the number of later samples whose bitcast<u32>
  // matches slot0[i]; the winner has the highest count, ties broken
  // by lowest sample index.
  var counts: array<u32, 4>;
  for (var i: u32 = 0u; i < SAMPLE_COUNT; i = i + 1u) {
    counts[i] = 0u;
  }
  for (var i: u32 = 0u; i < SAMPLE_COUNT; i = i + 1u) {
    let bi = bitcast<u32>(slot0[i]);
    for (var j: u32 = i; j < SAMPLE_COUNT; j = j + 1u) {
      let bj = bitcast<u32>(slot0[j]);
      if (bi == bj) { counts[i] = counts[i] + 1u; }
    }
  }
  // Pick the sample whose value-bucket has the highest tally; on ties
  // take the lowest sample index. We only consider a sample as a
  // candidate if it is the FIRST occurrence of its value (so each
  // distinct value is voted for exactly once), which falls out
  // naturally because counts[i] for a non-first occurrence is < the
  // first occurrence's count by construction (j starts at i).
  // Actually counts[i] above counts only j>=i; the FIRST occurrence
  // therefore has the highest tally for its value. So plain argmax
  // works.
  var winner: u32 = 0u;
  var best: u32 = counts[0];
  for (var i: u32 = 1u; i < SAMPLE_COUNT; i = i + 1u) {
    if (counts[i] > best) { best = counts[i]; winner = i; }
  }

  let outv = textureLoad(srcMS, p, i32(winner));
  textureStore(dst, p, outv);
}
