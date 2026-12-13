@group(0) @binding(0) var<storage, read>       drawTable:       array<u32>;
@group(0) @binding(1) var<storage, read>       firstDrawInTile: array<u32>;
@group(0) @binding(2) var<storage, read>       sampleEmits:     array<u32>;
@group(0) @binding(3) var<storage, read>       indexStorage:    array<u32>;
@group(0) @binding(4) var<storage, read_write> outRows:         array<u32>;
@group(0) @binding(5) var<uniform>             P:               vec4<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= P.x) { return; }
  let emitIdx = sampleEmits[i];
  let _tileIdx = emitIdx >> 6u;
  var lo: u32 = firstDrawInTile[_tileIdx];
  var hi: u32 = firstDrawInTile[_tileIdx + 1u];
  loop {
    if (lo >= hi) { break; }
    let _mid = (lo + hi + 1u) >> 1u;
    if (drawTable[_mid * 5u] <= emitIdx) { lo = _mid; } else { hi = _mid - 1u; }
  }
  let _slot = lo;
  let _firstEmit  = drawTable[_slot * 5u + 0u];
  let _drawIdx    = drawTable[_slot * 5u + 1u];
  let _indexStart = drawTable[_slot * 5u + 2u];
  let _indexCount = drawTable[_slot * 5u + 3u];
  let _instCount  = drawTable[_slot * 5u + 4u];
  let _local      = emitIdx - _firstEmit;
  let _instId     = _local / _indexCount;
  let _li         = _local % _indexCount;
  var _vid: u32   = _li;
  if (_indexStart != 0xffffffffu) { _vid = indexStorage[_indexStart + _li]; }
  let base = i * 8u;
  outRows[base + 0u] = _slot;
  outRows[base + 1u] = _drawIdx;
  outRows[base + 2u] = _indexStart;
  outRows[base + 3u] = _indexCount;
  outRows[base + 4u] = _instCount;
  outRows[base + 5u] = _local;
  outRows[base + 6u] = _instId;
  outRows[base + 7u] = _vid;
}
