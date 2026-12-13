struct PartitionInputs {
  numRecords:   u32,
  slotCount:    u32,
  _pad0:        u32,
  _pad1:        u32,
};
@group(0) @binding(0) var<uniform>            uIn:           PartitionInputs;
@group(0) @binding(1) var<storage, read>      slot:          array<u32>;
@group(0) @binding(2) var<storage, read>      emitCount:     array<u32>;
@group(0) @binding(3) var<storage, read_write> slotCounts:    array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> slotTotalEmit: array<atomic<u32>>;

@compute @workgroup_size(64)
fn histogram(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= uIn.numRecords) { return; }
  let s = slot[i];
  atomicAdd(&slotCounts[s], 1u);
  atomicAdd(&slotTotalEmit[s], emitCount[i]);
}
