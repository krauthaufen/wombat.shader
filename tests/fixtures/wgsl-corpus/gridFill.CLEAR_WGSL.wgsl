@group(0) @binding(0) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> fronts: array<atomic<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= arrayLength(&counters)) { return; }
  atomicStore(&counters[gid.x], 0u);
  atomicStore(&fronts[gid.x], 0u);
}
