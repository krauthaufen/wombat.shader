struct Record {
  firstEmit:     u32,
  drawIdx:       u32,
  indexStart:    u32,
  indexCount:    u32,
  instanceCount: u32,
};
struct Params {
  numRecords:  u32,
  strideU32:   u32,
  boundsField: u32,
  mat0:        u32,
  mat1:        u32,
  mat2:        u32,
  _pad0:       u32,
  _pad1:       u32,
};
@group(0) @binding(0) var<storage, read>       drawTable: array<Record>;
@group(0) @binding(1) var<storage, read>       headers:   array<u32>;
@group(0) @binding(2) var<storage, read>       heapF32:   array<f32>;
@group(0) @binding(3) var<storage, read_write> visible:   array<u32>;
@group(0) @binding(4) var<uniform>             params:    Params;

const NONE: u32 = 0xffffffffu;

fn xform(h: u32, field: u32, p: vec4<f32>) -> vec4<f32> {
  if (field == NONE) { return p; }
  let b = (headers[h + field] + 16u) / 4u;
  return vec4<f32>(
    dot(vec4<f32>(heapF32[b],        heapF32[b + 1u],  heapF32[b + 2u],  heapF32[b + 3u]),  p),
    dot(vec4<f32>(heapF32[b + 4u],   heapF32[b + 5u],  heapF32[b + 6u],  heapF32[b + 7u]),  p),
    dot(vec4<f32>(heapF32[b + 8u],   heapF32[b + 9u],  heapF32[b + 10u], heapF32[b + 11u]), p),
    dot(vec4<f32>(heapF32[b + 12u],  heapF32[b + 13u], heapF32[b + 14u], heapF32[b + 15u]), p));
}

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.numRecords) { return; }
  let h = drawTable[i].drawIdx * params.strideU32;
  let bref = headers[h + params.boundsField];
  if (bref == 0u) { visible[i] = 1u; return; }
  let b = (bref + 16u) / 4u;
  let lo = vec3<f32>(heapF32[b],      heapF32[b + 1u], heapF32[b + 2u]);
  let hi = vec3<f32>(heapF32[b + 3u], heapF32[b + 4u], heapF32[b + 5u]);
  // the clip planes EVERY corner is outside of
  var outside: u32 = 63u;
  for (var c: u32 = 0u; c < 8u; c = c + 1u) {
    let corner = vec4<f32>(
      select(lo.x, hi.x, (c & 1u) != 0u),
      select(lo.y, hi.y, (c & 2u) != 0u),
      select(lo.z, hi.z, (c & 4u) != 0u),
      1.0);
    let p = xform(h, params.mat2, xform(h, params.mat1, xform(h, params.mat0, corner)));
    var m: u32 = 0u;
    if (p.x < -p.w) { m = m | 1u; }
    if (p.x >  p.w) { m = m | 2u; }
    if (p.y < -p.w) { m = m | 4u; }
    if (p.y >  p.w) { m = m | 8u; }
    if (p.z <  0.0) { m = m | 16u; }
    if (p.z >  p.w) { m = m | 32u; }
    outside = outside & m;
  }
  visible[i] = select(1u, 0u, outside != 0u);
}
