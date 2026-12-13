struct Params {
  buf_stride_u32:    u32,
  _pad0:             u32,
  src_origin_in_buf: vec2<u32>,
  src_size:          vec2<u32>,
  dst_origin_in_buf: vec2<u32>,
  dst_size:          vec2<u32>,
}

@group(0) @binding(0) var<storage, read_write> buf: array<u32>;
@group(0) @binding(1) var<uniform> P: Params;
// Optional mip-0 source — bound only by the interiorFromTexture
// entry point (the staging-texture upload path). The buffer-only
// entry points (interior, gutter) don't reference it, so their
// pipeline layouts omit it.
@group(0) @binding(2) var srcTex: texture_2d<f32>;

fn loadRgba(x: u32, y: u32) -> vec4<f32> {
  let idx = y * P.buf_stride_u32 + x;
  return unpack4x8unorm(buf[idx]);
}

fn storeRgba(x: u32, y: u32, v: vec4<f32>) {
  let idx = y * P.buf_stride_u32 + x;
  buf[idx] = pack4x8unorm(v);
}

// Copy the staging texture's pixels into the buffer at mip-0's
// interior offset (dst_origin_in_buf). src_size = staging size.
// Used by the external-source upload path so the source decode
// happens GPU-side (copyExternalImageToTexture -> staging) instead
// of via a main-thread canvas-2d getImageData round-trip.
@compute @workgroup_size(8, 8, 1)
fn interiorFromTexture(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= P.src_size.x || gid.y >= P.src_size.y) { return; }
  let v = textureLoad(srcTex, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
  storeRgba(P.dst_origin_in_buf.x + gid.x, P.dst_origin_in_buf.y + gid.y, v);
}

@compute @workgroup_size(8, 8, 1)
fn interior(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= P.dst_size.x || gid.y >= P.dst_size.y) { return; }
  let sx0 = P.src_origin_in_buf.x + gid.x * 2u;
  let sy0 = P.src_origin_in_buf.y + gid.y * 2u;
  let sxMax = P.src_origin_in_buf.x + P.src_size.x - 1u;
  let syMax = P.src_origin_in_buf.y + P.src_size.y - 1u;
  let sx1 = min(sx0 + 1u, sxMax);
  let sy1 = min(sy0 + 1u, syMax);
  let a = loadRgba(sx0, sy0);
  let b = loadRgba(sx1, sy0);
  let c = loadRgba(sx0, sy1);
  let d = loadRgba(sx1, sy1);
  let avg = (a + b + c + d) * 0.25;
  storeRgba(P.dst_origin_in_buf.x + gid.x, P.dst_origin_in_buf.y + gid.y, avg);
}

@compute @workgroup_size(8, 8, 1)
fn gutter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let totW = P.dst_size.x + 4u;
  let totH = P.dst_size.y + 4u;
  if (gid.x >= totW || gid.y >= totH) { return; }
  let dx = i32(gid.x) - 2;
  let dy = i32(gid.y) - 2;
  let dw = i32(P.dst_size.x);
  let dh = i32(P.dst_size.y);
  if (dx >= 0 && dx < dw && dy >= 0 && dy < dh) { return; }
  var sx: i32;
  var sy: i32;
       if (dx == -2)     { sx = dw - 1; }
  else if (dx == -1)     { sx = 0; }
  else if (dx == dw)     { sx = dw - 1; }
  else if (dx == dw + 1) { sx = 0; }
  else                   { sx = dx; }
       if (dy == -2)     { sy = dh - 1; }
  else if (dy == -1)     { sy = 0; }
  else if (dy == dh)     { sy = dh - 1; }
  else if (dy == dh + 1) { sy = 0; }
  else                   { sy = dy; }
  let v = loadRgba(u32(i32(P.dst_origin_in_buf.x) + sx),
                   u32(i32(P.dst_origin_in_buf.y) + sy));
  storeRgba(u32(i32(P.dst_origin_in_buf.x) + dx),
            u32(i32(P.dst_origin_in_buf.y) + dy),
            v);
}
