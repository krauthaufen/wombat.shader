struct SU { projInv: mat4x4f, sizeX: f32, sizeY: f32, radius: f32,
            nearPlane: f32, reversedZ: f32, pickGroup: f32, _p1: f32, _p2: f32 }
@group(0) @binding(0) var pickTex: texture_2d<f32>;
@group(0) @binding(1) var colTex: texture_2d<f32>;
@group(0) @binding(2) var<uniform> u: SU;
// Each point's exact sub-pixel centre, as an OFFSET from its texel
// centre BIASED INTO [0,1] (0.5 = no offset), with .z > 0 marking "this
// texel holds a point".
//
// Biased and 8-bit because the attachment has to be CHEAP. A render
// target's colour attachments share a 32-byte-per-sample budget, and
// this one sits beside an rgba8unorm colour and an rgba32float pick: at
// rgba32float it pushed the total to 40 and every submit on the target
// was rejected. 8 bits over a one-pixel range is 1/255 px of
// resolution, two orders of magnitude finer than the half-pixel error
// it exists to remove.
//
// A 1px rasterisation snaps every point to the pixel grid, so without
// this the splat's disc and its sphere depth are quantised by up to half
// a pixel -- at r = 3 that is 17% of the radius, and the error is
// spatially correlated, which is what reads as grain rather than noise.
// The original Blazor renderer carries the same quantity as its own
// Center target.
//
// When the attachment is absent the host binds a 1x1 zero texture and
// every lookup falls back to the texel centre, which is exactly the old
// behaviour.
@group(0) @binding(6) var ctrTex: texture_2d<f32>;
// The point's centre in pixel coordinates.
fn centreAt(q: vec2i) -> vec2f {
  let c = textureLoad(ctrTex, q, 0);
  let base = vec2f(q) + vec2f(0.5, 0.5);
  if (c.z <= 0.0) { return base; }
  return base + (c.xy - vec2f(0.5, 0.5));
}

// The sphere's radius as an NDC-DEPTH delta at this pixel's depth. NOT a
// constant: reversed-Z is ndc = near / -z, so the same world radius maps
// to wildly different ndc deltas near and far.
fn ndcRadius(z: f32) -> f32 {
  if (z <= 0.0) { return 0.0; }
  let zv = u.nearPlane / z;                       // view distance
  let p11 = 1.0 / max(abs(u.projInv[1][1]), 1e-9);
  let rw = u.radius * 2.0 * zv / (p11 * u.sizeY); // world radius of r px
  let zf = max(zv - rw, 1e-4);                    // sphere front
  return u.nearPlane / zf - z;
}
fn packCol(c: vec4f) -> f32 {
  let r = u32(clamp(c.x, 0.0, 1.0) * 255.0);
  let g = u32(clamp(c.y, 0.0, 1.0) * 255.0);
  let b = u32(clamp(c.z, 0.0, 1.0) * 255.0);
  return bitcast<f32>(r | (g << 8u) | (b << 16u) | 0xff000000u);
}
fn unpackCol(f: f32) -> vec3f {
  let v = bitcast<u32>(f);
  return vec3f(f32(v & 0xffu), f32((v >> 8u) & 0xffu), f32((v >> 16u) & 0xffu)) / 255.0;
}
struct VOutS { @builtin(position) pos: vec4f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOutS {
  var p = array<vec2f, 3>(vec2f(-1.0, -3.0), vec2f(-1.0, 1.0), vec2f(3.0, 1.0));
  var o: VOutS; o.pos = vec4f(p[i], 0.0, 1.0); return o;
}

struct XOut { @location(0) a: vec4f, @location(1) b: vec4f }
@fragment fn fs(v: VOutS) -> XOut {
  let px = vec2i(v.pos.xy);
  let r = i32(u.radius);
  var bestZ = -1.0; var secZ = -1.0;
  var A = vec4f(0.0); var B = vec4f(0.0);
  for (var dx = -r; dx <= r; dx++) {
    let q = vec2i(px.x + dx, px.y);
    if (q.x < 0 || q.x >= i32(u.sizeX)) { continue; }
    let sq = textureLoad(pickTex, q, 0);
    let z = sq.z;
    if (z <= 0.0) { continue; }
    // Same group filter as the JFA seed pass: a sphere splat must only
    // be thrown by the dataset that asked for one, or the basemap and
    // the wireframe grow spheres of their own.
    if (u.pickGroup >= 0.0 && floor(sq.w) != u.pickGroup) { continue; }
    let ctr = centreAt(q);
    let d = (ctr.x - (f32(px.x) + 0.5)) / u.radius;
    if (abs(d) > 1.0) { continue; }
    // depth of this sphere AT THIS PIXEL (dy = 0 here) -- the ranking
    // proxy; the true winner is only known once dy is known.
    let sd = z + ndcRadius(z) * sqrt(max(0.0, 1.0 - d * d));
    let rec = vec4f(z, ctr.x, ctr.y, packCol(textureLoad(colTex, q, 0)));
    if (sd > bestZ) { secZ = bestZ; B = A; bestZ = sd; A = rec; }
    else if (sd > secZ) { secZ = sd; B = rec; }
  }
  var o: XOut; o.a = A; o.b = B; return o;
}
