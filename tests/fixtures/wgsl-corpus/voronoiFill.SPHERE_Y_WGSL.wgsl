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

@group(0) @binding(3) var slotA: texture_2d<f32>;
@group(0) @binding(4) var slotB: texture_2d<f32>;
@group(0) @binding(5) var outPick: texture_storage_2d<rgba32float, write>;
@fragment fn fs(v: VOutS) -> @location(0) vec4f {
  let px = vec2i(v.pos.xy);
  let r = i32(u.radius);
  var bestZ = -1.0;
  var col = vec3f(0.0);
  for (var dy = -r; dy <= r; dy++) {
    let q = vec2i(px.x, px.y + dy);
    if (q.y < 0 || q.y >= i32(u.sizeY)) { continue; }
    for (var s = 0; s < 2; s++) {
      let rec = select(textureLoad(slotB, q, 0), textureLoad(slotA, q, 0), s == 0);
      let z = rec.x;
      if (z <= 0.0) { continue; }
      let dxp = ((f32(px.x) + 0.5) - rec.y) / u.radius;
      let dyp = ((f32(px.y) + 0.5) - rec.z) / u.radius;
      let d2 = dxp * dxp + dyp * dyp;
      if (d2 > 1.0) { continue; }
      let sd = z + ndcRadius(z) * sqrt(1.0 - d2);
      if (sd > bestZ) { bestZ = sd; col = unpackCol(rec.w); }
    }
  }
  // Composite against what the scene already drew. The JFA path has
  // always done this (it only overwrites a rendered pixel when the seed
  // is distinctly nearer); the sphere path never did, because with a
  // frame that is only a point cloud there is nothing else to be behind.
  // Put a wireframe or a mesh in the same scene and a sphere thrown by a
  // point BEHIND it painted straight over it.
  //
  // Reversed-Z: nearer is greater, and sd is built as z + ndcRadius(z),
  // so the comparison is in the same space as the pick's own depth.
  let own = textureLoad(pickTex, px, 0);
  let ownValid = own.z > 0.0 && own.z < 1.0;
  // Preserve the scene's pick where no sphere wins, rather than zeroing
  // it: downstream passes read this as the frame's G-buffer, and a zero
  // would tell them the basemap has no geometry at all.
  // Alpha 0 = leave the colour as the scene drew it. Never discard
  // here: this invocation still has to write the filled pick, and a
  // discarded fragment performs no stores.
  if (bestZ <= 0.0) { textureStore(outPick, px, own); return vec4f(0.0); }
  if (ownValid && own.z >= bestZ) { textureStore(outPick, px, own); return vec4f(0.0); }
  // Carry the GROUP through. Every candidate in the slots passed the X
  // pass's group filter, so the winning sphere's group is u.pickGroup by
  // construction. Writing 0 here instead told every downstream
  // group-filtered pass (EDL, AO, the plane fit) that the filled pixels
  // belong to group 0, and each of them then rejected the whole cloud
  // and did nothing at all. The pick is this frame's G-buffer: a pass
  // that rewrites it owes its readers the tag they filter on.
  // pickGroup < 0 means "no filter", where any value does; keep it 0.
  textureStore(outPick, px, vec4f(0.0, 0.0, bestZ, max(0.0, u.pickGroup)));
  return vec4f(col, 1.0);
}
