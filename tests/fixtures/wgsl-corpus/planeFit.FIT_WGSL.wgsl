struct U {
  projInv: mat4x4f,
  radiusPx: f32,
  tolerance: f32,   // view-space gate, relative to |z|
  ambient: f32,     // shade floor
  strength: f32,    // 0..1 blend between flat and fitted shading
  aoRadius: f32,    // world-space AO radius (0 = AO off)
  aoIntensity: f32,
  projM11: f32,
  frame: f32,       // varies the sample rotation per frame
  temporal: f32,    // history blend weight, 0 = off
  tempTol: f32,
  denoise: f32,     // bilateral radius in px, 0 = off
  pickGroup: f32,   // >= 0 = shade only this group (floor of pick .w)
  size: vec2u,       // pick texture (device px)
  shadeSize: vec2u,  // output texture (may be scaled down)
}
@group(0) @binding(0) var pick: texture_2d<f32>;
@group(0) @binding(1) var outShade: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var histShade: texture_2d<f32>;
@group(0) @binding(4) var histDepth: texture_2d<f32>;
@group(0) @binding(5) var outDepth: texture_storage_2d<r32float, write>;
@group(0) @binding(6) var outNrm: texture_storage_2d<rgba8unorm, write>;
// The fitted surface's own view-space z along this pixel's ray, or 0
// where no plane was fitted. See the write-back pass.
@group(0) @binding(7) var outPlaneZ: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> u: U;

fn viewPosAt(px: vec2i) -> vec4f {
  let s = textureLoad(pick, px, 0);
  let z = s.z;
  if (z <= 0.0 || z >= 1.0) { return vec4f(0.0); }
  // Group filter. A screen-space pass belongs to a DATASET, not to the
  // frame: run unfiltered over a scene holding several and it fits a
  // plane across depths from different surfaces, seeds a fill from a
  // mesh edge, or occludes one dataset with another's geometry.
  //
  // The G-buffer already carries a per-fragment value the scene chooses
  // - PickPartIndex in .w - so a dataset tags its fragments with a
  // group number through a uniform and each pass is given the number it
  // owns. Cheaper than rendering the groups to separate targets: one
  // scene pass, no extra attachments, no compositing, and two datasets
  // can run the SAME effect with different settings by running the pass
  // twice with different group numbers.
  //
  // The integer part is the group; the fraction is left for the scene
  // to use (spacingScale reads .w as a world-space spacing, so a
  // scene wanting both packs group + spacing with spacing < 1).
  if (u.pickGroup >= 0.0 && floor(s.w) != u.pickGroup) { return vec4f(0.0); }
  let uv = (vec2f(px) + 0.5) / vec2f(u.size);
  let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
  let v = u.projInv * ndc;
  return vec4f(v.xyz / v.w, 1.0);
}

// 24-sample Vogel disk (unit radius).
const N = 24u;
fn diskOffset(i: u32) -> vec2f {
  let r = sqrt((f32(i) + 0.5) / f32(N));
  let a = f32(i) * 2.3999632; // golden angle
  return vec2f(cos(a), sin(a)) * r;
}

// Smallest eigenvector of a symmetric 3x3 matrix (Smith's trig method
// for the eigenvalue, then row-cross for the vector).
fn smallestEigenvector(a: mat3x3f) -> vec3f {
  let p1 = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
  if (p1 < 1e-12) {
    // diagonal: pick the axis of the smallest diagonal entry
    var mn = a[0][0]; var idx = 0;
    if (a[1][1] < mn) { mn = a[1][1]; idx = 1; }
    if (a[2][2] < mn) { idx = 2; }
    if (idx == 0) { return vec3f(1.0, 0.0, 0.0); }
    if (idx == 1) { return vec3f(0.0, 1.0, 0.0); }
    return vec3f(0.0, 0.0, 1.0);
  }
  let q = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
  let d0 = a[0][0] - q; let d1 = a[1][1] - q; let d2 = a[2][2] - q;
  let p2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * p1;
  let p = sqrt(p2 / 6.0);
  let bm = (1.0 / p) * mat3x3f(
    vec3f(d0, a[0][1], a[0][2]),
    vec3f(a[0][1], d1, a[1][2]),
    vec3f(a[0][2], a[1][2], d2));
  let detB = bm[0][0] * (bm[1][1] * bm[2][2] - bm[1][2] * bm[2][1])
           - bm[0][1] * (bm[1][0] * bm[2][2] - bm[1][2] * bm[2][0])
           + bm[0][2] * (bm[1][0] * bm[2][1] - bm[1][1] * bm[2][0]);
  let r = clamp(detB / 2.0, -1.0, 1.0);
  let phi = acos(r) / 3.0;
  let eig1 = q + 2.0 * p * cos(phi);                       // largest
  let eig3 = q + 2.0 * p * cos(phi + 2.0943951);           // smallest
  let eig2 = 3.0 * q - eig1 - eig3;
  // eigenvector for eig3: cross of two independent rows of (A - eig3*I)
  let m0 = vec3f(a[0][0] - eig3, a[0][1], a[0][2]);
  let m1 = vec3f(a[0][1], a[1][1] - eig3, a[1][2]);
  let m2 = vec3f(a[0][2], a[1][2], a[2][2] - eig3);
  var v = cross(m0, m1);
  var l = dot(v, v);
  let v2 = cross(m0, m2);
  let l2 = dot(v2, v2);
  if (l2 > l) { v = v2; l = l2; }
  let v3 = cross(m1, m2);
  let l3 = dot(v3, v3);
  if (l3 > l) { v = v3; l = l3; }
  if (l < 1e-16) { return vec3f(0.0, 0.0, 1.0); }
  return normalize(v);
}

// Walk outward for a valid neighbour rather than giving up at one step.
// The depth buffer is stippled where the scan is anisotropic, so a pixel
// can sit ON a scan line with nothing sampled between lines at exactly
// +-sp — all four neighbours empty, the prior falls back to
// fronto-parallel, and the pixel renders (0,0,1) blue despite having
// perfectly good depth itself.
fn probeDir(px: vec2i, dir: vec2i, sp: i32) -> vec4f {
  for (var k = 1; k <= 4; k++) {
    let v = viewPosAt(px + dir * (sp * k));
    if (v.w != 0.0) { return v; }
  }
  return vec4f(0.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u.shadeSize.x || gid.y >= u.shadeSize.y) { return; }
  let opx = vec2i(gid.xy);
  // map shade pixel -> pick pixel (identity at scale 1)
  let sc = vec2f(u.size) / vec2f(u.shadeSize);
  let px = vec2i((vec2f(gid.xy) + 0.5) * sc);
  let p = viewPosAt(px);
  if (p.w == 0.0) {
    textureStore(outNrm, opx, vec4f(0.5, 0.5, 0.5, 0.0));
    textureStore(outDepth, opx, vec4f(0.0));
    textureStore(outShade, opx, vec4f(1.0, 1.0, 1.0, 0.0));
    return;
  }

  let tol = max(0.05, u.tolerance * abs(p.z));

  // PRIOR: a cheap 4-neighbour cross product, used only to gate the disk
  // below (the original viewer's sampleSimpleNormal).
  let sp = max(1, i32(round(u.radiusPx / 4.0)));
  // Walk outward for a valid neighbour rather than giving up at one step.
  // The depth buffer is stippled where the scan is anisotropic, so a
  // pixel can sit ON a scan line with nothing sampled between lines at
  // exactly +-sp — all four neighbours empty, prior falls back to
  // fronto-parallel, and that pixel renders (0,0,1) blue despite having
  // perfectly good depth itself.
  let vpx  = probeDir(px, vec2i( 1, 0), sp);
  let vpnx = probeDir(px, vec2i(-1, 0), sp);
  let vpy  = probeDir(px, vec2i(0,  1), sp);
  let vpny = probeDir(px, vec2i(0, -1), sp);
  // Pick the CLOSER side per axis; never threshold on depth difference.
  //
  // The old gate (abs(dz) <= tol) was meant to reject silhouettes but
  // actually measures SLOPE, and slope is unbounded on a receding plane.
  // Concretely: at |z| ~ 10m the budget is 0.1m and a pixel spans ~5mm of
  // world, so an 80 deg oblique surface steps ~55mm (passes) but an 88
  // deg one steps ~270mm (rejected). The far end of a ceiling is exactly
  // where obliquity approaches 90, so every neighbour there was rejected
  // and the prior fell back to fronto-parallel — the (0,0,1) blue. Any
  // fixed threshold just moves that failure further out.
  //
  // Choosing the nearer-in-depth neighbour on each axis needs no
  // threshold: on a smooth surface both sides are equivalent, and at a
  // silhouette the crossing side is far away so the other one wins by
  // construction. Steep-but-continuous surfaces are then fine at any
  // obliquity, which is what the ceiling needs.
  let BIG = 3.0e38;
  let dpx  = select(BIG, abs(vpx.z  - p.z), vpx.w  != 0.0);
  let dnx  = select(BIG, abs(vpnx.z - p.z), vpnx.w != 0.0);
  let dpy  = select(BIG, abs(vpy.z  - p.z), vpy.w  != 0.0);
  let dny  = select(BIG, abs(vpny.z - p.z), vpny.w != 0.0);
  var g = vec3f(0.0);
  if (min(dpx, dnx) < BIG && min(dpy, dny) < BIG) {
    let ex = select(p.xyz - vpnx.xyz, vpx.xyz - p.xyz, dpx <= dnx);
    let ey = select(p.xyz - vpny.xyz, vpy.xyz - p.xyz, dpy <= dny);
    g = cross(ex, ey);
  }
  var prior = normalize(-p.xyz);            // fronto-parallel fallback
  if (length(g) > 1e-12) { prior = normalize(g); }
  if (dot(prior, -p.xyz) < 0.0) { prior = -prior; }
  let plane = vec4f(prior, -dot(prior, p.xyz));
  // Gate the disk by distance to THAT PLANE, not by depth difference.
  // A depth gate rejects legitimate neighbours on any SLANTED surface --
  // they are far in z precisely because the surface is tilted -- so the
  // fit was left with a handful of points and went noisy exactly where
  // surfaces are oblique. Plane distance keeps a tilted surface whole and
  // still rejects genuine outliers.
  let planeTol = max(0.03, u.tolerance * abs(p.z) * 1.5);

  // gather neighbourhood
  var sum = p.xyz;
  var cnt = 1.0;
  var pts: array<vec3f, 24>;
  var np = 0u;
  // Rotate the sample disk per pixel. A FIXED pattern (the AO loop below
  // already jitters its ring, this one did not) turns the flat-per-cell
  // staircase in the filled depth into coherent directional error --
  // visible as diagonal banding across flat surfaces. Decorrelating it
  // turns that structure into noise, which reads far better and averages
  // out over neighbouring pixels.
  // Per-PIXEL rotation only — deliberately NOT per frame. Varying it per
  // frame existed to give temporal accumulation something to average;
  // with accumulation gone it would just make the fit flicker, so the
  // same camera pose must always produce the same image.
  let jr = fract(sin(f32(gid.x) * 12.9898 + f32(gid.y) * 78.233) * 43758.5453) * 6.2831853;
  let jc = cos(jr);
  let js = sin(jr);
  for (var i = 0u; i < N; i++) {
    let d0 = diskOffset(i);
    let off = vec2f(d0.x * jc - d0.y * js, d0.x * js + d0.y * jc) * u.radiusPx;
    let q = vec2i(vec2f(px) + off);
    if (q.x < 0 || q.y < 0 || q.x >= i32(u.size.x) || q.y >= i32(u.size.y)) { continue; }
    let vq = viewPosAt(q);
    if (vq.w == 0.0) { continue; }
    if (abs(dot(plane, vec4f(vq.xyz, 1.0))) > planeTol) { continue; }
    pts[np] = vq.xyz;
    np++;
    sum += vq.xyz;
    cnt += 1.0;
  }

  var shade = 1.0;
  var nrm = vec3f(0.0);
  var haveN = false;
  var conf = 0.0;
  // The point the fitted plane passes through. Defaults to this pixel,
  // which makes the plane correction a no-op wherever no fit happened.
  var anchor = p.xyz;
  if (np >= 5u) {
    let c = sum / cnt;
    anchor = c;
    var cov = mat3x3f(vec3f(0.0), vec3f(0.0), vec3f(0.0));
    let d0 = p.xyz - c;
    cov[0] += d0 * d0.x; cov[1] += d0 * d0.y; cov[2] += d0 * d0.z;
    for (var i = 0u; i < np; i++) {
      let d = pts[i] - c;
      cov[0] += d * d.x; cov[1] += d * d.y; cov[2] += d * d.z;
    }
    var n = smallestEigenvector(cov);
    let toCam = normalize(-p.xyz);
    if (dot(n, toCam) < 0.0) { n = -n; }   // orient toward the camera
    nrm = n;
    haveN = true;
    let ndl = abs(dot(n, toCam));
    shade = u.ambient + (1.0 - u.ambient) * ndl;

    // CONFIDENCE. At a silhouette the depth gate rejects the far surface,
    // so few same-surface neighbours survive and the plane through them is
    // arbitrary — that is the dark speckle along every edge. A bilateral
    // blur cannot repair it: at an edge it rejects almost every tap, so
    // the bad value passes through untouched. Detect the bad fit instead
    // and fade to flat, which reads as an unshaded pixel rather than a
    // black one.
    //   count    — a plane needs comfortably more than 3 points
    //   residual — how far the neighbours actually lie from the plane
    var resid = 0.0;
    for (var i = 0u; i < np; i++) {
      let dd = dot(n, pts[i] - c);
      resid += dd * dd;
    }
    resid = sqrt(resid / f32(np));
    let confCount = clamp((f32(np) - 5.0) / 6.0, 0.0, 1.0);
    let confPlane = clamp(1.0 - resid / max(0.35 * tol, 1e-6), 0.0, 1.0);
    conf = confCount * confPlane;
  }
  if (!haveN) {
    // fall back to the prior instead of going flat: it is a real
    // estimate, just a coarse one.
    nrm = prior;
    haveN = true;
    shade = u.ambient + (1.0 - u.ambient) * abs(dot(prior, normalize(-p.xyz)));
    conf = 0.5;
  }
  shade = mix(1.0, shade, u.strength * conf);

  // AO against the FITTED normal (the pick attachment's normal slot is
  // effect-dependent and may be absent — the fit is the ground truth here).
  if (u.aoRadius > 0.0 && haveN) {
    let pixR = u.aoRadius * u.projM11 * f32(u.size.y) / (2.0 * max(0.1, abs(p.z)));
    let stepPx = max(1.0, pixR / 4.0);
    var occl = 0.0;
    let rot = fract(sin(f32(gid.x) * 12.9898 + f32(gid.y) * 78.233) * 43758.5453) * 6.2831853;
    for (var d = 0u; d < 8u; d++) {
      let a = rot + f32(d) * (6.2831853 / 8.0);
      let dir = vec2f(cos(a), sin(a));
      var best = 0.0;
      for (var st = 1u; st <= 4u; st++) {
        let q = vec2i(vec2f(px) + dir * stepPx * f32(st));
        if (q.x < 0 || q.y < 0 || q.x >= i32(u.size.x) || q.y >= i32(u.size.y)) { break; }
        let vq = viewPosAt(q);
        if (vq.w == 0.0) { continue; }
        let dl = vq.xyz - p.xyz;
        let dist = length(dl);
        if (dist < 1e-4 || dist > u.aoRadius) { continue; }
        let h = dot(nrm, dl / dist) - 0.08;
        if (h > best) { best = h; }
      }
      occl += max(0.0, best);
    }
    let ao = clamp(1.0 - occl / 8.0 * u.aoIntensity, 0.0, 1.0);
    shade = shade * ao;
  }
  // Temporal accumulation. Valid per-pixel without motion vectors
  // because the FILL made depth dense: if this pixel's depth matches
  // what was here last frame, it is the same surface and the history is
  // usable. Where the camera moved the depth disagrees and we fall back
  // to this frame, so there is no ghosting -- it converges while still,
  // which is when the noise is worth removing.
  var outS = shade;
  if (u.temporal > 0.0) {
    let hd = textureLoad(histDepth, opx, 0).x;
    if (hd > 0.0 && abs(p.z - hd) <= max(0.02, u.tempTol * abs(p.z))) {
      let hs = textureLoad(histShade, opx, 0).x;
      outS = mix(hs, shade, u.temporal);
    }
  }
  // The fitted surface, as a view-space z along THIS pixel's ray.
  //
  // This is what makes the depth buffer describe a surface instead of a
  // field of splat spheres: the fit already knows the plane, and the
  // ray/plane intersection is where the surface really is. The
  // reference renderer does the same thing in its blit (it writes
  // Depth straight out of the plane), and everything downstream that
  // marches or composites against this depth gets geometry rather than
  // bumps.
  var planeZ = 0.0;
  if (haveN) {
    let dir = normalize(p.xyz);
    let den = dot(nrm, dir);
    if (abs(den) > 1e-6) {
      let t = dot(nrm, anchor) / den;
      let zz = dir.z * t;
      // In front of the eye only. A plane seen edge-on solves to a
      // point behind the camera, and that is not a correction.
      if (zz < 0.0) { planeZ = zz; }
    }
  }
  textureStore(outPlaneZ, opx, vec4f(planeZ, 0.0, 0.0, 0.0));
  textureStore(outDepth, opx, vec4f(p.z, 0.0, 0.0, 0.0));
  textureStore(outNrm, opx, vec4f(nrm * 0.5 + 0.5, conf));
  textureStore(outShade, opx, vec4f(outS, outS, outS, 1.0));
}
