const INVALID: u32 = 0xffffffffu;

// The 18 depth bits hold log2 of the DISTANCE PROXY, not the raw NDC z.
//
// Reversed-Z is hyperbolic (ndc = near/zView), so quantising it linearly
// spends nearly all its precision on the first few metres: at 300 m the
// step is 2.3% of the value, larger than the comparator's 2% "same
// surface" tolerance — depth collapses into buckets and the fill shows
// iso-depth contour banding. A log scale gives CONSTANT relative
// precision instead: 40 octaves over 18 bits is ~0.01% everywhere.
//
// Offsets get 10 bits per axis (+-511 px), depth 12. The old split was
// 7/7/18, which capped the seed offset at 63 px -- so wherever the
// nearest point was farther than that the fill COULD NOT reference it
// and the pixel stayed background, drawing black borders around every
// Voronoi cell as soon as density dropped. Raising maxRadius did
// nothing because 63 was the encoding limit, not a tuning choice.
// 12 bits of log2 depth is still 40/4095 octaves = 0.68% relative,
// well inside the comparator's 2% same-surface tolerance.
fn packSeedQ(dx: i32, dy: i32, q: u32) -> u32 {
  return (u32(dx + 512) << 22u) | (u32(dy + 512) << 12u) | (q & 0xfffu);
}
fn quantProxy(proxy: f32) -> u32 {
  let l = clamp((log2(max(proxy, 1e-9)) + 20.0) / 40.0, 0.0, 1.0);
  return u32(l * 4095.0);
}
fn proxyOf(z: f32, revZ: f32) -> f32 {
  if (revZ != 0.0) { return 1.0 / max(z, 1e-9); }
  return z;
}
fn packSeed(dx: i32, dy: i32, z: f32, revZ: f32) -> u32 {
  return packSeedQ(dx, dy, quantProxy(proxyOf(z, revZ)));
}
fn seedOffset(s: u32) -> vec2i {
  return vec2i(i32((s >> 22u) & 1023u) - 512, i32((s >> 12u) & 1023u) - 512);
}
/// log2 of the distance proxy — this is literally what the bits hold, so
/// reading it costs nothing and plane maths in log space is scale-free
fn seedLog(s: u32) -> f32 {
  return (f32(s & 0xfffu) / 4095.0) * 40.0 - 20.0;
}
/// monotone distance proxy (bigger = farther), as stored
fn seedProxy(s: u32) -> f32 {
  return exp2((f32(s & 0xfffu) / 4095.0) * 40.0 - 20.0);
}
/// back to an NDC depth for downstream shading
fn seedZ(s: u32, revZ: f32) -> f32 {
  let p = seedProxy(s);
  if (revZ != 0.0) { return 1.0 / p; }
  return p;
}

struct U { maxR2: f32, tol: f32, reversedZ: f32, writePick: f32,
           support: f32, farRadius: f32, falloffDist: f32, nearPlane: f32,
           supportTol: f32, surfel: f32, sizeX: f32, sizeY: f32,
           projInv: mat4x4<f32>,
           spacingScale: f32, colorInterp: f32, interpKernel: f32,
           interpLinear: f32, sphereScale: f32 }
@group(0) @binding(0) var seed: texture_2d<u32>;
@group(0) @binding(1) var colorCopy: texture_2d<f32>;
@group(0) @binding(2) var pick: texture_2d<f32>;
@group(0) @binding(3) var filledPick: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var<uniform> u: U;

struct VOut { @builtin(position) pos: vec4f, @location(0) uv: vec2f }

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  var xy = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  let p = xy[vi];
  var o: VOut;
  o.pos = vec4f(p, 0.0, 1.0);
  o.uv = vec2f(p.x * 0.5 + 0.5, 1.0 - (p.y * 0.5 + 0.5));
  return o;
}

fn distProxy(z: f32) -> f32 {
  if (u.reversedZ != 0.0) { return 1.0 / max(z, 1e-6); }
  return z;
}

// oct24-packed view-space normal, same encoding wombat's pick chain writes
// and gtao reads (12 bits per axis, octahedral)
fn n24decode(e: f32) -> vec3f {
  let i = i32(e);
  let xi = (i >> 12) & 4095;
  let yi = i & 4095;
  var x = f32(xi) / 4095.0 * 2.0 - 1.0;
  var y = f32(yi) / 4095.0 * 2.0 - 1.0;
  let z0 = 1.0 - abs(x) - abs(y);
  if (z0 < 0.0) {
    let ox = x;
    x = (1.0 - abs(y)) * select(-1.0, 1.0, ox >= 0.0);
    y = (1.0 - abs(ox)) * select(-1.0, 1.0, y >= 0.0);
  }
  return normalize(vec3f(x, y, z0));
}

fn viewPosOf(px: vec2i, z: f32) -> vec3f {
  let uv = (vec2f(px) + 0.5) / vec2f(u.sizeX, u.sizeY);
  let ndc = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
  let v = u.projInv * ndc;
  return v.xyz / v.w;
}

// Depth this pixel would have if it lay on the SURFEL at sp - the point's
// own disc, tilted by its scan normal, rather than a fronto-parallel disc.
// Ray/plane intersection in view space, returned as NDC z. Falls back to
// the surfel's own depth when the geometry is degenerate (grazing normal,
// no normal recorded).
// Depth this pixel would have on the seed's SPHERE — same job as
// surfelDepthAt but needing NO normal, which matters because stores may
// not carry any. Without a per-cell depth profile the fill writes a flat
// depth across each Voronoi cell, so the filled buffer is a staircase;
// fitting a plane to a staircase gives normals that jump at every cell
// boundary, which is the pixel noise white mode shows. A sphere gives a
// smooth bulge with a well-defined gradient, from the point alone.
// Depth by fitting a PLANE to the neighbouring seeds and intersecting
// this pixel's ray with it.
//
// The alternatives both fail on real scans. Flat-per-cell depth is a
// staircase, so fitting normals to it gives noise. A sphere per point
// BULGES around each sample, so anisotropic sampling (dense along a
// scan line, sparse across it) turns every line into a ridge and the
// surface corrugates -- that is the diagonal banding.
//
// Interpolating BETWEEN the seeds has neither failure: it reproduces a
// flat wall exactly, needs no stored normal, and its amplitude is set by
// the data rather than by a radius constant. On a plane, view-space z is
// linear in x and y, so this is the same 3x3 least-squares solve the
// colour fit uses -- no eigen decomposition.
fn planeDepthAt(px: vec2i, dim: vec2i, sz: f32, ring: f32) -> f32 {
  var cx = 0.0; var cy = 0.0; var cz = 0.0;
  var xs: array<f32, 17>; var ys: array<f32, 17>; var zs: array<f32, 17>;
  var n = 0;
  var dirs = array<vec2f, 8>(
    vec2f( 1.0, 0.0), vec2f(-1.0, 0.0), vec2f(0.0,  1.0), vec2f(0.0, -1.0),
    vec2f( 0.707, 0.707), vec2f(-0.707, 0.707),
    vec2f( 0.707,-0.707), vec2f(-0.707,-0.707));
  let selfLog = log2(max(proxyOf(sz, u.reversedZ), 1e-9));
  for (var i = 0; i < 17; i = i + 1) {
    var tp = px;
    if (i > 0) {
      let rr = select(ring, ring * 2.0, i > 8);
      tp = px + vec2i(dirs[(i - 1) % 8] * rr);
    }
    if (tp.x < 0 || tp.y < 0 || tp.x >= dim.x || tp.y >= dim.y) { continue; }
    let st = textureLoad(seed, tp, 0).x;
    let spos = tp + seedOffset(st);
    if (spos.x < 0 || spos.y < 0 || spos.x >= dim.x || spos.y >= dim.y) { continue; }
    let szT = seedZ(st, u.reversedZ);
    if (szT <= 0.0) { continue; }
    // same surface only -- a silhouette must not drag the plane
    if (abs(seedLog(st) - selfLog) > u.tol * 8.0) { continue; }
    let v = viewPosOf(spos, szT);
    xs[n] = v.x; ys[n] = v.y; zs[n] = v.z;
    cx += v.x; cy += v.y; cz += v.z;
    n = n + 1;
    if (n >= 17) { break; }
  }
  if (n < 5) { return sz; }
  let nf = f32(n);   // NB: fn is a reserved word in WGSL
  cx /= nf; cy /= nf; cz /= nf;

  // CENTRED 2x2 normal equations. Fitting the uncentred z = a + bx + cy
  // is badly conditioned -- view x/y are metres offset from the eye, so
  // the 3x3 is near-singular and the solve explodes into salt & pepper.
  var Sxx = 0.0; var Sxy = 0.0; var Syy = 0.0; var Sxz = 0.0; var Syz = 0.0;
  for (var i = 0; i < n; i = i + 1) {
    let dx = xs[i] - cx; let dy = ys[i] - cy; let dz = zs[i] - cz;
    Sxx += dx * dx; Sxy += dx * dy; Syy += dy * dy;
    Sxz += dx * dz; Syz += dy * dz;
  }
  let reg = 1e-4 * (Sxx + Syy) + 1e-9;      // ridge: collinear taps stay solvable
  Sxx += reg; Syy += reg;
  let det = Sxx * Syy - Sxy * Sxy;
  if (abs(det) < 1e-12) { return sz; }
  let b = (Sxz * Syy - Sxy * Syz) / det;
  let c = (Sxx * Syz - Sxy * Sxz) / det;

  let d = viewPosOf(px, sz);                 // a point on this pixel's ray
  let den = d.z - b * d.x - c * d.y;
  if (abs(den) < 1e-9) { return sz; }
  let t = (cz - b * cx - c * cy) / den;
  if (t <= 0.0) { return sz; }
  let zv = -(d.z * t);
  if (zv <= 1e-6) { return sz; }
  if (u.reversedZ == 0.0) { return sz; }
  let outZ = clamp(u.nearPlane / zv, 1e-7, 0.9999999);
  // Never let a bad fit move the pixel far: the seed depth is the
  // ground truth, the plane only interpolates BETWEEN seeds.
  let lo = sz * (1.0 - u.tol * 4.0);
  let hi = sz * (1.0 + u.tol * 4.0);
  return clamp(outZ, lo, hi);
}

fn sphereDepthAt(px: vec2i, sp: vec2i, sz: f32, rWorld: f32) -> f32 {
  let P = viewPosOf(sp, sz);
  let dir = normalize(viewPosOf(px, sz));
  let tc = dot(P, dir);
  if (tc <= 0.0) { return sz; }
  let d2 = dot(P, P) - tc * tc;
  let r2 = rWorld * rWorld;
  if (d2 >= r2) { return sz; }              // ray misses: keep flat depth
  let t = tc - sqrt(r2 - d2);               // near intersection
  let zv = -(dir * t).z;
  if (zv <= 1e-6) { return sz; }
  if (u.reversedZ != 0.0) { return clamp(u.nearPlane / zv, 1e-7, 0.9999999); }
  return sz;
}

fn surfelDepthAt(px: vec2i, sp: vec2i, sz: f32, nEnc: f32) -> f32 {
  var n = n24decode(nEnc);
  let P = viewPosOf(sp, sz);
  // unoriented scan normals: face the eye before intersecting (see surfelFill)
  if (dot(n, P) > 0.0) { n = -n; }
  let dir = viewPosOf(px, sz);              // any point on this pixel's ray
  let denom = dot(n, dir);
  if (abs(denom) < 1e-6) { return sz; }
  let t = dot(n, P) / denom;
  if (t <= 0.0) { return sz; }
  let hit = dir * t;
  // back to NDC z: reversed-Z with infinite far gives ndc = near / -zView
  let zv = -hit.z;
  if (zv <= 1e-6) { return sz; }
  if (u.reversedZ != 0.0) { return clamp(u.nearPlane / zv, 1e-7, 0.9999999); }
  return sz;
}

// Fill radius as a function of distance.
//
// Close surfaces have run out of octree levels, so their points project
// far apart and want a big radius. Distant surfaces sit at the LOD's
// target spacing, where the same radius massively over-reaches and
// bridges across depth discontinuities — there a small radius behaves
// like a plain fixed-size splat, which reads better.
//
// With reversed-Z and an infinite far plane, ndc z = near/zView, so
// distProxy IS the view distance in units of the near plane — the metric
// distance comes free, no projection matrix needed.
fn fillRadius(z: f32) -> f32 {
  if (u.farRadius <= 0.0) { return sqrt(u.maxR2); }
  let rNear = sqrt(u.maxR2);
  let dist = distProxy(z) * u.nearPlane;
  return clamp(rNear * u.falloffDist / max(dist, 1e-3), u.farRadius, rNear);
}

// Is this hole INSIDE the point set, or off its edge?
//
// A pixel is interior iff the directions to the seeds around it do NOT
// all fit in a half-plane — i.e. they span >180deg. If they all sit on
// one side, the pixel is beyond the silhouette and filling it would
// EXTRAPOLATE, which is what blooms an isolated point into a full-radius
// disc ("exterior blur").
//
// Distinct seeds come free from the finished Voronoi map: sampling it at
// an offset returns whichever seed owns THAT position, which on the far
// side of a gap is a different one. 8 probes, and only for pixels far
// enough from their seed to be at risk — near ones fill unconditionally.
/// Local surface slope as a gradient of log-depth per pixel.
///
/// A flat depth window cannot express "same surface": a slanted surface
/// changes depth across the probe radius by far more than any tolerance
/// that would still exclude the background. Fitting the slope instead
/// makes the test scale- and orientation-free — in log space the
/// gradient is the same whether the surface is 5 m or 500 m away.
///
/// Sampled as one-sided differences, keeping the SMALLER magnitude per
/// axis: at a silhouette one side crosses the discontinuity and returns
/// a huge slope, so the quieter side is the honest one.
fn logGradient(px: vec2i, dim: vec2i, k: i32, L0: f32) -> vec2f {
  var g = vec2f(0.0, 0.0);
  for (var axis = 0; axis < 2; axis = axis + 1) {
    var d = vec2i(0, 0);
    if (axis == 0) { d.x = k; } else { d.y = k; }
    var best = 0.0;
    var have = false;
    let qF = px + d;
    if (qF.x >= 0 && qF.y >= 0 && qF.x < dim.x && qF.y < dim.y) {
      let sF = textureLoad(seed, qF, 0).x;
      if (sF != INVALID) { best = (seedLog(sF) - L0) / f32(k); have = true; }
    }
    let qB = px - d;
    if (qB.x >= 0 && qB.y >= 0 && qB.x < dim.x && qB.y < dim.y) {
      let sB = textureLoad(seed, qB, 0).x;
      if (sB != INVALID) {
        let cand = (L0 - seedLog(sB)) / f32(k);
        if (!have || abs(cand) < abs(best)) { best = cand; have = true; }
      }
    }
    if (axis == 0) { g.x = best; } else { g.y = best; }
  }
  return g;
}

fn interior(px: vec2i, dim: vec2i, R: f32, refLog: f32) -> bool {
  var sectors: u32 = 0u;
  let tolLog = log2(1.0 + max(u.supportTol, 1e-4));
  let grad = logGradient(px, dim, max(2, i32(R * 0.35)), refLog);
  for (var k = 0; k < 8; k = k + 1) {
    let a = f32(k) * 0.78539816;
    let q = vec2i(round(vec2f(px) + vec2f(cos(a), sin(a)) * R));
    if (q.x < 0 || q.y < 0 || q.x >= dim.x || q.y >= dim.y) { continue; }
    let sd = textureLoad(seed, q, 0).x;
    if (sd == INVALID) { continue; }
    // Support must come from the WINNER'S OWN SURFACE. A silhouette with
    // geometry behind it (a roof against a far slope, not empty sky)
    // otherwise gets its missing sectors from the background, passes the
    // test, and the nearer surface bleeds outward anyway — the very
    // artifact this is meant to stop. Same-layer test, same relative
    // tolerance the comparator uses.
    // seeds are stored RELATIVE to the pixel holding them — rebase to us
    let d = vec2f(seedOffset(sd) + (q - px));
    // Same-surface test against the fitted PLANE, not a flat depth
    // window: predict this seed's log-depth from the local slope and
    // accept only if it lands on the prediction. Background behind a
    // silhouette deviates hard; a slanted surface does not.
    if (u.supportTol > 0.0) {
      let predicted = refLog + dot(grad, d);
      if (abs(seedLog(sd) - predicted) > tolLog) { continue; }
    }
    let len = length(d);
    if (len < 0.5) { return true; }        // a seed sits on us
    var ang = atan2(d.y, d.x);
    if (ang < 0.0) { ang = ang + 6.28318531; }
    sectors = sectors | (1u << (u32(ang * 1.27323954) & 7u));
  }
  if (sectors == 0u) { return false; }
  // any 180deg window (4 of 8 sectors) containing every occupied sector
  // means the seeds are all on one side -> extrapolating
  for (var r = 0u; r < 8u; r = r + 1u) {
    let w = ((0xFu << r) | (0xFu >> (8u - r))) & 0xFFu;
    if ((sectors & ~w & 0xFFu) == 0u) { return false; }
  }
  return true;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
  let px = vec2i(i.pos.xy);
  let dim = vec2i(textureDimensions(seed));
  let own = textureLoad(pick, px, 0);
  let s = textureLoad(seed, px, 0).x;
  let ownValid = own.z > 0.0 && own.z < 1.0;
  var outPick = own;
  var color = vec4f(0.0);
  var fill = false;
  if (s != INVALID) {
    let off = seedOffset(s);
    let sx = px.x + off.x;
    let sy = px.y + off.y;
    let dx = f32(off.x);
    let dy = f32(off.y);
    let d2 = dx * dx + dy * dy;
    let dd = sqrt(d2);
    let sz = seedZ(s, u.reversedZ);
    let rad = fillRadius(sz);
    // Probe at the SUPPORT radius, not at the seed distance: probing at
    // the seed distance lands inside that seed's own Voronoi cell and
    // just reports it back. Pixels sitting on a point skip the test.
    // Spacing-bounded reach. Each seed carries its own surface's
    // world-space point spacing in the pick buffer's PartIndex slot, so
    // it may dilate about as far as its own neighbours would have been
    // and no further. This replaces the angular-support gate, which
    // asked whether a PIXEL was enclosed in order to decide how far a
    // SEED may reach -- two different questions. That gate discarded
    // genuinely isolated points sitting in front of a farther surface
    // (salt and pepper along every silhouette) and, where several
    // foreground points supported each other, let them dilate the full
    // radius and eat the surface behind. Bounding by real density fixes
    // both, and needs no enclosure test at all.
    var rad2 = rad;
    // Interpolation kernel scale = the SAMPLING DENSITY, not the fill
    // reach. rad is sps (~6) spacings wide because it must cover holes;
    // using it for the blend too pulls in samples ~4 spacings away at
    // near-full weight, which is a box blur rather than an interpolation.
    var kernPx = 0.0;
    var ok = u.support <= 0.0 || dd <= 1.5
             || interior(px, dim, min(u.support, rad), seedLog(s));
    if (u.spacingScale > 0.0) {
      let sp = textureLoad(pick, vec2i(sx, sy), 0).w;
      if (sp > 0.0) {
        // world units per pixel at this depth -> spacing in pixels
        let projScale = 1.0 / max(abs(u.projInv[1][1]), 1e-9);
        let dist = distProxy(sz) * u.nearPlane;
        let spPx = sp * projScale * f32(dim.y) * 0.5 / max(dist, 1e-6);
        rad2 = min(rad, u.spacingScale * spPx);
        kernPx = spPx;
      }
      ok = true;
    }
    if (dd <= rad2 && ok) {
      // Fill holes; ALSO overwrite rendered points that lie distinctly
      // BEHIND the winning surface (screen-space hidden-point removal —
      // background points otherwise speckle through close-up surfaces).
      let seedNearer = seedProxy(s) < distProxy(own.z) * (1.0 - u.tol);
      if (!ownValid || seedNearer) {
        color = textureLoad(colorCopy, vec2i(sx, sy), 0);
        // Interpolate instead of copying the winner's colour flat across
        // its whole cell (which is what makes cells read as solid
        // patches). The seed texture already holds the flood result, so
        // sampling it around this pixel returns the NEIGHBOURING cells'
        // seeds for one texture read each -- natural-neighbour Shepard
        // weighting for ~9 taps at resolve, not per flood step.
        // Every contributor is depth-gated against the winner: without
        // that this blends foreground into background at exactly the
        // silhouettes, which is the bleeding failure this pass keeps
        // running into.
        if (u.colorInterp > 0.0 && rad2 > 1.0) {
          var acc = vec4f(0.0);
          var wsum = 0.0;
          var k = kernPx;
          if (k <= 0.0) { k = 0.25 * rad2; }
          k = k * max(u.interpKernel, 0.05);
          let ring = k;
          let falloff = 1.6 * k;
          var dirs = array<vec2f, 8>(
            vec2f( 1.0, 0.0), vec2f(-1.0, 0.0), vec2f(0.0,  1.0), vec2f(0.0, -1.0),
            vec2f( 0.707, 0.707), vec2f(-0.707, 0.707),
            vec2f( 0.707,-0.707), vec2f(-0.707,-0.707));
          for (var i = 0; i < 9; i = i + 1) {
            var tp = px;
            if (i > 0) { tp = px + vec2i(dirs[i - 1] * ring); }
            if (tp.x < 0 || tp.y < 0 || tp.x >= dim.x || tp.y >= dim.y) { continue; }
            let st = textureLoad(seed, tp, 0).x;
            let spos = tp + seedOffset(st);
            if (spos.x < 0 || spos.y < 0 || spos.x >= dim.x || spos.y >= dim.y) { continue; }
            // same surface only
            // Gate generously: neighbours on a SLANTED surface differ in
            // depth by much more than the flat 2% same-surface tolerance
            // across one spacing, so u.tol rejects every one of them and
            // the blend silently collapses back to the winner.
            if (abs(seedLog(st) - seedLog(s)) > u.tol * u.colorInterp) { continue; }
            let d = length(vec2f(f32(spos.x - px.x), f32(spos.y - px.y)));
            let t = 1.0 - d / falloff;
            if (t <= 0.0) { continue; }
            let w = t * t * t * t;
            acc = acc + w * textureLoad(colorCopy, spos, 0);
            wsum = wsum + w;
          }
          if (wsum > 0.0) { color = acc / wsum; }

          // ?clin: LOCAL LINEAR FIT instead of a weighted mean.
          //
          // A distance-weighted mean is a smoothing filter: it neither
          // reproduces the sample values at the samples nor a linear
          // gradient between them, so any radius wide enough to admit
          // neighbours also washes the surface out -- which is why the
          // kernel knob only ever chose between hard facets and blur.
          // Fitting c(x,y) = a + b*x + d*y over the natural neighbours
          // (least squares, 3x3 normal equations solved by Cramer) is
          // faithful at the samples and linear between them. a IS the
          // value at this pixel because the fit is centred here.
          if (u.interpLinear > 0.0) {
            var sxs: array<f32, 17>;
            var sys: array<f32, 17>;
            var scr: array<vec3f, 17>;
            var n = 0;
            var mn = vec3f(1e9);
            var mx = vec3f(-1e9);
            for (var i = 0; i < 17; i = i + 1) {
              var tp = px;
              if (i > 0) {
                let dd2 = dirs[(i - 1) % 8];
                let rr = select(ring, ring * 1.8, i > 8);
                tp = px + vec2i(dd2 * rr);
              }
              if (tp.x < 0 || tp.y < 0 || tp.x >= dim.x || tp.y >= dim.y) { continue; }
              let st = textureLoad(seed, tp, 0).x;
              let spos = tp + seedOffset(st);
              if (spos.x < 0 || spos.y < 0 || spos.x >= dim.x || spos.y >= dim.y) { continue; }
              if (abs(seedLog(st) - seedLog(s)) > u.tol * u.colorInterp) { continue; }
              let rx = f32(spos.x - px.x);
              let ry = f32(spos.y - px.y);
              // Duplicates would double-weight a neighbour and tilt the
              // fit, and the ring taps hit the same cell often.
              var dup = false;
              for (var j = 0; j < n; j = j + 1) {
                if (abs(sxs[j] - rx) < 0.5 && abs(sys[j] - ry) < 0.5) { dup = true; break; }
              }
              if (dup) { continue; }
              let c3 = textureLoad(colorCopy, spos, 0).xyz;
              sxs[n] = rx; sys[n] = ry; scr[n] = c3;
              mn = min(mn, c3); mx = max(mx, c3);
              n = n + 1;
              if (n >= 17) { break; }
            }
            if (n >= 4) {
              var S1 = 0.0; var Sx = 0.0; var Sy = 0.0;
              var Sxx = 0.0; var Sxy = 0.0; var Syy = 0.0;
              var Sc = vec3f(0.0); var Sxc = vec3f(0.0); var Syc = vec3f(0.0);
              for (var j = 0; j < n; j = j + 1) {
                let x = sxs[j]; let y = sys[j]; let c3 = scr[j];
                S1 = S1 + 1.0; Sx = Sx + x; Sy = Sy + y;
                Sxx = Sxx + x * x; Sxy = Sxy + x * y; Syy = Syy + y * y;
                Sc = Sc + c3; Sxc = Sxc + x * c3; Syc = Syc + y * c3;
              }
              // ridge term keeps collinear neighbourhoods solvable
              Sxx = Sxx + 1e-3; Syy = Syy + 1e-3;
              let A = Sxx * Syy - Sxy * Sxy;
              let B = Sx * Syy - Sxy * Sy;
              let C = Sx * Sxy - Sxx * Sy;
              let det = S1 * A - Sx * B + Sy * C;
              if (abs(det) > 1e-6) {
                let a = (Sc * A - Sx * (Sxc * Syy - Sxy * Syc)
                                + Sy * (Sxc * Sxy - Sxx * Syc)) / det;
                // A linear fit can extrapolate past every sample it saw;
                // clamping to their range keeps edges from ringing.
                let fit = clamp(a, mn, mx);
                color = vec4f(fit, color.w);
              }
            }
          }
        }
        // Tilt the disc: take the depth the seed's own surface predicts
        // HERE instead of copying the seed's depth flat across its cell.
        // That turns the filled depth buffer from a staircase into a
        // piecewise-planar surface, which is what the shading pass fits.
        var outZ = sz;
        // Carry the SEED's identity/normal/spacing onto the filled pixel.
        // Keeping the hole's own slots left the normal at zero, so every
        // filled pixel was invisible to the plane-fit shading and AO --
        // they only ever saw the rendered points. The seed pick is
        // already loaded here for the depth tilt, so this is free.
        let sPick = textureLoad(pick, vec2i(sx, sy), 0);
        var outN = own.y;
        var outId = own.x;
        var outW = own.w;
        if (!ownValid) {
          outId = sPick.x;
          outN = sPick.y;
          outW = sPick.w;
        }
        if (u.surfel != 0.0) {
          // Spheres are an explicit CHOICE (the algodat-style mode), so
          // they win over the scan-normal tilt. Ranking the stored normal
          // first meant the sphere silently never ran on any store that
          // happens to carry normals.
          if (u.sphereScale > 0.0 && sPick.w > 0.0) {
            outZ = sphereDepthAt(px, vec2i(sx, sy), sz, sPick.w * u.sphereScale);
          } else if (sPick.y != 0.0) {
            outZ = surfelDepthAt(px, vec2i(sx, sy), sz, sPick.y);
          } else {
            // Neither requested nor available: interpolate depth between
            // the neighbouring seeds. This is the default.
            outZ = planeDepthAt(px, dim, sz, max(2.0, rad2 * 0.5));
          }
        }
        outPick = vec4f(outId, outN, outZ, outW);
        fill = true;
      }
    }
  }
  // Only pay the full-res rgba32float write when something downstream
  // actually shades from it (16 B/px adds up fast on mobile).
  if (u.writePick != 0.0) { textureStore(filledPick, px, outPick); }
  if (!fill) { discard; }
  return vec4f(color.rgb, 1.0);
}
