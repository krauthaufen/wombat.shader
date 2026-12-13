struct Params { F:u32, G:u32, cols:u32, rows:u32, imw:u32, imh:u32, _a:u32, _b:u32 }
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var srcSmp: sampler;
@group(0) @binding(2) var dstTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<uniform> P: Params;

// Z-up cube: (face,u,v) -> direction. Inverse of dirToFace below.
fn faceToDir(f:u32, u:f32, v:f32) -> vec3<f32> {
  let s = 2.0*u - 1.0; let t = 2.0*v - 1.0;
  if (f==0u) { return vec3<f32>( 1.0,   s,   t); }  // +X: u->+Y, v->+Z
  if (f==1u) { return vec3<f32>(-1.0,  -s,   t); }  // -X
  if (f==2u) { return vec3<f32>(  -s, 1.0,   t); }  // +Y
  if (f==3u) { return vec3<f32>(   s,-1.0,   t); }  // -Y
  if (f==4u) { return vec3<f32>(   s,   t, 1.0); }  // +Z (up)
  return          vec3<f32>(   s,  -t,-1.0);        // -Z (down)
}
// direction -> (face, u, v)
fn dirToFace(d:vec3<f32>) -> vec3<f32> {
  let ax = abs(d.x); let ay = abs(d.y); let az = abs(d.z);
  var f:f32; var s:f32; var t:f32; var m:f32;
  if (az >= ax && az >= ay) { m = az; if (d.z > 0.0) { f=4.0; s= d.x; t= d.y; } else { f=5.0; s= d.x; t=-d.y; } }
  else if (ax >= ay)        { m = ax; if (d.x > 0.0) { f=0.0; s= d.y; t= d.z; } else { f=1.0; s=-d.y; t= d.z; } }
  else                      { m = ay; if (d.y > 0.0) { f=2.0; s=-d.x; t= d.z; } else { f=3.0; s= d.x; t= d.z; } }
  return vec3<f32>(f, 0.5*(s/m + 1.0), 0.5*(t/m + 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid:vec3<u32>) {
  if (gid.x >= P.imw || gid.y >= P.imh) { return; }
  let CELL = P.F + 2u*P.G;
  let col = gid.x / CELL; let row = gid.y / CELL;
  let i = row * P.cols + col;
  if (i >= 6u) { return; }
  let bx = gid.x - col*CELL; let by = gid.y - row*CELL;      // px within cell (incl. gutter)
  let u = (f32(bx) - f32(P.G) + 0.5) / f32(P.F);             // interior [G,G+F) -> [0,1]
  let v = (f32(by) - f32(P.G) + 0.5) / f32(P.F);
  let fuv = dirToFace(faceToDir(i, u, v));                   // interior->self, gutter->neighbour
  let fj = u32(fuv.x + 0.5);
  let cj = fj % P.cols; let rj = fj / P.cols;
  // clamp to the neighbour face's interior (half-texel inset) so bilinear
  // never reads that face's own gutter.
  let iu = clamp(fuv.y, 0.5/f32(P.F), 1.0 - 0.5/f32(P.F));
  let iv = clamp(fuv.z, 0.5/f32(P.F), 1.0 - 0.5/f32(P.F));
  let sx = (f32(cj*CELL + P.G) + iu*f32(P.F)) / f32(P.imw);
  let sy = (f32(rj*CELL + P.G) + iv*f32(P.F)) / f32(P.imh);
  let c = textureSampleLevel(srcTex, srcSmp, vec2<f32>(sx, sy), 0.0);
  textureStore(dstTex, vec2<i32>(i32(gid.x), i32(gid.y)), c);
}
