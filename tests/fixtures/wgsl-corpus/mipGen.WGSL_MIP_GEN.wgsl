@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dstSize: vec2<u32> = textureDimensions(dst);
    if (id.x >= dstSize.x || id.y >= dstSize.y) { return; }
    let srcSize: vec2<u32> = textureDimensions(src);
    let i: vec2<i32> = vec2<i32>(i32(id.x) * 2, i32(id.y) * 2);
    let i2: vec2<i32> = vec2<i32>(min(i.x + 1, i32(srcSize.x) - 1), min(i.y + 1, i32(srcSize.y) - 1));
    let a: vec4<f32> = textureLoad(src, vec2<i32>(i.x,  i.y),  0);
    let b: vec4<f32> = textureLoad(src, vec2<i32>(i2.x, i.y),  0);
    let c: vec4<f32> = textureLoad(src, vec2<i32>(i.x,  i2.y), 0);
    let d: vec4<f32> = textureLoad(src, vec2<i32>(i2.x, i2.y), 0);
    textureStore(dst, vec2<i32>(i32(id.x), i32(id.y)), (a + b + c + d) * 0.25);
}
