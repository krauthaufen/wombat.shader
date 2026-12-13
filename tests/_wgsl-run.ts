// Runs a WGSL compute shader on Dawn: `main`, one workgroup, with one
// uniform buffer at binding 0 (optional), a read-only storage buffer at 1
// (optional) and read_write storage buffers at 2 and 3 (3 optional), all in
// group 0. Returns what it left in 2 and 3.
import { getDevice } from "./_wgsl-validator.js";

export interface RunInput {
  readonly uniform?: ArrayBufferView;
  readonly storage?: ArrayBufferView;
  /** Bytes of the buffers at 2 and 3. */
  readonly out?: readonly [number, number];
}

export async function runCompute(code: string, input: RunInput = {}): Promise<[Uint32Array, Uint32Array]> {
  const dev = await getDevice();
  dev.pushErrorScope("validation");
  const module = dev.createShaderModule({ code });
  const mk = (data: ArrayBufferView | number, usage: number): GPUBuffer => {
    const size = typeof data === "number" ? data : data.byteLength;
    const b = dev.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    if (typeof data !== "number") dev.queue.writeBuffer(b, 0, data);
    return b;
  };
  const [n2, n3] = input.out ?? [4096, 256];
  const buffers = [
    mk(input.uniform ?? 256, GPUBufferUsage.UNIFORM), mk(input.storage ?? 256, GPUBufferUsage.STORAGE),
    mk(n2, GPUBufferUsage.STORAGE), mk(n3, GPUBufferUsage.STORAGE),
  ];
  const types: GPUBufferBindingType[] = ["uniform", "read-only-storage", "storage", "storage"];
  const layout = dev.createBindGroupLayout({ entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
  const pipeline = dev.createComputePipeline({ layout: dev.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module, entryPoint: "main" } });
  const group = dev.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const enc = dev.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(1); pass.end();
  const read = [2, 3].map((k) => {
    const r = dev.createBuffer({ size: buffers[k]!.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    enc.copyBufferToBuffer(buffers[k]!, 0, r, 0, r.size);
    return r;
  });
  dev.queue.submit([enc.finish()]);
  const out: Uint32Array[] = [];
  for (const r of read) { await r.mapAsync(GPUMapMode.READ); out.push(new Uint32Array(r.getMappedRange().slice(0))); r.unmap(); }
  const err = await dev.popErrorScope();
  for (const b of [...buffers, ...read]) b.destroy();
  if (err) throw new Error(err.message);
  return [out[0]!, out[1]!];
}

/** The largest difference of two runs' values read as f32, relative above 1. */
export function worst(a: Uint32Array, b: Uint32Array): number {
  const fa = new Float32Array(a.buffer, a.byteOffset, a.length), fb = new Float32Array(b.buffer, b.byteOffset, b.length);
  let w = 0;
  for (let i = 0; i < fa.length; i++) {
    if (a[i] === b[i]) continue;
    const d = Math.abs(fa[i]! - fb[i]!) / Math.max(1, Math.abs(fa[i]!));
    w = Math.max(w, Number.isNaN(d) ? Infinity : d);
  }
  return w;
}
