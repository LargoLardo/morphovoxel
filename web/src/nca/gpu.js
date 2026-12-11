// The same update rule as cpu.js, run on the visitor's GPU with WebGPU compute shaders.
//
// GpuWorld extends the CPU World and keeps its `state` array as a copy of the GPU
// state: steps run on the GPU in batches, and the result is read back after each
// batch for drawing. Edits (plant, cut, genes) change that copy and are uploaded
// before the next batch. Update masks come from the same seeded generator as on the
// CPU, so a shared link grows the same tree on either backend (up to float rounding).
//
// Each step is three dispatches over every cell:
//   living  before[v] = any occupancy > threshold in the 3×3×3 block around v
//   update  next = state + network(perceive(state)) where alive and firing, else state
//   settle  state = next where alive before and after, else 0; count live cells

import { World } from './cpu.js';

const WORKGROUP = 64;
export const MAX_BATCH = 256;

// Ask the browser for a GPU. Resolves to null when WebGPU is missing or refuses.
const VENDORS = { nvidia: 'NVIDIA', amd: 'AMD', ati: 'AMD', intel: 'Intel', apple: 'Apple', qualcomm: 'Qualcomm', arm: 'Arm', google: 'Google', microsoft: 'Microsoft' };
const vendorName = (vendor = '') => VENDORS[vendor.toLowerCase()] ?? vendor;

export async function requestGpu(gpu = globalThis.navigator?.gpu) {
  if (!gpu) return null;
  try {
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return null;
    const device = await adapter.requestDevice();
    const info = adapter.info ?? {};
    const context = {
      // Hold the entry point and adapter too: Node's Dawn build crashes if they are collected.
      gpu,
      adapter,
      device,
      name: info.description || [vendorName(info.vendor), info.architecture].filter(Boolean).join(' '),
      align: device.limits.minUniformBufferOffsetAlignment,
      lost: false,
      listeners: new Set(),
      kernels: new Map(),
      checks: new Map(),
    };
    device.lost.then((reason) => {
      context.lost = true;
      for (const listener of context.listeners) listener(reason);
    });
    return context;
  } catch (error) {
    console.warn('WebGPU is not available:', error);
    return null;
  }
}

export function shaderSource({ n, channels, volume, threshold, perceived, layers, steer, geneScale }, offsets) {
  const network = layers.map((layer, l) => {
    const last = l === layers.length - 1;
    const input = l === 0 ? 'features' : `h${l - 1}`;
    // The first layer's genome inputs are folded into its bias (World.setGenome).
    const span = l === 0 ? perceived : layer.in;
    const scaled = l === 0 && geneScale ? ` * weights[${offsets.scale}u + o]` : '';
    const value = layer.relu ? `max(sum${scaled}, 0.0)` : `sum${scaled}`;
    return `
  ${last ? '' : `var h${l}: array<f32, ${layer.out}>;`}
  for (var o = 0u; o < ${layer.out}u; o++) {
    var sum = weights[${offsets[l].bias}u + o];
    let row = ${offsets[l].weight}u + o * ${layer.in}u;
    for (var i = 0u; i < ${span}u; i++) { sum += weights[row + i] * ${input}[i]; }
    ${last ? `next[o * V + v] = state[o * V + v] + ${value};` : `h${l}[o] = ${value};`}
  }`;
  }).join('\n');

  const living = (buffer) => `
fn alive_in_${buffer}(v: u32) -> bool {
  let x = i32(v) % N;
  let y = (i32(v) / N) % N;
  let z = i32(v) / (N * N);
  for (var k = max(z - 1, 0); k <= min(z + 1, N - 1); k++) {
    for (var j = max(y - 1, 0); j <= min(y + 1, N - 1); j++) {
      for (var i = max(x - 1, 0); i <= min(x + 1, N - 1); i++) {
        if (${buffer}[u32((k * N + j) * N + i)] > THRESHOLD) { return true; }
      }
    }
  }
  return false;
}`;

  return `
struct Params { step: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> state: array<f32>;
@group(0) @binding(2) var<storage, read_write> next: array<f32>;
@group(0) @binding(3) var<storage, read_write> before: array<u32>;
@group(0) @binding(4) var<storage, read> fire: array<u32>;
@group(0) @binding(5) var<storage, read> weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> stats: array<atomic<u32>>;

const N = ${n}i;
const V = ${volume}u;
const C = ${channels}u;
const WORDS = ${Math.ceil(volume / 32)}u;
const THRESHOLD = f32(${threshold});
${living('state')}
${living('next')}

@compute @workgroup_size(${WORKGROUP})
fn living(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= V) { return; }
  before[v] = select(0u, 1u, alive_in_state(v));
}

@compute @workgroup_size(${WORKGROUP})
fn update(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= V) { return; }
  let firing = (fire[params.step * WORDS + (v >> 5u)] >> (v & 31u)) & 1u;
  if (before[v] == 0u || firing == 0u) {
    for (var c = 0u; c < C; c++) { next[c * V + v] = state[c * V + v]; }
    return;
  }
  let x = i32(v) % N;
  let y = (i32(v) / N) % N;
  let z = i32(v) / (N * N);
  let sy = u32(N);
  let sz = u32(N * N);
  var features: array<f32, ${perceived}>;
  let turn_c = weights[${offsets.turn}u];
  let turn_s = weights[${offsets.turn + 1}u];
  for (var c = 0u; c < C; c++) {
    let o = c * V + v;
    let s = state[o];
    var xm = 0.0; var xp = 0.0; var ym = 0.0; var yp = 0.0; var zm = 0.0; var zp = 0.0;
    if (x > 0) { xm = state[o - 1u]; }
    if (x < N - 1) { xp = state[o + 1u]; }
    if (y > 0) { ym = state[o - sy]; }
    if (y < N - 1) { yp = state[o + sy]; }
    if (z > 0) { zm = state[o - sz]; }
    if (z < N - 1) { zp = state[o + sz]; }
    features[c * 5u] = s;
    let gx = (xp - xm) * 0.5;
    let gy = (yp - ym) * 0.5;
    features[c * 5u + 1u] = ${steer ? 'turn_c * gx + turn_s * gy' : 'gx'};
    features[c * 5u + 2u] = ${steer ? 'turn_c * gy - turn_s * gx' : 'gy'};
    features[c * 5u + 3u] = (zp - zm) * 0.5;
    features[c * 5u + 4u] = xm + xp + ym + yp + zm + zp - 6.0 * s;
  }
${network}
}

@compute @workgroup_size(${WORKGROUP})
fn settle(@builtin(global_invocation_id) id: vec3u) {
  let v = id.x;
  if (v >= V) { return; }
  let after = alive_in_next(v);
  let keep = after && before[v] == 1u;
  for (var c = 0u; c < C; c++) { state[c * V + v] = select(0.0, next[c * V + v], keep); }
  if (after) { atomicAdd(&stats[params.step * 2u], 1u); }
  // Infinity or NaN in the occupancy of a kept cell: exponent bits all set.
  if (keep && (bitcast<u32>(next[v]) & 0x7f800000u) == 0x7f800000u) { atomicAdd(&stats[params.step * 2u + 1u], 1u); }
}
`;
}

// Every layer's weights and biases, then the genome-dependent first-layer scale and
// the (cos, sin) of the turn, which World.setGenome and setOrientation change.
export function packWeights(layers) {
  const offsets = [];
  let size = 0;
  for (const layer of layers) {
    offsets.push({ weight: size, bias: size + layer.weight.length });
    size += layer.weight.length + layer.bias.length;
  }
  offsets.scale = size;
  offsets.turn = size + layers[0].out;
  const packed = new Float32Array(offsets.turn + 2);
  layers.forEach((layer, l) => {
    packed.set(layer.weight, offsets[l].weight);
    packed.set(layer.bias, offsets[l].bias);
  });
  return { packed, offsets };
}

// Pipelines depend only on the world and network shape, so worlds share them.
function kernel(context, world, offsets) {
  const key = JSON.stringify([world.n, world.channels, world.threshold, world.steer, Boolean(world.geneScale),
    world.layers.map((l) => [l.in, l.out, l.relu])]);
  if (!context.kernels.has(key)) {
    const { device } = context;
    const compute = GPUShaderStage.COMPUTE;
    const storage = (type) => ({ visibility: compute, buffer: { type } });
    const layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: compute, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } },
        { binding: 1, ...storage('storage') },
        { binding: 2, ...storage('storage') },
        { binding: 3, ...storage('storage') },
        { binding: 4, ...storage('read-only-storage') },
        { binding: 5, ...storage('read-only-storage') },
        { binding: 6, ...storage('storage') },
      ],
    });
    const module = device.createShaderModule({ code: shaderSource(world, offsets) });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const pipeline = (entryPoint) => device.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint } });
    // Step s reads its update mask and writes its counts at index s, given as a dynamic offset.
    const params = device.createBuffer({ size: MAX_BATCH * context.align, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const indices = new Uint32Array((MAX_BATCH * context.align) / 4);
    for (let s = 0; s < MAX_BATCH; s++) indices[(s * context.align) / 4] = s;
    device.queue.writeBuffer(params, 0, indices);
    const ready = Promise.all(['living', 'update', 'settle'].map(pipeline))
      .then(([living, update, settle]) => ({ living, update, settle }));
    context.kernels.set(key, { layout, params, ready });
  }
  return context.kernels.get(key);
}

export class GpuWorld extends World {
  static async create(context, manifest, model, options) {
    const world = new GpuWorld(context, manifest, model, options);
    await world.ready;
    return world;
  }

  constructor(context, manifest, model, options) {
    super(manifest, model, options);
    this.backend = 'webgpu';
    this.label = 'GPU';
    this.gpu = context;
    this.words = Math.ceil(this.volume / 32);
    this.masks = new Uint32Array(MAX_BATCH * this.words);
    this.rate = 0.5; // steps per millisecond, learnt from each batch
    this.stateDirty = true;
    this.biasDirty = true;
    this.onFallback = null;
    this.pending = Promise.resolve();

    const { device } = context;
    device.pushErrorScope('validation');
    const { packed, offsets } = packWeights(this.layers);
    this.biasOffset = offsets[0].bias;
    this.frameOffset = offsets.scale;
    this.frame = new Float32Array(this.firstScale.length + 2);
    const usage = GPUBufferUsage;
    const buffer = (size, flags) => device.createBuffer({ size, usage: flags });
    const stateBytes = this.state.byteLength;
    this.buffers = {
      state: buffer(stateBytes, usage.STORAGE | usage.COPY_DST | usage.COPY_SRC),
      next: buffer(stateBytes, usage.STORAGE),
      before: buffer(this.volume * 4, usage.STORAGE),
      fire: buffer(this.masks.byteLength, usage.STORAGE | usage.COPY_DST),
      weights: buffer(packed.byteLength, usage.STORAGE | usage.COPY_DST),
      stats: buffer(MAX_BATCH * 8, usage.STORAGE | usage.COPY_DST | usage.COPY_SRC),
      readState: buffer(stateBytes, usage.MAP_READ | usage.COPY_DST),
      readStats: buffer(MAX_BATCH * 8, usage.MAP_READ | usage.COPY_DST),
    };
    device.queue.writeBuffer(this.buffers.weights, 0, packed);
    const shared = kernel(context, this, offsets);
    const binding = (index, resource) => ({ binding: index, resource: { buffer: resource } });
    this.bindGroup = device.createBindGroup({
      layout: shared.layout,
      entries: [
        { binding: 0, resource: { buffer: shared.params, size: 16 } },
        binding(1, this.buffers.state),
        binding(2, this.buffers.next),
        binding(3, this.buffers.before),
        binding(4, this.buffers.fire),
        binding(5, this.buffers.weights),
        binding(6, this.buffers.stats),
      ],
    });
    const created = device.popErrorScope();
    this.ready = Promise.all([shared.ready, created]).then(([pipelines, error]) => {
      if (error) throw new Error(`WebGPU setup failed: ${error.message}`);
      this.pipelines = pipelines;
    });
    this.handleLost = (reason) => this.lose(new Error(`the GPU was lost (${reason?.message || reason?.reason || 'unknown'})`));
    context.listeners.add(this.handleLost);
  }

  // Edits change the CPU copy, which must not race a batch that will overwrite it.
  edit() {
    if (this.busy) throw new Error('wait for idle() before editing a GPU world');
    this.stateDirty = true;
  }

  reseed(seed) { if (this.busy) throw new Error('wait for idle() before reseeding'); super.reseed(seed); }
  setGenome(vector) { if (this.busy) throw new Error('wait for idle() before changing genes'); super.setGenome(vector); this.biasDirty = true; }
  setOrientation(radians) { if (this.busy) throw new Error('wait for idle() before turning'); super.setOrientation(radians); this.biasDirty = true; }
  plant() { this.edit(); super.plant(); }
  adopt(other) { this.edit(); super.adopt(other); this.biasDirty = true; }
  cut(z, y, x, radius) { this.edit(); return super.cut(z, y, x, radius); }
  clearWhere(remove) { this.edit(); return super.clearWhere(remove); }
  step(fire) { this.edit(); return super.step(fire); }
  markDirty() { this.edit(); }

  idle() {
    return this.pending;
  }

  async advance(maxSteps, { budgetMs = Infinity, fire } = {}) {
    if (!this.gpu) return super.advance(maxSteps, { budgetMs, fire });
    if (this.busy) throw new Error('a batch is already running');
    let count = Math.min(maxSteps, MAX_BATCH, fire ? fire.length : Infinity);
    const budgeted = Number.isFinite(budgetMs) ? Math.max(1, Math.floor(this.rate * budgetMs)) : Infinity;
    count = Math.min(count, budgeted);
    if (!(count >= 1)) return { steps: 0, alive: true, finite: true };

    let release;
    this.pending = new Promise((resolve) => { release = resolve; });
    this.busy = true;
    const randomBefore = this.randomState;
    const started = performance.now();
    let result = null;
    try {
      result = await this.run(count, fire);
      // Learn how many steps fit in a budget, from batches that the budget limited.
      if (count === budgeted) {
        const measured = count / Math.max(0.25, performance.now() - started);
        this.rate = 0.5 * this.rate + 0.5 * measured;
      }
    } catch (error) {
      // The copy still holds the last good state: rewind the update order and carry on on the CPU.
      this.randomState = randomBefore;
      this.lose(error);
    } finally {
      this.busy = false;
      release();
    }
    return result ?? super.advance(maxSteps, { budgetMs, fire });
  }

  async run(count, fire) {
    const { device } = this.gpu;
    const { queue } = device;
    const { buffers, words, masks, volume } = this;
    if (this.stateDirty) queue.writeBuffer(buffers.state, 0, this.state);
    if (this.biasDirty) {
      queue.writeBuffer(buffers.weights, this.biasOffset * 4, this.firstBias);
      this.frame.set(this.firstScale);
      this.frame[this.firstScale.length] = this.cosine;
      this.frame[this.firstScale.length + 1] = this.sine;
      queue.writeBuffer(buffers.weights, this.frameOffset * 4, this.frame);
    }
    this.stateDirty = false;
    this.biasDirty = false;

    masks.fill(0, 0, count * words);
    for (let s = 0; s < count; s++) {
      const mask = fire ? fire[s] : this.drawFire();
      const base = s * words;
      for (let v = 0; v < volume; v++) if (mask[v]) masks[base + (v >>> 5)] |= 1 << (v & 31);
    }
    queue.writeBuffer(buffers.fire, 0, masks, 0, count * words);

    const encoder = device.createCommandEncoder();
    encoder.clearBuffer(buffers.stats, 0, count * 8);
    const pass = encoder.beginComputePass();
    const groups = Math.ceil(volume / WORKGROUP);
    const { living, update, settle } = this.pipelines;
    for (let s = 0; s < count; s++) {
      pass.setBindGroup(0, this.bindGroup, [s * this.gpu.align]);
      pass.setPipeline(living);
      pass.dispatchWorkgroups(groups);
      pass.setPipeline(update);
      pass.dispatchWorkgroups(groups);
      pass.setPipeline(settle);
      pass.dispatchWorkgroups(groups);
    }
    pass.end();
    encoder.copyBufferToBuffer(buffers.state, 0, buffers.readState, 0, this.state.byteLength);
    encoder.copyBufferToBuffer(buffers.stats, 0, buffers.readStats, 0, count * 8);
    queue.submit([encoder.finish()]);

    await Promise.all([
      buffers.readState.mapAsync(GPUMapMode.READ),
      buffers.readStats.mapAsync(GPUMapMode.READ, 0, count * 8),
    ]);
    this.state.set(new Float32Array(buffers.readState.getMappedRange()));
    buffers.readState.unmap();
    const stats = new Uint32Array(buffers.readStats.getMappedRange(0, count * 8).slice(0));
    buffers.readStats.unmap();

    // Stop at the first step where the tree died or a value blew up, as the CPU does.
    // Later steps in the batch leave a dead tree empty, so the state is still right.
    let steps = count;
    let alive = true;
    let finite = true;
    for (let s = 0; s < count; s++) {
      alive = stats[2 * s] > 0;
      finite = stats[2 * s + 1] === 0;
      if (!alive || !finite) {
        steps = s + 1;
        break;
      }
    }
    this.steps += steps;
    return { steps, alive, finite };
  }

  // Switch this world to the CPU for good, keeping its tree.
  lose(error) {
    if (!this.gpu) return;
    console.warn('Falling back to the CPU:', error);
    this.gpu.listeners.delete(this.handleLost);
    this.gpu = null;
    this.backend = 'cpu';
    this.label = 'CPU';
    this.onFallback?.(error);
  }

  destroy() {
    this.gpu?.listeners.delete(this.handleLost);
    for (const buffer of Object.values(this.buffers)) buffer.destroy();
    this.gpu = null;
  }
}
