// MorphoVoxel's update rule in plain JavaScript.
//
// This mirrors NeuralCA3D in morphovoxel/model_3d.py exactly: fixed 3D perception
// (identity, three central gradients and a 6-neighbour Laplacian per channel), the
// genome appended to every voxel, a small per-voxel network, a random update mask
// and the living mask. tests/test_web.py checks it against PyTorch.
//
// Two optional parts of that model are supported too. A steered model (`steer`) reads
// each channel's x/y gradients in the frame its style angle turns the tree to; here
// that angle also gets the world's orientation. For a quarter turn the rule is then
// exactly the turned rule (given turned update masks too; see tests/test_web.py). A gene-scaled model
// (`gene_scale`) multiplies its first layer's pre-activation by 1 + gene_scale(genome).
//
// The WebGPU backend in gpu.js extends this class: it keeps this copy of the state
// in sync and reuses everything except the step itself.

export function decode(base64) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

// Same layout as TreeGenome.model_vector: family one-hot, genes, then the style phase.
export function genomeVector(manifest, family, genes, styleSeed) {
  const spec = manifest.genome;
  const vector = new Float32Array(spec.families.length + spec.genes.length + spec.style_features);
  const index = spec.families.indexOf(family);
  if (index < 0) throw new Error(`unknown family ${family}`);
  vector[index] = 1;
  spec.genes.forEach((gene, i) => {
    const value = genes[gene.name] ?? gene.default;
    vector[spec.families.length + i] = Math.min(gene.max, Math.max(gene.min, value));
  });
  const phase = styleSeed * spec.style_phase_scale;
  vector[vector.length - 2] = Math.sin(phase);
  vector[vector.length - 1] = Math.cos(phase);
  return vector;
}

export class World {
  constructor(manifest, model, { seed = 1 } = {}) {
    this.backend = 'cpu';
    this.label = 'CPU';
    this.n = manifest.world;
    this.channels = manifest.channels;
    this.materials = manifest.materials;
    this.seedSize = manifest.seed_size;
    this.threshold = manifest.living_threshold;
    this.volume = this.n ** 3;
    this.fireRate = model.fire_rate;
    this.layers = model.layers.map((layer) => ({ ...layer, weight: decode(layer.weight), bias: decode(layer.bias) }));
    this.perceived = this.channels * 5;
    if (this.layers[0].in < this.perceived || this.layers.at(-1).out !== this.channels) {
      throw new Error('model does not match the world layout');
    }
    this.state = new Float32Array(this.channels * this.volume);
    this.next = new Float32Array(this.channels * this.volume);
    this.before = new Uint8Array(this.volume);
    this.after = new Uint8Array(this.volume);
    this.pool = [new Float32Array(this.volume), new Float32Array(this.volume)];
    this.fire = new Uint8Array(this.volume);
    this.features = new Float32Array(this.perceived);
    this.activations = this.layers.map((layer) => new Float32Array(layer.out));
    this.firstBias = new Float32Array(this.layers[0].out);
    this.steer = Boolean(model.steer);
    this.geneScale = model.gene_scale
      ? { weight: decode(model.gene_scale.weight), bias: decode(model.gene_scale.bias) }
      : null;
    if (this.geneScale && !this.layers[0].relu) throw new Error('gene_scale needs a hidden layer');
    this.firstScale = new Float32Array(this.layers[0].out).fill(1);
    this.styleAngle = 0;
    this.orientation = 0;
    this.cosine = 1;
    this.sine = 0;
    this.steps = 0;
    this.busy = false;
    this.reseed(seed);
    this.setGenome(new Float32Array(this.layers[0].in - this.perceived));
  }

  // The update order comes from a seeded generator (mulberry32), so a growth replays
  // exactly from its seed. Its whole state is one number, so it can move between worlds.
  reseed(seed) {
    this.randomState = seed >>> 0;
  }

  random() {
    this.randomState = (this.randomState + 0x6d2b79f5) >>> 0;
    let t = this.randomState;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  // Which cells update this step: a random fraction `fireRate` of them.
  drawFire(out = this.fire) {
    for (let v = 0; v < this.volume; v++) out[v] = this.random() <= this.fireRate ? 1 : 0;
    return out;
  }

  // The genome is constant across voxels, so fold it into the first layer's bias
  // (and its scale, for gene-scaled models).
  setGenome(vector) {
    const { weight, bias, in: width, out } = this.layers[0];
    if (vector.length !== width - this.perceived) throw new Error('genome has the wrong size');
    for (let o = 0; o < out; o++) {
      let sum = bias[o];
      for (let i = 0; i < vector.length; i++) sum += weight[o * width + this.perceived + i] * vector[i];
      this.firstBias[o] = sum;
    }
    if (this.geneScale) {
      const { weight: scaleWeight, bias: scaleBias } = this.geneScale;
      for (let o = 0; o < out; o++) {
        let sum = 1 + scaleBias[o];
        for (let i = 0; i < vector.length; i++) sum += scaleWeight[o * vector.length + i] * vector[i];
        this.firstScale[o] = sum;
      }
    }
    // The genome ends with the style's (sin, cos); a zero pair means no turn, as in PyTorch.
    const sine = vector[vector.length - 2];
    const cosine = vector[vector.length - 1];
    this.styleAngle = Math.hypot(sine, cosine) > 1e-6 ? Math.atan2(sine, cosine) : 0;
    this.turn();
  }

  // Which way the tree faces, in radians about the trunk (+x towards +y). Only steered
  // models can turn; the genome the network sees stays the same.
  setOrientation(radians) {
    this.orientation = this.steer ? radians : 0;
    this.turn();
  }

  turn() {
    const angle = this.styleAngle + this.orientation;
    this.cosine = Math.cos(angle);
    this.sine = Math.sin(angle);
  }

  // One centred cell with every material channel set, as in morphovoxel/seeding.py.
  plant() {
    this.state.fill(0);
    const n = this.n;
    const low = (n >> 1) - (this.seedSize >> 1);
    for (let z = low; z < low + this.seedSize; z++) {
      for (let y = low; y < low + this.seedSize; y++) {
        for (let x = low; x < low + this.seedSize; x++) {
          const v = (z * n + y) * n + x;
          for (let c = 0; c <= this.materials; c++) this.state[c * this.volume + v] = 1;
        }
      }
    }
    this.steps = 0;
  }

  // Copy another world's tree, step count, genome and update order into this one.
  adopt(other) {
    this.state.set(other.state);
    this.firstBias.set(other.firstBias);
    this.firstScale.set(other.firstScale);
    this.styleAngle = other.styleAngle;
    this.orientation = other.orientation;
    this.turn();
    this.randomState = other.randomState;
    this.steps = other.steps;
  }

  // max_pool3d(occupancy, 3, stride 1, padding 1) > threshold, done separably.
  living(source, out) {
    const n = this.n;
    const [a, b] = this.pool;
    for (let v = 0; v < this.volume; v++) a[v] = source[v];
    const pass = (from, to, stride) => {
      for (let v = 0; v < this.volume; v++) {
        const coordinate = Math.floor(v / stride) % n;
        let m = from[v];
        if (coordinate > 0 && from[v - stride] > m) m = from[v - stride];
        if (coordinate < n - 1 && from[v + stride] > m) m = from[v + stride];
        to[v] = m;
      }
    };
    pass(a, b, 1);
    pass(b, a, n);
    pass(a, b, n * n);
    let count = 0;
    for (let v = 0; v < this.volume; v++) {
      out[v] = b[v] > this.threshold ? 1 : 0;
      count += out[v];
    }
    return count;
  }

  perceive(v) {
    const { n, volume, state, features } = this;
    const x = v % n;
    const y = Math.floor(v / n) % n;
    const z = Math.floor(v / (n * n));
    const sy = n;
    const sz = n * n;
    for (let c = 0; c < this.channels; c++) {
      const o = c * volume + v;
      const s = state[o];
      const xm = x > 0 ? state[o - 1] : 0;
      const xp = x < n - 1 ? state[o + 1] : 0;
      const ym = y > 0 ? state[o - sy] : 0;
      const yp = y < n - 1 ? state[o + sy] : 0;
      const zm = z > 0 ? state[o - sz] : 0;
      const zp = z < n - 1 ? state[o + sz] : 0;
      const f = c * 5;
      features[f] = s;
      const gx = (xp - xm) / 2;
      const gy = (yp - ym) / 2;
      features[f + 1] = this.steer ? this.cosine * gx + this.sine * gy : gx;
      features[f + 2] = this.steer ? this.cosine * gy - this.sine * gx : gy;
      features[f + 3] = (zp - zm) / 2;
      features[f + 4] = xm + xp + ym + yp + zm + zp - 6 * s;
    }
  }

  // Advance one step. `fire` may supply the update mask (used by the tests).
  step(fire) {
    const { volume, channels, state, next, before, after } = this;
    if (!fire) fire = this.drawFire();
    this.living(state, before);
    next.set(state);
    const last = this.layers.length - 1;
    for (let v = 0; v < volume; v++) {
      if (!before[v] || !fire[v]) continue;
      this.perceive(v);
      let input = this.features;
      for (let l = 0; l <= last; l++) {
        const { weight, bias, in: width, out, relu } = this.layers[l];
        const output = this.activations[l];
        const span = l === 0 ? this.perceived : width;
        for (let o = 0; o < out; o++) {
          let sum = l === 0 ? this.firstBias[o] : bias[o];
          const row = o * width;
          for (let i = 0; i < span; i++) sum += weight[row + i] * input[i];
          if (l === 0 && this.geneScale) sum *= this.firstScale[o];
          output[o] = relu && sum < 0 ? 0 : sum;
        }
        input = output;
      }
      for (let c = 0; c < channels; c++) next[c * volume + v] += input[c];
    }
    const alive = this.living(next, after);
    let finite = true;
    for (let v = 0; v < volume; v++) {
      if (before[v] && after[v]) {
        if (finite && !Number.isFinite(next[v])) finite = false;
        continue;
      }
      for (let c = 0; c < channels; c++) next[c * volume + v] = 0;
    }
    this.state = next;
    this.next = state;
    this.steps += 1;
    return { alive: alive > 0, finite };
  }

  // Run up to `maxSteps` steps, stopping early when the tree dies, blows up or the
  // time budget runs out. Both backends share this signature; `fire` (tests only)
  // supplies one update mask per step.
  async advance(maxSteps, { budgetMs = Infinity, fire } = {}) {
    const deadline = performance.now() + budgetMs;
    const limit = fire ? Math.min(maxSteps, fire.length) : maxSteps;
    let steps = 0;
    let result = { alive: true, finite: true };
    while (steps < limit) {
      result = this.step(fire?.[steps]);
      steps += 1;
      if (!result.alive || !result.finite || performance.now() >= deadline) break;
    }
    return { steps, ...result };
  }

  // Resolves once no step is running. Edits must wait for it on the GPU backend.
  idle() {
    return Promise.resolve();
  }

  // Remove every channel inside a sphere, like the dashboard's eraser.
  cut(z, y, x, radius) {
    const n = this.n;
    let removed = 0;
    for (let k = Math.max(0, Math.floor(z - radius)); k <= Math.min(n - 1, Math.ceil(z + radius)); k++) {
      for (let j = Math.max(0, Math.floor(y - radius)); j <= Math.min(n - 1, Math.ceil(y + radius)); j++) {
        for (let i = Math.max(0, Math.floor(x - radius)); i <= Math.min(n - 1, Math.ceil(x + radius)); i++) {
          if ((k - z) ** 2 + (j - y) ** 2 + (i - x) ** 2 > radius * radius) continue;
          const v = (k * n + j) * n + i;
          if (this.state[v] > this.threshold) removed += 1;
          for (let c = 0; c < this.channels; c++) this.state[c * this.volume + v] = 0;
        }
      }
    }
    return removed;
  }

  // Remove every cell where remove(z, y, x) is true.
  clearWhere(remove) {
    const n = this.n;
    let removed = 0;
    for (let v = 0; v < this.volume; v++) {
      const x = v % n;
      const y = Math.floor(v / n) % n;
      const z = Math.floor(v / (n * n));
      if (!remove(z, y, x)) continue;
      if (this.state[v] > this.threshold) removed += 1;
      for (let c = 0; c < this.channels; c++) this.state[c * this.volume + v] = 0;
    }
    return removed;
  }

  // Visible cells: [index, material] where material 1 is trunk/roots, 2 branches, 3 leaves.
  cells(threshold = 0.5) {
    const { volume, state, materials } = this;
    const cells = [];
    for (let v = 0; v < volume; v++) {
      if (!(state[v] > threshold)) continue;
      let best = 0;
      for (let m = 1; m < materials; m++) {
        if (state[(1 + m) * volume + v] > state[(1 + best) * volume + v]) best = m;
      }
      cells.push([v, best]);
    }
    return cells;
  }

  destroy() {}
}
