// Pick where the simulation runs: the visitor's GPU through WebGPU when the browser
// has it and it computes the same numbers as the CPU, otherwise plain JavaScript.

import { World, genomeVector, decode } from './cpu.js';
import { GpuWorld, requestGpu } from './gpu.js';

export { World, GpuWorld, genomeVector, decode, requestGpu };

let gpuContext;
export const gpuContextPromise = () => (gpuContext ??= requestGpu());

// Compare a few GPU steps with the CPU on a busy random state, once per model shape.
// This catches drivers that compile the shader but compute something else.
async function agrees(context, manifest, model) {
  const key = JSON.stringify([Boolean(model.steer), Boolean(model.gene_scale), model.layers.map((layer) => [layer.in, layer.out])]);
  if (!context.checks.has(key)) {
    context.checks.set(key, (async () => {
      const cpu = new World(manifest, model, { seed: 11 });
      const gpu = await GpuWorld.create(context, manifest, model, { seed: 11 });
      try {
        const vector = genomeVector(manifest, manifest.genome.families[0], {}, 42);
        cpu.setGenome(vector);
        gpu.setGenome(vector);
        cpu.setOrientation(0.7); // an angle off the grid, so steering is checked too
        gpu.setOrientation(0.7);
        let s = 12345;
        const noise = () => ((s = Math.imul(s ^ (s >>> 15), 0x2c1b3c6d) + 0x6d2b79f5 >>> 0) / 2 ** 32);
        const { n, volume } = cpu;
        for (let c = 0; c < cpu.channels; c++) {
          for (let v = 0; v < volume; v++) {
            const x = v % n;
            const y = Math.floor(v / n) % n;
            const z = Math.floor(v / (n * n));
            const inside = Math.abs(x - n / 2) < 4 && Math.abs(y - n / 2) < 4 && Math.abs(z - n / 2) < 4;
            cpu.state[c * volume + v] = inside ? noise() : 0;
          }
        }
        gpu.adopt(cpu);
        const fire = Array.from({ length: 3 }, () => cpu.drawFire(new Uint8Array(volume)));
        await cpu.advance(3, { fire });
        const result = await gpu.advance(3, { fire });
        if (!gpu.gpu || result.steps !== 3) return false;
        let worst = 0;
        for (let i = 0; i < cpu.state.length; i++) {
          const gap = Math.abs(cpu.state[i] - gpu.state[i]);
          if (!(gap <= worst)) worst = Number.isNaN(gap) ? Infinity : gap;
        }
        if (worst > 1e-3) console.warn(`WebGPU results differ from the CPU by ${worst}; using the CPU`);
        return worst <= 1e-3;
      } finally {
        gpu.destroy();
      }
    })().catch((error) => {
      console.warn('WebGPU check failed; using the CPU:', error);
      return false;
    }));
  }
  return context.checks.get(key);
}

// backend: 'auto' runs on the GPU when it works, 'cpu' never touches it.
export async function createWorld(manifest, model, { seed = 1, backend = 'auto' } = {}) {
  if (backend !== 'cpu') {
    const context = await gpuContextPromise();
    if (context && !context.lost && (await agrees(context, manifest, model))) {
      try {
        return await GpuWorld.create(context, manifest, model, { seed });
      } catch (error) {
        console.warn('Could not start the GPU world; using the CPU:', error);
      }
    }
  }
  return new World(manifest, model, { seed });
}

// Whether WebGPU can be used here, and the GPU's name when the browser shares it.
export async function gpuSupport(manifest, model) {
  if (!globalThis.navigator?.gpu) return { ok: false, reason: 'This browser does not support WebGPU.' };
  const context = await gpuContextPromise();
  if (!context) return { ok: false, reason: 'The browser has WebGPU but did not give this page a GPU.' };
  if (context.lost) return { ok: false, reason: 'The GPU stopped responding. Reload the page to try again.' };
  if (!(await agrees(context, manifest, model))) return { ok: false, reason: 'This GPU gave different numbers from the CPU, so the CPU is used.' };
  return { ok: true, name: context.name };
}
