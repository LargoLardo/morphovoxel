import './style.css';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { World, createWorld, genomeVector, gpuSupport } from './nca/index.js';

const $ = (id) => document.getElementById(id);
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

const FAMILIES = {
  branching: ['Branching', 'Rounded, forked crown'],
  weeping: ['Weeping', 'Drooping branches'],
  conifer: ['Conifer', 'Narrow and pointed'],
  broad_canopy: ['Broad canopy', 'Wide, flat crown'],
};
const GENE_TEXT = {
  height: ['Height', 'How tall the tree grows.'],
  canopy_spread: ['Canopy spread', 'How wide the leaves spread.'],
  branch_length: ['Branch length', 'How far the branches reach.'],
  branch_inclination: ['Branch angle', 'How steeply the branches rise.'],
  trunk_thickness: ['Trunk thickness', 'How thick the trunk grows.'],
  branch_density: ['Branch density', 'How many branches grow.'],
  asymmetry: ['Asymmetry', 'Pushes the crown off-centre.'],
  root_canopy_allocation: ['Roots vs crown', 'Lower grows more roots, higher more crown.'],
  light_tropism: ['Light tropism', 'How strongly the tree leans toward light.'],
};
const MAIN_GENES = ['height', 'canopy_spread', 'branch_length', 'branch_inclination'];
const COLORS = ['#6d4c41', '#6d4c41', '#c8a27c', '#5cb85c'];
const SPEEDS = { slow: 6, normal: 24, fast: 96, max: Infinity };
const GROW_STEPS = 48;
const SETTLE_STEPS = 96;
const BUDGET_MS = 12; // longest a CPU frame or a GPU batch should take
const PHASES = {
  loading: 'Loading…',
  growing: 'Growing from one cell',
  grown: 'Grown',
  healing: 'Regrowing after the cut',
  regrew: 'Grew back',
  partly: 'Partly grew back',
  lost: 'Did not grow back',
  remodeling: 'Remodelling to the new genes',
  paused: 'Paused',
  died: 'Nothing left alive',
};
const COMPUTE_KEY = 'morphovoxel.compute';

const app = {
  manifest: null,
  family: 'branching',
  genes: {},
  style: 42,
  facing: 0, // degrees about the trunk; only steered models can turn
  seed: randomSeed(),
  speed: 'normal',
  playing: true,
  cutting: false,
  cutRadius: 2,
  faint: false,
  geneMode: 'regrow',
  backend: chosenBackend(),
  support: null,
  worlds: {},
  editWorlds: {},
  world: null,
  choosing: 0,
  token: 0,
  stepping: false,
  fastForward: 0,
  phase: 'loading',
  phaseStep: 0,
  needsRender: true,
  meter: { steps: 0, since: performance.now(), rate: 0 },
};

function randomSeed() {
  return Math.floor(Math.random() * 2 ** 31);
}

// ?compute=cpu forces the CPU for this visit; otherwise the visitor's last choice.
function chosenBackend() {
  const query = new URLSearchParams(location.search).get('compute');
  if (query === 'cpu') return 'cpu';
  if (query === 'gpu') return 'auto';
  try {
    return localStorage.getItem(COMPUTE_KEY) === 'cpu' ? 'cpu' : 'auto';
  } catch {
    return 'auto';
  }
}

const formatGene = (value) => (value > 0 ? '+' : value < 0 ? '−' : '') + Math.abs(value).toFixed(2);
const escapeHtml = (text) => text.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

function trainedGenes() {
  const trained = new Set(Object.values(app.manifest.models).flatMap((model) => model.trained_genes));
  return app.manifest.genome.genes.filter((gene) => trained.has(gene.name));
}

// ---------------------------------------------------------------- help tips

function helpButton(id, label, text) {
  return `<button type="button" class="help" aria-label="${escapeHtml(label)}" aria-describedby="${id}" aria-controls="${id}" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="${id}">${text}</span>`;
}

// "?" buttons open their tip on hover, focus or tap; tapping pins it until the next tap.
function setupTips() {
  let open = null;
  let pinned = false;
  const tipFor = (button) => document.getElementById(button.getAttribute('aria-controls'));
  const helpOf = (target) => target?.closest?.('.help');
  const insideTip = (target) => Boolean(target?.closest?.('.tip-text.open'));
  const place = (button, tip) => {
    const box = button.getBoundingClientRect();
    const gutter = 16;
    tip.style.left = '0px';
    tip.style.top = '0px';
    const { offsetWidth: width, offsetHeight: height } = tip;
    const left = Math.max(gutter, Math.min(box.left + box.width / 2 - width / 2, innerWidth - gutter - width));
    let top = box.bottom + 8;
    if (top + height > innerHeight - gutter && box.top - 8 - height >= gutter) top = box.top - 8 - height;
    tip.style.left = `${Math.round(left)}px`;
    tip.style.top = `${Math.round(top)}px`;
  };
  const close = () => {
    if (!open) return;
    tipFor(open)?.classList.remove('open');
    open.setAttribute('aria-expanded', 'false');
    open = null;
    pinned = false;
  };
  const show = (button, pin = false) => {
    if (open !== button) close();
    const tip = tipFor(button);
    if (!tip || !tip.textContent.trim()) return;
    tip.classList.add('open');
    button.setAttribute('aria-expanded', 'true');
    open = button;
    pinned = pinned || pin;
    place(button, tip);
  };
  document.addEventListener('pointerover', (event) => {
    const button = helpOf(event.target);
    if (button && event.pointerType === 'mouse') show(button);
  });
  document.addEventListener('pointerout', (event) => {
    if (!open || pinned || event.pointerType !== 'mouse' || document.activeElement === open) return;
    const { target: from, relatedTarget: to } = event;
    if ((helpOf(from) === open || insideTip(from)) && helpOf(to) !== open && !insideTip(to)) close();
  });
  document.addEventListener('focusin', (event) => {
    const button = helpOf(event.target);
    if (button) show(button);
    else if (open && !insideTip(event.target)) close();
  });
  document.addEventListener('focusout', (event) => {
    if (event.target === open && !pinned) close();
  });
  document.addEventListener('click', (event) => {
    const button = helpOf(event.target);
    if (!button) return;
    event.preventDefault();
    if (button === open && pinned) close();
    else show(button, true);
  });
  document.addEventListener('pointerdown', (event) => {
    if (open && !helpOf(event.target) && !insideTip(event.target)) close();
  });
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape' || !open) return;
    const button = open;
    close();
    button.focus();
  });
  const reposition = () => open && place(open, tipFor(open));
  addEventListener('scroll', reposition, { passive: true });
  addEventListener('resize', reposition);
}

// ---------------------------------------------------------------- link state

function readHash() {
  const params = new URLSearchParams(location.hash.slice(1));
  if (FAMILIES[params.get('tree')] && app.manifest.models[params.get('tree')]) app.family = params.get('tree');
  for (const gene of trainedGenes()) {
    const value = Number.parseFloat(params.get(gene.name));
    if (Number.isFinite(value)) app.genes[gene.name] = Math.min(gene.max, Math.max(gene.min, value));
  }
  const style = Number.parseInt(params.get('style'), 10);
  if (Number.isInteger(style) && style >= 0 && style < 2 ** 31) app.style = style;
  const facing = Number.parseInt(params.get('facing'), 10);
  if (Number.isInteger(facing)) app.facing = ((facing % 360) + 360) % 360;
  const seed = Number.parseInt(params.get('seed'), 10);
  if (Number.isInteger(seed) && seed >= 0 && seed < 2 ** 32) app.seed = seed;
  const step = Number.parseInt(params.get('step'), 10);
  if (Number.isInteger(step) && step > 0) app.startAt = Math.min(step, 4096);
  if (SPEEDS[params.get('speed')]) {
    app.speed = params.get('speed');
    document.querySelector(`input[name="speed"][value="${app.speed}"]`).checked = true;
  }
}

function writeHash() {
  const params = new URLSearchParams({ tree: app.family });
  for (const gene of trainedGenes()) {
    const value = app.genes[gene.name] ?? gene.default;
    if (value !== gene.default) params.set(gene.name, value.toFixed(2));
  }
  params.set('style', app.style);
  if (app.facing) params.set('facing', app.facing);
  params.set('seed', app.seed);
  history.replaceState(null, '', `#${params}`);
}

// ---------------------------------------------------------------- simulation

const vector = () => genomeVector(app.manifest, app.family, app.genes, app.style);

// The genes and which way the tree faces, which every regrow and remodel applies.
function configure(world) {
  world.setGenome(vector());
  world.setOrientation((app.facing * Math.PI) / 180);
}

// Each tree has a growth network and may have an edit network of the same shape, trained
// on gene changes to grown trees. A tree grows from a seed with the first and remodels with
// the second: the growth network barely remodels, and the edit network grows worse trees.
const modelFor = (family, role) => (role === 'edit' ? app.manifest.models[family].edit : app.manifest.models[family]);

function startWorld(family, role) {
  return createWorld(app.manifest, modelFor(family, role), { seed: app.seed, backend: app.backend })
    .then((world) => {
      world.role = role;
      world.onFallback = () => fellBack(world);
      return world;
    });
}

function worldFor(family) {
  app.worlds[family] ??= startWorld(family, 'grow');
  return app.worlds[family];
}

function editWorldFor(family) {
  app.editWorlds[family] ??= startWorld(family, 'edit');
  return app.editWorlds[family];
}

// Hand the current tree, its step count and update order to the other network.
async function switchNetwork(role) {
  if ((app.world.role ?? 'grow') === role || (role === 'edit' && !app.manifest.models[app.family].edit)) return;
  const ticket = ++app.choosing;
  const next = await (role === 'edit' ? editWorldFor(app.family) : worldFor(app.family));
  const current = app.world;
  await current.idle();
  await next.idle();
  if (ticket !== app.choosing) return;
  next.adopt(current);
  app.world = next;
  app.token += 1;
  showCompute();
}

// Make `family` current. Resolves false if a later choice overtook this one.
async function useFamily(family) {
  app.family = family;
  const ticket = ++app.choosing;
  const world = await worldFor(family);
  if (ticket !== app.choosing) return false;
  if (app.world && app.world !== world) await app.world.idle();
  if (ticket !== app.choosing) return false;
  app.world = world;
  showCompute();
  describeModel();
  return true;
}

// Run an edit once no step is in flight. On the GPU a batch overwrites the CPU copy
// of the state when it lands, so edits must wait for it.
async function edit(change) {
  for (;;) {
    const world = app.world;
    await world.idle();
    if (world === app.world && !world.busy) {
      app.token += 1;
      app.fastForward = 0;
      return change(world);
    }
  }
}

async function plant({ newSeed = false } = {}) {
  if (newSeed) app.seed = randomSeed();
  await switchNetwork('grow');
  await edit((world) => {
    world.reseed(app.seed);
    configure(world);
    world.plant();
  });
  $('growth-seed').value = app.seed;
  hideNotice();
  setPhase('growing');
  setPlaying(true);
  rebuild();
}

async function applyGenes() {
  if (app.geneMode === 'remodel' && app.world.steps > 0 && app.phase !== 'died') {
    await switchNetwork('edit');
    await edit(configure);
    setPhase('remodeling');
    setPlaying(true);
  } else {
    await plant();
  }
  writeHash();
}

async function runSteps(steps) {
  const world = app.world;
  const token = app.token;
  app.stepping = true;
  try {
    const result = await world.advance(steps, { budgetMs: BUDGET_MS });
    app.meter.steps += result.steps;
    // An edit or a new tree arrived while the steps ran: it has redrawn and set the phase.
    if (world !== app.world || token !== app.token) return;
    afterSteps(result);
  } catch (error) {
    console.error(error);
    setPlaying(false);
    showNotice(`The simulation stopped with an error (${error.message}). Plant again to restart it.`);
  } finally {
    app.stepping = false;
  }
}

function afterSteps({ alive, finite }) {
  const world = app.world;
  if (!alive || !finite) {
    app.fastForward = 0;
    setPlaying(false);
    const cut = app.phase === 'healing';
    setPhase('died');
    showNotice(!finite
      ? 'The cell states grew without bound, so the run was stopped.'
      : cut
        ? 'Every living cell was cut away, so there is nothing left to regrow from.'
        : 'This seed lost its last living cell in its first steps, so it cannot grow back. It happens now and then, most often for Branching.');
    rebuild();
    return;
  }
  const since = world.steps - app.phaseStep;
  if (app.phase === 'growing' && since >= GROW_STEPS) setPhase('grown');
  else if (app.phase === 'remodeling' && since >= SETTLE_STEPS) setPhase('grown');
  else if (app.phase === 'healing' && since >= SETTLE_STEPS) setPhase(healOutcome());
  rebuild();
}

function setPhase(phase) {
  app.phase = phase;
  app.phaseStep = app.world?.steps ?? 0;
  updateStatus();
}

function setPlaying(playing) {
  app.playing = playing;
  const button = $('play');
  button.classList.toggle('paused', !playing);
  button.setAttribute('aria-label', playing ? 'Pause' : 'Play');
  button.title = playing ? 'Pause (Space)' : 'Play (Space)';
  $('play-label').textContent = playing ? 'Pause' : 'Play';
  updateStatus();
}

function updateStatus() {
  const phase = !app.playing && app.phase !== 'died' && app.phase !== 'loading' ? 'paused' : app.phase;
  const chip = $('status');
  if (chip.dataset.phase !== phase) {
    chip.dataset.phase = phase;
    chip.textContent = PHASES[phase];
  }
}

function showNotice(text) {
  $('notice-text').textContent = text;
  $('notice').hidden = false;
}

function hideNotice() {
  $('notice').hidden = true;
}

// ---------------------------------------------------------------- where it runs

function showCompute() {
  const world = app.world;
  if (!world) return;
  const onGpu = world.backend === 'webgpu';
  const badge = $('compute-badge');
  badge.dataset.backend = onGpu ? 'gpu' : 'cpu';
  badge.textContent = onGpu ? 'GPU' : 'CPU';
  const name = app.support?.name ? ` (${app.support.name})` : '';
  const why = app.backend === 'cpu'
    ? ' You chose the CPU in Settings.'
    : app.support && !app.support.ok ? ` ${app.support.reason}` : '';
  $('compute-tip').textContent = onGpu
    ? `Running on your graphics card with WebGPU${name}. Nothing runs on a server.`
    : `Running in JavaScript on your processor.${why} Nothing runs on a server.`;

  const unsupported = Boolean(app.support && !app.support.ok);
  const gpuChoice = document.querySelector('input[name="compute"][value="auto"]');
  gpuChoice.disabled = unsupported;
  document.querySelector(`input[name="compute"][value="${onGpu ? 'auto' : 'cpu'}"]`).checked = true;
  $('compute-note').textContent = onGpu
    ? (app.support?.name ? `On your GPU: ${app.support.name}.` : 'On your GPU.')
    : unsupported ? app.support.reason : '';
  updateCounter();
}

async function setBackend(choice) {
  if (choice === app.backend && app.world?.backend === (choice === 'cpu' ? 'cpu' : 'webgpu')) return;
  app.backend = choice;
  try {
    localStorage.setItem(COMPUTE_KEY, choice);
  } catch {
    // Private windows may refuse storage; the choice still holds for this visit.
  }
  const ticket = ++app.choosing;
  const role = app.world.role ?? 'grow';
  const fresh = await createWorld(app.manifest, modelFor(app.family, role), { seed: app.seed, backend: choice });
  fresh.role = role;
  fresh.onFallback = () => fellBack(fresh);
  const old = app.world;
  await old.idle();
  if (ticket !== app.choosing) return fresh.destroy();
  // Carry the tree, its step count and its update order across, so growth continues.
  fresh.adopt(old);
  const stale = [...Object.values(app.worlds), ...Object.values(app.editWorlds)];
  app.worlds = role === 'grow' ? { [app.family]: Promise.resolve(fresh) } : {};
  app.editWorlds = role === 'edit' ? { [app.family]: Promise.resolve(fresh) } : {};
  app.world = fresh;
  app.token += 1;
  for (const promise of stale) promise.then((world) => world.destroy());
  if (choice === 'auto' && fresh.backend !== 'webgpu') toast('WebGPU is not available here, so it stays on the CPU.');
  showCompute();
  rebuild();
}

function fellBack(world) {
  if (world !== app.world) return;
  toast('The GPU stopped responding, so the tree carries on on the CPU.');
  showCompute();
}

// ---------------------------------------------------------------- drawing

const stage = $('stage');
const canvas = $('view');
let renderer;
let flat;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
} catch {
  flat = canvas.getContext('2d');
}

const n = 16;
const half = (n - 1) / 2;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 400);
const controls = renderer ? new OrbitControls(camera, canvas) : null;
const mesh = new THREE.InstancedMesh(
  new THREE.BoxGeometry(0.92, 0.92, 0.92),
  new THREE.MeshStandardMaterial({ roughness: 0.82, metalness: 0 }),
  n ** 3,
);
const instanceVoxel = new Int32Array(n ** 3);
const brush = new THREE.Mesh(
  new THREE.SphereGeometry(1, 24, 16),
  new THREE.MeshBasicMaterial({ color: 0xd9483b, transparent: true, opacity: 0.22, depthWrite: false }),
);
const disc = new THREE.Mesh(new THREE.CircleGeometry(7.5, 64), new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.5 }));

if (renderer) {
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8170, 1.9));
  const sun = new THREE.DirectionalLight(0xffffff, 2.4);
  sun.position.set(9, 20, 12);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  Object.assign(sun.shadow.camera, { left: -13, right: 13, top: 13, bottom: -13, near: 1, far: 60 });
  sun.shadow.bias = -0.0008;
  sun.shadow.radius = 3;
  scene.add(sun);
  const fill = new THREE.DirectionalLight(0xffffff, 0.6);
  fill.position.set(-12, 6, -8);
  scene.add(fill);

  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.count = 0;
  mesh.frustumCulled = false;
  scene.add(mesh);

  disc.rotation.x = -Math.PI / 2;
  disc.position.y = -half - 0.5;
  scene.add(disc);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.ShadowMaterial({ opacity: 0.18 }));
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -half - 0.49;
  ground.receiveShadow = true;
  scene.add(ground);

  brush.visible = false;
  scene.add(brush);

  controls.enableDamping = !reducedMotion;
  controls.dampingFactor = 0.08;
  controls.minDistance = 12;
  controls.maxDistance = 90;
  controls.maxPolarAngle = Math.PI * 0.55;
  controls.autoRotateSpeed = 0.9;
  controls.addEventListener('change', () => { app.needsRender = true; });
  let resume;
  controls.addEventListener('start', () => {
    controls.autoRotate = false;
    clearTimeout(resume);
  });
  controls.addEventListener('end', () => {
    clearTimeout(resume);
    resume = setTimeout(() => { controls.autoRotate = $('autorotate').checked; }, 6000);
  });
  themeColors();
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', themeColors);
}

function themeColors() {
  const style = getComputedStyle(document.documentElement);
  disc.material.color.set(style.getPropertyValue('--stage-floor').trim() || '#dfe1da');
  app.needsRender = true;
}

function recenter() {
  if (!controls) return;
  const aspect = camera.aspect;
  const vertical = THREE.MathUtils.degToRad(camera.fov);
  const horizontal = 2 * Math.atan(Math.tan(vertical / 2) * aspect);
  const distance = 10.4 / Math.sin(Math.min(vertical, horizontal) / 2);
  const elevation = THREE.MathUtils.degToRad(16);
  const azimuth = THREE.MathUtils.degToRad(35);
  controls.target.set(0, -1.4, 0);
  camera.position.set(
    distance * Math.cos(elevation) * Math.sin(azimuth),
    -1.4 + distance * Math.sin(elevation),
    distance * Math.cos(elevation) * Math.cos(azimuth),
  );
  controls.update();
  app.needsRender = true;
}

let framed = false;

function resize() {
  const { width, height } = stage.getBoundingClientRect();
  if (!width || !height) return;
  if (renderer) {
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    if (!framed) recenter();
    framed = true;
  } else {
    canvas.width = Math.round(width * devicePixelRatio);
    canvas.height = Math.round(height * devicePixelRatio);
    drawFlat();
  }
  app.needsRender = true;
}

const hash = (v) => {
  let h = Math.imul(v ^ 0x9e3779b9, 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};

const matrix = new THREE.Matrix4();
const color = new THREE.Color();
let lastLabel = '';
let cellCount = 0;

function rebuild() {
  const world = app.world;
  if (!world) return;
  const cells = world.cells(app.faint ? 0.1 : 0.5);
  const counts = [0, 0, 0, 0];
  if (renderer) {
    cells.forEach(([v, material], i) => {
      const x = v % n;
      const y = Math.floor(v / n) % n;
      const z = Math.floor(v / (n * n));
      const scale = 0.6 + 0.4 * Math.min(1, world.state[v]);
      matrix.makeScale(scale, scale, scale).setPosition(x - half, half - z, y - half);
      mesh.setMatrixAt(i, matrix);
      color.set(COLORS[material]).multiplyScalar(0.9 + 0.18 * hash(v));
      mesh.setColorAt(i, color);
      instanceVoxel[i] = v;
      counts[material] += 1;
    });
    mesh.count = cells.length;
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.computeBoundingSphere();
  } else {
    for (const [, material] of cells) counts[material] += 1;
    drawFlat();
  }
  cellCount = cells.length;
  updateCounter();
  const label = `${FAMILIES[app.family][0]} tree: ${cellCount} cells, ${counts[0] + counts[1]} trunk and roots, ${counts[2]} branches, ${counts[3]} leaves.`;
  if (label !== lastLabel) {
    canvas.setAttribute('aria-label', label);
    lastLabel = label;
  }
  app.needsRender = true;
}

function updateCounter() {
  if (!app.world) return;
  const parts = [`step ${app.world.steps.toLocaleString()}`, `${cellCount} cells`];
  const fast = (app.speed === 'max' && app.playing) || app.fastForward > app.world.steps;
  if (fast && app.meter.rate > 0) parts.push(`${Math.round(app.meter.rate).toLocaleString()} steps/s`);
  $('counter').textContent = parts.join(' · ');
}

// Front view as pixel art: used for the tree-type thumbnails and when WebGL is off.
function drawProjection(context, world, size, threshold = 0.5, crop = false) {
  const cells = new Map(world.cells(threshold));
  let [left, top, extent] = [0, 0, n];
  if (crop && cells.size) {
    const xs = [...cells.keys()].map((v) => v % n);
    const zs = [...cells.keys()].map((v) => Math.floor(v / (n * n)));
    extent = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...zs) - Math.min(...zs)) + 3;
    left = (Math.min(...xs) + Math.max(...xs) + 1 - extent) / 2;
    top = (Math.min(...zs) + Math.max(...zs) + 1 - extent) / 2;
  }
  const scale = size / extent;
  context.clearRect(0, 0, size, size);
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      for (let y = n - 1; y >= 0; y--) {
        const v = (z * n + y) * n + x;
        if (!cells.has(v)) continue;
        color.set(COLORS[cells.get(v)]).multiplyScalar(1 - 0.035 * (n - 1 - y));
        context.fillStyle = `#${color.getHexString()}`;
        const px = Math.round((x - left) * scale);
        const pz = Math.round((z - top) * scale);
        context.fillRect(px, pz, Math.round((x - left + 1) * scale) - px, Math.round((z - top + 1) * scale) - pz);
        break;
      }
    }
  }
}

function drawFlat() {
  if (!flat || !app.world) return;
  const size = Math.min(canvas.width, canvas.height) * 0.8;
  const image = document.createElement('canvas');
  image.width = image.height = n;
  drawProjection(image.getContext('2d'), app.world, n, app.faint ? 0.1 : 0.5);
  flat.clearRect(0, 0, canvas.width, canvas.height);
  flat.imageSmoothingEnabled = false;
  flat.drawImage(image, (canvas.width - size) / 2, (canvas.height - size) / 2, size, size);
}

// ---------------------------------------------------------------- cutting

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let dragging = false;
let lastCut = -1;

function pick(event) {
  if (!renderer || !mesh.count) return null;
  const rect = canvas.getBoundingClientRect();
  pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
  const hit = raycaster.intersectObject(mesh, false)[0];
  return hit ? instanceVoxel[hit.instanceId] : null;
}

function voxelPosition(v) {
  return [Math.floor(v / (n * n)), Math.floor(v / n) % n, v % n];
}

const liveCells = (world) => world.cells(0.5).length;

// Compare the tree after healing with the tree before the first cut.
function healOutcome() {
  const now = liveCells(app.world);
  if (now >= app.cut.before * 0.9) return 'regrew';
  return now > app.cut.after + Math.max(3, (app.cut.before - app.cut.after) * 0.2) ? 'partly' : 'lost';
}

function afterCut(removed, before) {
  if (!removed) return;
  hideNotice();
  if (app.phase !== 'healing') app.cut = { before, after: 0 };
  app.cut.after = liveCells(app.world);
  setPhase('healing');
  setPlaying(true);
  rebuild();
}

async function cutAt(event) {
  const v = pick(event);
  if (v === null || v === lastCut) return;
  lastCut = v;
  const [z, y, x] = voxelPosition(v);
  let before = 0;
  const removed = await edit((world) => {
    before = liveCells(world);
    return world.cut(z, y, x, app.cutRadius);
  });
  afterCut(removed, before);
}

function setCutting(on) {
  app.cutting = on;
  $('cut').setAttribute('aria-pressed', String(on));
  stage.classList.toggle('cutting', on);
  if (controls) controls.enableRotate = !on;
  brush.visible = false;
  $('hint').textContent = on
    ? 'Drag across the tree to cut it · press Cut again to turn it'
    : 'Drag to turn · scroll or pinch to zoom';
  app.needsRender = true;
}

canvas.addEventListener('pointerdown', (event) => {
  if (!app.cutting || event.button !== 0) return;
  dragging = true;
  lastCut = -1;
  canvas.setPointerCapture(event.pointerId);
  cutAt(event);
});
canvas.addEventListener('pointermove', (event) => {
  if (!app.cutting) return;
  const v = pick(event);
  brush.visible = v !== null;
  if (v !== null) {
    const [z, y, x] = voxelPosition(v);
    brush.position.set(x - half, half - z, y - half);
    brush.scale.setScalar(app.cutRadius + 0.5);
  }
  app.needsRender = true;
  if (dragging) cutAt(event);
});
const stopDrag = () => { dragging = false; };
canvas.addEventListener('pointerup', stopDrag);
canvas.addEventListener('pointercancel', stopDrag);
canvas.addEventListener('pointerleave', () => { brush.visible = false; app.needsRender = true; });

async function quickCut(kind) {
  let before = 0;
  const removed = await edit((world) => {
    const cells = world.cells(0.1).map(([v]) => voxelPosition(v));
    if (!cells.length) return 0;
    const top = Math.min(...cells.map(([z]) => z));
    const bottom = Math.max(...cells.map(([z]) => z));
    const centre = n >> 1;
    before = liveCells(world);
    return kind === 'top'
      ? world.clearWhere((z) => z < top + Math.ceil((bottom - top + 1) * 0.3))
      : world.clearWhere((z, y, x) => x > centre);
  });
  afterCut(removed, before);
}

// ---------------------------------------------------------------- controls

function buildFamilies() {
  const group = $('families');
  for (const [family, [label, blurb]] of Object.entries(FAMILIES)) {
    if (!app.manifest.models[family]) continue;
    const option = document.createElement('label');
    option.className = 'family';
    option.innerHTML = `<input type="radio" name="family" value="${family}"><span class="option"><canvas width="96" height="96" aria-hidden="true"></canvas><span><strong>${label}</strong><small>${blurb}</small></span></span>`;
    const input = option.querySelector('input');
    input.checked = family === app.family;
    input.addEventListener('change', async () => {
      if (!(await useFamily(family))) return;
      await plant();
      writeHash();
    });
    group.append(option);
  }
}

function geneField(gene) {
  const [label, hint] = GENE_TEXT[gene.name] ?? [gene.label, ''];
  const id = `gene-${gene.name}`;
  const field = document.createElement('div');
  field.className = 'field';
  field.innerHTML = `<div class="field-row"><span class="label-row"><label for="${id}">${label}</label>${hint ? helpButton(`${id}-tip`, `About ${label.toLowerCase()}`, hint) : ''}</span><output for="${id}" id="${id}-value"></output></div>
    <input type="range" id="${id}" min="${gene.min}" max="${gene.max}" step="0.05">`;
  const input = field.querySelector('input');
  input.addEventListener('input', () => {
    app.genes[gene.name] = Number(input.value);
    showGene(gene);
  });
  input.addEventListener('change', applyGenes);
  return field;
}

function showGene(gene) {
  const input = $(`gene-${gene.name}`);
  const value = app.genes[gene.name] ?? gene.default;
  input.value = value;
  const text = formatGene(value);
  $(`gene-${gene.name}-value`).textContent = text;
  input.setAttribute('aria-valuetext', text);
}

function buildGenes() {
  for (const gene of trainedGenes()) {
    $(MAIN_GENES.includes(gene.name) ? 'genes-main' : 'genes-more').append(geneField(gene));
    showGene(gene);
  }
  $('style').value = app.style;
  showFacing();
}

function showAllGenes() {
  trainedGenes().forEach(showGene);
  $('style').value = app.style;
  showFacing();
}

function showFacing() {
  $('facing').value = app.facing;
  $('facing-value').textContent = `${app.facing}°`;
  $('facing').setAttribute('aria-valuetext', `${app.facing} degrees`);
}

function describeModel() {
  const model = app.manifest.models[app.family];
  $('facing-field').hidden = !model.steer;
  const scale = model.gene_scale ? model.layers[0].out * (model.layers[0].in - app.manifest.channels * 5 + 1) : 0;
  const weights = model.layers.reduce((sum, layer) => sum + layer.in * layer.out + layer.out, scale);
  const shape = [model.layers[0].in, ...model.layers.map((layer) => layer.out)].join(' → ');
  const bench = model.benchmark;
  const facts = [
    ['Network', `${shape} per cell, ${weights.toLocaleString()} weights`],
    ['Updates', `${Math.round(model.fire_rate * 100)}% of cells per step`],
    ['Training run', model.run],
    ['Checkpoint', `${model.checkpoint} · ${model.sha256.slice(0, 12)}`],
  ];
  if (bench) {
    facts.push(['Shape match', bench.base_iou.toFixed(2)]);
    facts.push(['Gene response', `${bench.gene_response.toFixed(2)} (goal 0.70)`]);
    facts.push(['Seeds that died', `${bench.dead} of ${bench.growths}`]);
  }
  if (model.edit?.live_edit != null) {
    facts.push(['Remodelling', `${model.edit.live_edit.toFixed(2)} of changed voxels right (goal 0.70), with its edit network`]);
  }
  $('model-facts').replaceChildren(...facts.flatMap(([term, value]) => {
    const dt = document.createElement('dt');
    const dd = document.createElement('dd');
    dt.textContent = term;
    dd.textContent = value;
    return [dt, dd];
  }));
}

function buildResults() {
  const bar = (value, goal) => `<span class="bar" aria-hidden="true"><i style="width:${Math.round(value * 100)}%"></i><b style="left:${goal * 100}%"></b></span>`;
  const rows = Object.entries(FAMILIES).filter(([family]) => app.manifest.models[family]?.benchmark).map(([family, [label]]) => {
    const bench = app.manifest.models[family].benchmark;
    return `<tr><th scope="row">${label}</th>
      <td class="num-cell">${bench.base_iou.toFixed(2)}${bar(bench.base_iou, 0.9)}</td>
      <td class="num-cell">${bench.gene_response.toFixed(2)}${bar(bench.gene_response, 0.7)}</td>
      <td class="num-cell">${bench.dead} of ${bench.growths}</td></tr>`;
  });
  $('results-body').innerHTML = rows.join('');
}

// Grow each tree type briefly off-screen on the CPU and draw it on its card.
function drawThumbnails() {
  const queue = [...document.querySelectorAll('.family')];
  const next = () => {
    const option = queue.shift();
    if (!option) return;
    const family = option.querySelector('input').value;
    const world = new World(app.manifest, app.manifest.models[family], { seed: 7 });
    world.setGenome(genomeVector(app.manifest, family, {}, app.manifest.genome.default_style_seed));
    world.plant();
    for (let i = 0; i < GROW_STEPS && world.step().alive; i++);
    const thumbnail = option.querySelector('canvas');
    drawProjection(thumbnail.getContext('2d'), world, thumbnail.width, 0.5, true);
    setTimeout(next, 0);
  };
  setTimeout(next, 50);
}

let toastTimer;
function toast(text) {
  let element = document.querySelector('.toast');
  if (!element) {
    element = document.createElement('div');
    element.className = 'toast';
    element.setAttribute('role', 'status');
    document.body.append(element);
  }
  element.textContent = text;
  element.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => element.classList.remove('show'), 2600);
}

function bindControls() {
  const regrow = async () => { await plant({ newSeed: true }); writeHash(); };
  $('play').addEventListener('click', () => {
    if (app.phase === 'died') return regrow();
    setPlaying(!app.playing);
  });
  $('regrow').addEventListener('click', regrow);
  $('cut').addEventListener('click', () => setCutting(!app.cutting));
  $('recenter').addEventListener('click', recenter);
  $('share').addEventListener('click', async () => {
    writeHash();
    try {
      await navigator.clipboard.writeText(location.href);
      toast('Link copied. It regrows this exact tree.');
    } catch {
      toast('Copy the link from the address bar to share this tree.');
    }
  });
  $('notice-action').addEventListener('click', regrow);
  $('cut-top').addEventListener('click', () => quickCut('top'));
  $('cut-side').addEventListener('click', () => quickCut('side'));
  $('randomize').addEventListener('click', () => {
    for (const gene of trainedGenes()) app.genes[gene.name] = Math.round((Math.random() * 2 - 1) * 20) / 20;
    app.style = randomSeed();
    showAllGenes();
    applyGenes();
  });
  $('reset-genes').addEventListener('click', () => {
    app.genes = {};
    app.style = app.manifest.genome.default_style_seed;
    app.facing = 0;
    showAllGenes();
    applyGenes();
  });
  $('facing').addEventListener('input', () => {
    app.facing = Number($('facing').value);
    showFacing();
  });
  $('facing').addEventListener('change', applyGenes);
  $('shuffle-style').addEventListener('click', () => {
    app.style = randomSeed();
    $('style').value = app.style;
    applyGenes();
  });
  $('style').addEventListener('change', () => {
    const value = Number.parseInt($('style').value, 10);
    if (Number.isInteger(value) && value >= 0 && value < 2 ** 31) app.style = value;
    $('style').value = app.style;
    applyGenes();
  });
  $('growth-seed').addEventListener('change', async () => {
    const value = Number.parseInt($('growth-seed').value, 10);
    if (Number.isInteger(value) && value >= 0 && value < 2 ** 32) app.seed = value;
    await plant();
    writeHash();
  });
  $('new-seed').addEventListener('click', regrow);
  for (const input of document.querySelectorAll('input[name="gene-mode"]')) {
    input.addEventListener('change', () => {
      app.geneMode = input.value;
      $('gene-mode-note').textContent = app.geneMode === 'regrow'
        ? 'Each change regrows the tree from one cell.'
        : 'Each change reshapes the grown tree in place.';
    });
  }
  for (const input of document.querySelectorAll('input[name="speed"]')) {
    input.addEventListener('change', () => { app.speed = input.value; updateCounter(); });
  }
  for (const input of document.querySelectorAll('input[name="compute"]')) {
    input.addEventListener('change', () => setBackend(input.value));
  }
  $('step-once').addEventListener('click', async () => {
    setPlaying(false);
    await app.world.idle();
    if (app.phase !== 'died' && !app.stepping) await runSteps(1);
  });
  $('cut-size').addEventListener('input', () => {
    app.cutRadius = Number($('cut-size').value);
    $('cut-size-value').textContent = app.cutRadius;
  });
  $('faint').addEventListener('change', () => { app.faint = $('faint').checked; rebuild(); });
  $('autorotate').checked = !reducedMotion;
  $('autorotate').addEventListener('change', () => { if (controls) controls.autoRotate = $('autorotate').checked; });
  if (controls) controls.autoRotate = $('autorotate').checked;

  document.addEventListener('keydown', (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.target.closest('input[type="number"], input[type="text"], textarea, select')) return;
    const key = event.key.toLowerCase();
    if (key === ' ') {
      if (event.target.closest('button, summary, input, label')) return; // Space already activates these
      event.preventDefault();
      $('play').click();
    } else if (key === 'r') {
      $('regrow').click();
    } else if (key === 'c') {
      setCutting(!app.cutting);
    } else if (key === 'escape' && app.cutting) {
      setCutting(false);
    }
  });
}

// Plant the tree, then fast-forward to the step a shared link asks for: growth is
// deterministic given its seed, and the main loop runs the steps without blocking.
async function openTree() {
  await plant();
  if (app.startAt) app.fastForward = app.startAt;
}

// ---------------------------------------------------------------- main loop

let last = performance.now();
let owed = 0;

function frame(now) {
  requestAnimationFrame(frame);
  const elapsed = Math.min(0.1, (now - last) / 1000);
  last = now;
  const world = app.world;
  const rate = SPEEDS[app.speed];
  // Steps owed at the chosen speed build up while a GPU batch is in flight, too.
  if (app.playing && Number.isFinite(rate)) owed = Math.min(owed + elapsed * rate, rate / 4 + 1);
  if (world && !app.stepping && !world.busy && app.phase !== 'died') {
    let steps = 0;
    if (app.fastForward > world.steps) {
      steps = app.fastForward - world.steps;
    } else if (app.playing) {
      steps = Number.isFinite(rate) ? Math.floor(owed) : Infinity;
      if (Number.isFinite(rate)) owed -= steps;
    }
    if (steps > 0) runSteps(steps);
  }
  const since = now - app.meter.since;
  if (since >= 500) {
    app.meter.rate = (app.meter.steps * 1000) / since;
    app.meter.steps = 0;
    app.meter.since = now;
    updateCounter();
  }
  if (controls && (controls.autoRotate || controls.enableDamping)) controls.update();
  if (renderer && app.needsRender) {
    renderer.render(scene, camera);
    app.needsRender = controls.autoRotate;
  }
}

async function main() {
  setupTips();
  new ResizeObserver(resize).observe(stage);
  resize();
  updateStatus();
  if (!renderer) $('hint').textContent = 'This browser has 3D drawing (WebGL) turned off, so this is a flat front view.';
  try {
    const response = await fetch(`${import.meta.env.BASE_URL}models.json`);
    if (!response.ok) throw new Error(response.statusText || `HTTP ${response.status}`);
    app.manifest = await response.json();
  } catch (error) {
    $('status').textContent = 'Could not load the model';
    showNotice(`The trained model failed to load (${error.message}). Reload the page to try again.`);
    $('notice-action').textContent = 'Reload';
    $('notice-action').onclick = () => location.reload();
    return;
  }
  if (location.hash) readHash();
  buildFamilies();
  buildGenes();
  buildResults();
  bindControls();
  if (app.backend !== 'cpu') {
    gpuSupport(app.manifest, app.manifest.models[app.family]).then((support) => {
      app.support = support;
      showCompute();
    });
  }
  await useFamily(app.family);
  await openTree();
  window.addEventListener('hashchange', async () => {
    // A pasted link in an open tab only changes the hash: load the tree it describes.
    app.genes = {};
    app.style = app.manifest.genome.default_style_seed;
    app.facing = 0;
    app.startAt = 0;
    readHash();
    document.querySelector(`input[name="family"][value="${app.family}"]`).checked = true;
    showAllGenes();
    if (await useFamily(app.family)) await openTree();
  });
  requestAnimationFrame(frame);
  drawThumbnails();
}

main();
