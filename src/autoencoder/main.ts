import '../style.css';
import GUI from 'lil-gui';
import { createRng } from '../util/random';
import { countParams } from '../deep/core';
import type { ActivationKind } from '../deep/layers';
import { LossChart } from '../viz/lossChart';
import { setupCanvas } from '../viz/heatmap';
import { DrawPad, paintDigit } from '../mnist/draw';
import { PIXELS } from '../mnist/data';
import { Autoencoder, type AeConfig } from './model';
import type { AeParams, FromAeWorker, ToAeWorker } from './protocol';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;

const DATASETS = {
  mnist: { label: 'Cifre (MNIST)', dir: 'mnist/', names: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'] },
  fashion: {
    label: 'Moda (Fashion-MNIST)',
    dir: 'fashion/',
    names: ['Maglietta', 'Pantaloni', 'Maglione', 'Vestito', 'Cappotto', 'Sandalo', 'Camicia', 'Sneaker', 'Borsa', 'Stivaletto'],
  },
};
type DatasetName = keyof typeof DATASETS;
/** Dieci colori ben distinguibili (palette Tableau 10). */
const COLORS = ['#4e79a7', '#f28e2c', '#e15759', '#76b7b2', '#59a14f', '#edc949', '#af7aa1', '#ff9da7', '#9c755f', '#bab0ab'];

const state = {
  dataset: 'mnist' as DatasetName,
  hidden1: 128,
  hidden2: 32,
  activation: 'relu' as ActivationKind,
  learningRate: 0.001,
  batchSize: 32,
  noise: 0,
  background: true,
  seed: 1,
};
const config = (): AeConfig => ({ hidden1: state.hidden1, hidden2: state.hidden2, activation: state.activation, seed: state.seed });
const params = (): AeParams => ({ learningRate: state.learningRate, batchSize: state.batchSize, noise: state.noise });
const ds = () => DATASETS[state.dataset];

const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
const send = (m: ToAeWorker) => worker.postMessage(m);

const playBtn = $<HTMLButtonElement>('#play');
const statusEl = $('#status');
const lossChart = new LossChart($('#loss'), 400, { labels: ['train (media mobile)', 'test'], height: 150 });

let playing = false;
let ready = false;
let ae: Autoencoder | null = null;
let testImages: Uint8Array | null = null;
let testLabels: Uint8Array | null = null;
let testX: Float32Array | null = null;
let codes: Float32Array | null = null;
let dirtyWeights = false;
let dirtyLatent = false;
let dirtyDrawing = true;

// ---- Controlli ----
const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
gui
  .add(state, 'dataset', Object.fromEntries(Object.entries(DATASETS).map(([k, v]) => [v.label, k])))
  .name('Dati')
  .onChange(loadData);
const arch = gui.addFolder('Rete (a specchio)');
arch.add(state, 'hidden1', [32, 64, 128, 256]).name('Strato 1').onChange(reset);
arch.add(state, 'hidden2', [8, 16, 32, 64]).name('Strato 2').onChange(reset);
arch.add(state, 'activation', { ReLU: 'relu', tanh: 'tanh' }).name('Attivazione').onChange(reset);
const tr = gui.addFolder('Allenamento');
const live = () => send({ type: 'params', params: params() });
tr.add(state, 'learningRate', [0.0003, 0.001, 0.002, 0.005]).name('Learning rate (Adam)').onChange(live);
tr.add(state, 'batchSize', 1, 128, 1).name('Batch').onChange(live);
tr.add(state, 'noise', { nessuno: 0, '25%': 0.25, '50%': 0.5, '75%': 0.75 })
  .name('Pixel spenti')
  .onChange(() => {
    live();
    buildPairs();
  });
gui.add(state, 'background').name('Immagini sullo sfondo').onChange(() => (dirtyLatent = true));
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent =
  "«Pixel spenti» rovina l'ingresso spegnendo pixel a caso, ma chiede comunque di ricostruire l'immagine intatta: è un autoencoder che toglie il rumore (denoising), la stessa idea usata per pre-allenare molti modelli moderni.";
$('#controls').appendChild(tip);

function loadData(): void {
  ready = false;
  playBtn.disabled = true;
  playBtn.textContent = 'Caricamento…';
  statusEl.textContent = 'Caricamento delle immagini…';
  codes = null;
  send({ type: 'pause' });
  send({ type: 'init', baseUrl: new URL(ds().dir, document.baseURI).href });
}

function reset(): void {
  if (!ready) return;
  lossChart.reset();
  codes = null;
  send({ type: 'reset', config: config(), params: params() });
  if (playing) send({ type: 'play' });
}

function setPlaying(p: boolean): void {
  playing = p;
  playBtn.textContent = p ? '⏸ Pausa' : '▶ Avvia';
}
playBtn.onclick = () => {
  setPlaying(!playing);
  send({ type: playing ? 'play' : 'pause' });
};
$<HTMLButtonElement>('#reset').onclick = reset;

// ---- Legenda ----
function buildLegend(): void {
  const el = $('#legend');
  el.replaceChildren();
  ds().names.forEach((name, k) => {
    const span = document.createElement('span');
    const dot = document.createElement('i');
    dot.style.background = COLORS[k];
    span.append(dot, name);
    el.appendChild(span);
  });
}

// ---- Spazio latente ----
const LATENT_PX = 440;
const latentCanvas = $<HTMLCanvasElement>('#latent');
const latentCtx = setupCanvas(latentCanvas, LATENT_PX, LATENT_PX);
/** Intervallo mostrato: centro e semi-ampiezza, uguale sui due assi. */
let view = { cx: 0, cy: 0, half: 3 };
let cursorZ: [number, number] | null = null;
let drawnZ: [number, number] | null = null;
const GRID = 12;
const tile = document.createElement('canvas');
tile.width = tile.height = 28;
const tileCtx = tile.getContext('2d')!;
const genImg = new Float32Array(PIXELS);

function fitView(): void {
  if (!codes) return;
  const n = codes.length / 2;
  const xs = Array.from({ length: n }, (_, i) => codes![2 * i]).sort((a, b) => a - b);
  const ys = Array.from({ length: n }, (_, i) => codes![2 * i + 1]).sort((a, b) => a - b);
  const q = (arr: number[], f: number) => arr[Math.min(arr.length - 1, Math.floor(f * arr.length))];
  const [x0, x1, y0, y1] = [q(xs, 0.01), q(xs, 0.99), q(ys, 0.01), q(ys, 0.99)];
  view = { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, half: Math.max(1e-3, (Math.max(x1 - x0, y1 - y0) / 2) * 1.15) };
}
const toPx = (z1: number, z2: number): [number, number] => [
  ((z1 - view.cx) / view.half / 2 + 0.5) * LATENT_PX,
  (0.5 - (z2 - view.cy) / view.half / 2) * LATENT_PX,
];
const toZ = (px: number, py: number): [number, number] => [
  view.cx + (px / LATENT_PX - 0.5) * 2 * view.half,
  view.cy + (0.5 - py / LATENT_PX) * 2 * view.half,
];

const bgCanvas = document.createElement('canvas');
bgCanvas.width = bgCanvas.height = GRID * 28;
const bgCtx = bgCanvas.getContext('2d')!;
let dirtyBg = true;
function paintBackground(): void {
  dirtyBg = false;
  if (!ae) return;
  const cell = LATENT_PX / GRID;
  for (let gy = 0; gy < GRID; gy++) {
    for (let gx = 0; gx < GRID; gx++) {
      paintDigit(tileCtx, ae.decode(toZ((gx + 0.5) * cell, (gy + 0.5) * cell), genImg));
      bgCtx.drawImage(tile, gx * 28, gy * 28);
    }
  }
}

function drawLatent(): void {
  const ctx = latentCtx;
  const dpr = latentCanvas.width / LATENT_PX;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, LATENT_PX, LATENT_PX);
  if (!ae) return;
  // Sfondo: cosa genera il decodificatore in una griglia di punti (ricalcolato solo quando cambiano pesi o vista).
  if (state.background) {
    if (dirtyBg) paintBackground();
    ctx.globalAlpha = 0.45;
    ctx.drawImage(bgCanvas, 0, 0, LATENT_PX, LATENT_PX);
    ctx.globalAlpha = 1;
  }
  // Assi z₁ = 0 e z₂ = 0
  ctx.strokeStyle = 'rgba(0,0,0,0.15)';
  ctx.lineWidth = 1;
  const [ox, oy] = toPx(0, 0);
  ctx.beginPath();
  ctx.moveTo(ox, 0);
  ctx.lineTo(ox, LATENT_PX);
  ctx.moveTo(0, oy);
  ctx.lineTo(LATENT_PX, oy);
  ctx.stroke();
  if (codes && testLabels) {
    const n = codes.length / 2;
    for (let i = 0; i < n; i++) {
      const [x, y] = toPx(codes[2 * i], codes[2 * i + 1]);
      ctx.fillStyle = COLORS[testLabels[i]];
      ctx.globalAlpha = 0.75;
      ctx.beginPath();
      ctx.arc(x, y, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  } else {
    ctx.fillStyle = '#888';
    ctx.font = '13px system-ui';
    ctx.textAlign = 'center';
    ctx.fillText('I punti compaiono dopo la prima valutazione', LATENT_PX / 2, LATENT_PX / 2);
  }
  const marker = (z: [number, number] | null, color: string, r: number) => {
    if (!z) return;
    const [x, y] = toPx(z[0], z[1]);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.stroke();
  };
  marker(drawnZ, '#111', 7);
  marker(cursorZ, '#d62728', 5);
}

const genCtx = $<HTMLCanvasElement>('#gen').getContext('2d')!;
function generateAt(z: [number, number]): void {
  cursorZ = z;
  if (ae) paintDigit(genCtx, ae.decode(z, genImg));
  $('#gen-z').textContent = `z₁ = ${z[0].toFixed(2)}, z₂ = ${z[1].toFixed(2)}. Solo il decodificatore: nessuna immagine d'ingresso, l'immagine nasce da questi 2 numeri.`;
  dirtyLatent = true;
}
function pointerZ(e: PointerEvent): [number, number] {
  const r = latentCanvas.getBoundingClientRect();
  return toZ(((e.clientX - r.left) / r.width) * LATENT_PX, ((e.clientY - r.top) / r.height) * LATENT_PX);
}
latentCanvas.addEventListener('pointermove', (e) => generateAt(pointerZ(e)));
latentCanvas.addEventListener('pointerdown', (e) => {
  latentCanvas.setPointerCapture(e.pointerId);
  generateAt(pointerZ(e));
});

// ---- Disegno ----
const pad = new DrawPad($<HTMLCanvasElement>('#pad'), () => (dirtyDrawing = true));
$<HTMLButtonElement>('#clear').onclick = () => pad.clear();
function randomSample(): void {
  if (!testImages || !testLabels) return;
  const n = Math.floor(Math.random() * testLabels.length);
  pad.setImage(testImages.subarray(n * PIXELS, (n + 1) * PIXELS));
}
$<HTMLButtonElement>('#sample').onclick = randomSample;
const reconCtx = $<HTMLCanvasElement>('#recon').getContext('2d')!;

// ---- Originali e ricostruzioni ----
interface Pair {
  index: number;
  orig: CanvasRenderingContext2D;
  noisy: CanvasRenderingContext2D | null;
  out: CanvasRenderingContext2D;
}
let pairs: Pair[] = [];
const pairInput = new Float32Array(PIXELS);
function buildPairs(): void {
  const el = $('#pairs');
  el.replaceChildren();
  pairs = [];
  if (!testLabels) return;
  // Le prime due immagini di test di ogni classe.
  const picks: number[] = [];
  for (let c = 0; c < 10; c++) {
    let found = 0;
    for (let n = 0; n < testLabels.length && found < 2; n++) if (testLabels[n] === c) (picks.push(n), found++);
  }
  picks.sort((a, b) => testLabels![a] - testLabels![b]);
  const mk = (fig: HTMLElement) => {
    const c = document.createElement('canvas');
    c.width = c.height = 28;
    fig.appendChild(c);
    return c.getContext('2d')!;
  };
  for (const index of picks) {
    const fig = document.createElement('figure');
    const orig = mk(fig);
    const noisy = state.noise > 0 ? mk(fig) : null;
    const out = mk(fig);
    el.appendChild(fig);
    pairs.push({ index, orig, noisy, out });
  }
  $('#recon-hint').textContent =
    state.noise > 0
      ? `Prima riga: l'immagine di test. Seconda: l'ingresso con il ${state.noise * 100}% dei pixel spenti. Terza: la ricostruzione, che recupera i pixel mancanti.`
      : "In alto le immagini di test, sotto cosa ridisegna il decodificatore partendo dai 2 numeri del codice. All'inizio esce una macchia grigia uguale per tutte; poi compaiono le forme.";
  dirtyWeights = true;
}

function renderPairs(): void {
  if (!ae || !testX) return;
  const rng = createRng(5);
  for (const p of pairs) {
    const x = testX.subarray(p.index * PIXELS, (p.index + 1) * PIXELS);
    paintDigit(p.orig, x);
    let input = x;
    if (p.noisy) {
      for (let k = 0; k < PIXELS; k++) pairInput[k] = rng() < state.noise ? 0 : x[k];
      paintDigit(p.noisy, pairInput);
      input = pairInput;
    }
    paintDigit(p.out, ae.decode(ae.encode(input), genImg));
  }
}

function render(): void {
  requestAnimationFrame(render);
  if (!ae) return;
  if (dirtyWeights) {
    renderPairs();
    if (cursorZ) generateAt(cursorZ);
    dirtyLatent = dirtyDrawing = dirtyBg = true;
  }
  if (dirtyDrawing) {
    if (pad.empty) {
      drawnZ = null;
      reconCtx.clearRect(0, 0, 28, 28);
      $('#draw-z').textContent = '';
    } else {
      const z = ae.encode(pad.toInput());
      drawnZ = [z[0], z[1]];
      paintDigit(reconCtx, ae.decode(drawnZ, genImg));
      $('#draw-z').textContent = `Codice: z₁ = ${drawnZ[0].toFixed(2)}, z₂ = ${drawnZ[1].toFixed(2)} (cerchio nero nello spazio latente).`;
    }
    dirtyLatent = true;
  }
  if (dirtyLatent) drawLatent();
  dirtyWeights = dirtyDrawing = dirtyLatent = false;
}

// ---- Messaggi dal worker ----
worker.onmessage = (e: MessageEvent<FromAeWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'ready':
      ready = true;
      testImages = msg.testImages;
      testLabels = msg.testLabels;
      testX = Float32Array.from(msg.testImages, (v) => v / 255);
      statusEl.textContent = `Dati caricati: ${msg.trainCount.toLocaleString('it')} immagini di addestramento, ${msg.testLabels.length.toLocaleString('it')} di test.`;
      playBtn.disabled = false;
      setPlaying(false);
      buildLegend();
      buildPairs();
      if (pad.empty) randomSample();
      reset();
      break;
    case 'error':
      statusEl.textContent = `Errore nel caricamento dei dati: ${msg.message}`;
      playBtn.textContent = 'Errore';
      break;
    case 'model':
      ae = new Autoencoder(msg.config, createRng(0));
      $('#param-count').textContent = countParams(ae.params()).toLocaleString('it');
      break;
    case 'progress':
      if (!ae) break;
      ae.load(msg.weights);
      dirtyWeights = true;
      $('#epoch').textContent = msg.epoch.toFixed(2);
      $('#steps').textContent = msg.steps.toLocaleString('it');
      if (msg.playing) $('#speed').textContent = Math.round(msg.samplesPerSec).toLocaleString('it');
      if (!Number.isNaN(msg.trainLoss)) {
        $('#train-loss').textContent = msg.trainLoss.toFixed(4);
        lossChart.push(msg.epoch, msg.trainLoss, null);
      }
      break;
    case 'test':
      codes = msg.codes;
      fitView();
      dirtyLatent = dirtyBg = true;
      $('#test-loss').textContent = msg.loss.toFixed(4);
      lossChart.push(msg.epoch, null, msg.loss);
      break;
  }
};

loadData();
requestAnimationFrame(render);
