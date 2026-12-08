import '../style.css';
import GUI from 'lil-gui';
import { createRng } from '../util/random';
import { load, softmax } from '../deep/core';
import type { Sequential } from '../deep/layers';
import { PIXELS } from '../mnist/data';
import { paintDigit } from '../mnist/draw';
import { buildCnn, type CnnConfig } from '../cnn/model';
import type { CnnParams, FromCnnWorker, ToCnnWorker } from '../cnn/protocol';
import { diverging } from '../viz/colors';
import { MultiChart } from '../viz/multiChart';
import { activationMax, integratedGradients, makeBaseline, topActivating, type Baseline } from './methods';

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
const CONFIG: CnnConfig = { filters1: 8, kernel1: 5, filters2: 16, seed: 1 };
const PARAMS: CnnParams = { learningRate: 0.002, batchSize: 16 };
/** Indice dello strato ReLU dopo la seconda convoluzione in buildCnn, e della convoluzione stessa. */
const CONV2_RELU = 4;
const CONV2 = 3;
const state = { dataset: 'mnist' as DatasetName, baseline: 'nero' as Baseline, steps: 32 };
const ds = () => DATASETS[state.dataset];

const worker = new Worker(new URL('../cnn/worker.ts', import.meta.url), { type: 'module' });
const send = (m: ToCnnWorker) => worker.postMessage(m);

const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
gui.add(state, 'dataset', Object.fromEntries(Object.entries(DATASETS).map(([k, v]) => [v.label, k]))).name('Dati').onChange(loadData);
gui.add(state, 'baseline', { 'Nera (tutto spento)': 'nero', Sfocata: 'sfocata', 'Rumore debole': 'rumore' }).name('Baseline').onChange(() => (dirty = true));
gui.add(state, 'steps', [4, 8, 32, 128]).name('Passi lungo il cammino').onChange(() => (dirty = true));
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent =
  'Con pochi passi l’integrale è approssimato male e la completezza non torna; con 32 o più i conti tornano quasi alla perfezione. Allena la rete una decina di secondi prima delle sezioni 2 e 3.';
$('#controls').appendChild(tip);

let net: Sequential | null = null;
let ready = false;
let playing = false;
let testImages: Uint8Array | null = null;
let testLabels: Uint8Array | null = null;
let predictions: Uint8Array | null = null;
let current = 0;
let dirty = true;
let lastWeights = 0;
const playBtn = $<HTMLButtonElement>('#play');

function loadData(): void {
  ready = false;
  playBtn.disabled = true;
  playBtn.textContent = 'Caricamento…';
  $('#status').textContent = 'Caricamento delle immagini…';
  send({ type: 'pause' });
  send({ type: 'init', baseUrl: new URL(ds().dir, document.baseURI).href });
  $('#class-viz').replaceChildren();
  $('#filter-rows').replaceChildren();
}
function setPlaying(p: boolean): void {
  playing = p;
  playBtn.textContent = p ? '⏸ Pausa' : '▶ Allena';
}
playBtn.onclick = () => {
  setPlaying(!playing);
  send({ type: playing ? 'play' : 'pause' });
};
$<HTMLButtonElement>('#reset').onclick = () => {
  if (!ready) return;
  send({ type: 'reset', config: CONFIG, params: PARAMS });
  if (playing) send({ type: 'play' });
};

const image = (n: number) => {
  const x = new Float32Array(PIXELS);
  for (let k = 0; k < PIXELS; k++) x[k] = testImages![n * PIXELS + k] / 255;
  return x;
};
$<HTMLButtonElement>('#sample').onclick = () => {
  if (!testLabels) return;
  current = Math.floor(Math.random() * 1000);
  dirty = true;
};
$<HTMLButtonElement>('#error').onclick = () => {
  if (!predictions || !testLabels) return;
  const wrong: number[] = [];
  predictions.forEach((p, n) => p !== testLabels![n] && wrong.push(n));
  if (wrong.length) current = wrong[Math.floor(Math.random() * wrong.length)];
  dirty = true;
};

// ---- Integrated Gradients ----
const ctxOf = (id: string) => $<HTMLCanvasElement>(id).getContext('2d')!;
const imgCtx = ctxOf('#c-img');
const baseCtx = ctxOf('#c-base');
const igCtx = ctxOf('#c-ig');
const gradCtx = ctxOf('#c-grad');
const tmp = new ImageData(28, 28);
function paintSigned(ctx: CanvasRenderingContext2D, v: Float32Array): void {
  let max = 1e-12;
  for (const a of v) max = Math.max(max, Math.abs(a));
  for (let k = 0; k < PIXELS; k++) diverging(v[k] / max, tmp.data, k * 4);
  ctx.putImageData(tmp, 0, 0);
}
const pathChart = new MultiChart($('#path-chart'), [{ label: 'probabilità della classe lungo il cammino', color: '#4e79a7' }], {
  width: 420,
  height: 150,
  xLabel: 'α',
  xRange: [0, 1],
  yRange: [0, 1],
});
const STRIP = 8;
const stripCtxs = Array.from({ length: STRIP }, () => {
  const fig = document.createElement('figure');
  const c = document.createElement('canvas');
  c.width = c.height = 28;
  const cap = document.createElement('figcaption');
  fig.append(c, cap);
  $('#path-strip').appendChild(fig);
  return { ctx: c.getContext('2d')!, cap };
});

function renderIg(): void {
  if (!net || !testImages || !testLabels || !dirty) return;
  dirty = false;
  const x = image(current);
  const probs = new Float32Array(10);
  softmax(net.forward(x), probs);
  let cls = 0;
  for (let k = 1; k < 10; k++) if (probs[k] > probs[cls]) cls = k;
  const base = makeBaseline(state.baseline, x, createRng(current + 1));
  const r = integratedGradients(net, x, base, cls, state.steps);
  paintDigit(imgCtx, x);
  paintDigit(baseCtx, base);
  paintSigned(igCtx, r.attr);
  paintSigned(gradCtx, r.plainGrad);
  const names = ds().names;
  $('#ig-title').innerHTML = `Immagine n° ${current + 1}, etichetta vera <b>${names[testLabels[current]]}</b>. Spieghiamo la scelta della rete: <b>${names[cls]}</b> (${(probs[cls] * 100).toFixed(0)}%).`;
  const err = Math.abs(r.sum - r.delta);
  $('#completeness').innerHTML =
    `Somma delle attribuzioni: <b>${r.sum.toFixed(3)}</b>. Punteggio dell'immagine meno quello della baseline: <b>${r.delta.toFixed(3)}</b>. ` +
    (err < 0.05 * Math.abs(r.delta) + 0.02 ? '<span class="good">I conti tornano.</span>' : `<span class="bad">Scarto ${err.toFixed(3)}: servono più passi.</span>`);
  pathChart.reset();
  r.path.forEach((p, k) => pathChart.push(k / 20, [p]));
  pathChart.draw();
  stripCtxs.forEach((s, k) => {
    const a = k / (STRIP - 1);
    const xi = new Float32Array(PIXELS);
    for (let i = 0; i < PIXELS; i++) xi[i] = base[i] + a * (x[i] - base[i]);
    paintDigit(s.ctx, xi);
    s.cap.textContent = `α ${a.toFixed(2)}`;
  });
}

// ---- Lavori lunghi a pezzi: immagini ideali e filtri ----
type Job = () => boolean; // true = finito
const jobs: Job[] = [];
function runJobs(): void {
  const t0 = performance.now();
  while (jobs.length && performance.now() - t0 < 30) if (jobs[0]()) jobs.shift();
}
/** Copia dei pesi di adesso, così l'analisi non cambia mentre la rete si allena. */
function frozen(): Sequential {
  const copy = buildCnn(CONFIG, createRng(0));
  load(copy.params(), net!.params().map((p) => p.w.slice()));
  return copy;
}

function figure(container: HTMLElement, label: string): { ctx: CanvasRenderingContext2D; cap: HTMLElement } {
  const fig = document.createElement('figure');
  const c = document.createElement('canvas');
  c.width = c.height = 28;
  const cap = document.createElement('figcaption');
  cap.textContent = label;
  fig.append(c, cap);
  container.appendChild(fig);
  return { ctx: c.getContext('2d')!, cap };
}

$<HTMLButtonElement>('#viz-classes').onclick = () => {
  if (!net) return;
  const copy = frozen();
  const el = $('#class-viz');
  el.replaceChildren();
  const figs = ds().names.map((n) => figure(el, n));
  let c = 0;
  jobs.push(() => {
    const img = activationMax(copy, { kind: 'class', index: c }, createRng(c + 1));
    paintDigit(figs[c].ctx, img);
    const p = new Float32Array(10);
    softmax(copy.forward(img), p);
    figs[c].cap.textContent = `${ds().names[c]} (${(p[c] * 100).toFixed(0)}%)`;
    $('#viz-status').textContent = c + 1 < 10 ? `Classe ${c + 2} di 10…` : 'Fatto. Tra parentesi: quanto la rete è sicura della propria immagine ideale.';
    return ++c >= 10;
  });
};

$<HTMLButtonElement>('#viz-filters').onclick = () => {
  if (!net || !testImages) return;
  const copy = frozen();
  const el = $('#filter-rows');
  el.replaceChildren();
  $('#filter-status').textContent = 'Cerco le immagini che accendono ogni filtro…';
  let f = -1;
  let top: { index: number; value: number }[][] = [];
  jobs.push(() => {
    if (f < 0) {
      top = topActivating(copy, testImages!, 1000, CONV2_RELU, 6);
      f = 0;
      return false;
    }
    const row = document.createElement('div');
    row.className = 'filter-row';
    const head = document.createElement('div');
    head.className = 'filter-head';
    head.textContent = `filtro ${f + 1}`;
    row.appendChild(head);
    const ideal = figure(row, 'ideale');
    ideal.ctx.canvas.parentElement!.classList.add('ideal');
    paintDigit(ideal.ctx, activationMax(copy, { kind: 'filter', layer: CONV2, index: f }, createRng(f + 100)));
    for (const t of top[f]) {
      const fig = figure(row, t.value.toFixed(1));
      paintDigit(fig.ctx, testImages!.subarray(t.index * PIXELS, (t.index + 1) * PIXELS), true);
    }
    el.appendChild(row);
    $('#filter-status').textContent = f + 1 < top.length ? `Filtro ${f + 2} di ${top.length}…` : 'Fatto. Sotto ogni immagine vera: l’attivazione massima del filtro.';
    return ++f >= top.length;
  });
};

function render(): void {
  requestAnimationFrame(render);
  runJobs();
  renderIg();
}

worker.onmessage = (e: MessageEvent<FromCnnWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'ready':
      ready = true;
      testImages = msg.testImages;
      testLabels = msg.testLabels;
      $('#status').textContent = 'Dati caricati. Premi Allena: in una decina di secondi la rete supera il 90%.';
      playBtn.disabled = false;
      setPlaying(false);
      current = 0;
      send({ type: 'reset', config: CONFIG, params: PARAMS });
      break;
    case 'error':
      $('#status').textContent = `Errore nel caricamento dei dati: ${msg.message}`;
      break;
    case 'model':
      net = buildCnn(msg.config, createRng(0));
      dirty = true;
      break;
    case 'progress': {
      if (!net) break;
      $('#epoch').textContent = msg.epoch.toFixed(2);
      const now = performance.now();
      if (now - lastWeights > 1000 || !msg.playing) {
        lastWeights = now;
        load(net.params(), msg.weights);
        dirty = true;
      }
      break;
    }
    case 'test':
      $('#test-acc').textContent = `${(msg.accuracy * 100).toFixed(1)}%`;
      predictions = msg.predictions;
      break;
  }
};

loadData();
requestAnimationFrame(render);
