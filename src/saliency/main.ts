import '../style.css';
import GUI from 'lil-gui';
import { createRng } from '../util/random';
import { load, softmax } from '../deep/core';
import type { Sequential } from '../deep/layers';
import { DrawPad } from '../mnist/draw';
import { PIXELS } from '../mnist/data';
import { buildCnn, type CnnConfig } from '../cnn/model';
import type { CnnParams, FromCnnWorker, ToCnnWorker } from '../cnn/protocol';
import { diverging } from '../viz/colors';
import { gradTimesInput, gradient, occlusion, smoothGrad } from './maps';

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
const state = { dataset: 'mnist' as DatasetName };
const ds = () => DATASETS[state.dataset];
const CONFIG: CnnConfig = { filters1: 8, kernel1: 5, filters2: 16, seed: 1 };
const PARAMS: CnnParams = { learningRate: 0.002, batchSize: 16 };

const worker = new Worker(new URL('../cnn/worker.ts', import.meta.url), { type: 'module' });
const send = (m: ToCnnWorker) => worker.postMessage(m);

const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
gui.add(state, 'dataset', Object.fromEntries(Object.entries(DATASETS).map(([k, v]) => [v.label, k]))).name('Dati').onChange(loadData);
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent =
  'Confronta le mappe prima e dopo l’allenamento: con pesi casuali sono rumore. Poi cerca un errore della rete e chiediti se la mappa spiega lo sbaglio. Attenzione: le mappe sono indizi, non prove; metodi diversi possono non essere d’accordo.';
$('#controls').appendChild(tip);

let net: Sequential | null = null;
let ready = false;
let playing = false;
let testImages: Uint8Array | null = null;
let testLabels: Uint8Array | null = null;
let predictions: Uint8Array | null = null;
let chosen = -1;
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
  buildClasses();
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

// ---- Immagine ----
const pad = new DrawPad($<HTMLCanvasElement>('#pad'), () => {
  dirty = true;
});
const label = $('#sample-label');
$<HTMLButtonElement>('#clear').onclick = () => {
  pad.clear();
  label.textContent = '';
};
$<HTMLCanvasElement>('#pad').addEventListener('pointerdown', () => {
  label.textContent = '';
  chosen = -1;
});
function showTest(n: number, note = ''): void {
  if (!testImages || !testLabels) return;
  pad.setImage(testImages.subarray(n * PIXELS, (n + 1) * PIXELS));
  label.textContent = `Immagine di test n° ${n + 1}, etichetta vera: ${ds().names[testLabels[n]]}${note}`;
  chosen = -1;
  dirty = true;
}
$<HTMLButtonElement>('#sample').onclick = () => testLabels && showTest(Math.floor(Math.random() * testLabels.length));
$<HTMLButtonElement>('#error').onclick = () => {
  if (!predictions || !testLabels) return;
  const wrong: number[] = [];
  predictions.forEach((p, n) => p !== testLabels![n] && wrong.push(n));
  if (!wrong.length) {
    label.textContent = 'Nessun errore tra le immagini di test valutate: allena ancora un poco o ricomincia.';
    return;
  }
  const n = wrong[Math.floor(Math.random() * wrong.length)];
  showTest(n, ` (la rete dice ${ds().names[predictions[n]]})`);
};

// ---- Classi cliccabili con probabilità ----
let classRows: HTMLButtonElement[] = [];
function buildClasses(): void {
  const el = $('#classes');
  el.replaceChildren();
  classRows = ds().names.map((name, k) => {
    const row = document.createElement('button');
    row.className = 'next-row';
    row.innerHTML = `<b>${name}</b><span class="track"><span class="bar"></span></span><span class="pct"></span>`;
    row.onclick = () => {
      chosen = k;
      dirty = true;
    };
    el.appendChild(row);
    return row;
  });
  const all = $('#all-classes');
  all.replaceChildren();
  allCtxs = ds().names.map((name) => {
    const fig = document.createElement('figure');
    const c = document.createElement('canvas');
    c.width = c.height = 28;
    const cap = document.createElement('figcaption');
    cap.textContent = name;
    fig.append(c, cap);
    all.appendChild(fig);
    return c.getContext('2d')!;
  });
}
let allCtxs: CanvasRenderingContext2D[] = [];

// ---- Disegno delle mappe ----
const img = new ImageData(28, 28);
function paintHeat(ctx: CanvasRenderingContext2D, x: Float32Array, heat: Float32Array): void {
  let max = 1e-12;
  for (const v of heat) max = Math.max(max, v);
  for (let k = 0; k < PIXELS; k++) {
    const base = 255 - 170 * x[k];
    const h = Math.max(0, heat[k] / max);
    img.data[k * 4] = base + (214 - base) * h;
    img.data[k * 4 + 1] = base + (39 - base) * h;
    img.data[k * 4 + 2] = base + (40 - base) * h;
    img.data[k * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}
function paintSigned(ctx: CanvasRenderingContext2D, v: Float32Array): void {
  let max = 1e-12;
  for (const a of v) max = Math.max(max, Math.abs(a));
  for (let k = 0; k < PIXELS; k++) diverging(v[k] / max, img.data, k * 4);
  ctx.putImageData(img, 0, 0);
}
const ctxOf = (id: string) => $<HTMLCanvasElement>(id).getContext('2d')!;
const gradCtx = ctxOf('#m-grad');
const gxiCtx = ctxOf('#m-gxi');
const smoothCtx = ctxOf('#m-smooth');
const occCtx = ctxOf('#m-occ');

function render(): void {
  requestAnimationFrame(render);
  if (!net || !dirty) return;
  dirty = false;
  const x = pad.toInput();
  const probs = new Float32Array(10);
  softmax(net.forward(x), probs);
  let best = 0;
  for (let k = 1; k < 10; k++) if (probs[k] > probs[best]) best = k;
  const cls = chosen >= 0 ? chosen : best;
  classRows.forEach((row, k) => {
    row.querySelector<HTMLSpanElement>('.bar')!.style.width = `${(probs[k] * 100).toFixed(1)}%`;
    row.querySelector('.pct')!.textContent = `${(probs[k] * 100).toFixed(0)}%`;
    row.classList.toggle('selected', k === cls);
  });
  $('#explain-title').textContent = `Perché «${ds().names[cls]}»? (${(probs[cls] * 100).toFixed(0)}%${cls === best ? ', la scelta della rete' : ''})`;
  const g = gradient(net, x, cls).map(Math.abs);
  paintHeat(gradCtx, x, g);
  paintSigned(gxiCtx, gradTimesInput(net, x, cls));
  paintHeat(smoothCtx, x, smoothGrad(net, x, cls, createRng(3)));
  paintHeat(occCtx, x, occlusion(net, x, cls));
  allCtxs.forEach((ctx, k) => paintSigned(ctx, gradTimesInput(net!, x, k)));
}

// ---- Messaggi dal worker ----
worker.onmessage = (e: MessageEvent<FromCnnWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'ready':
      ready = true;
      testImages = msg.testImages;
      testLabels = msg.testLabels;
      $('#status').textContent = 'Dati caricati. Premi Allena: in una decina di secondi la rete supera il 90% e le mappe diventano sensate.';
      playBtn.disabled = false;
      setPlaying(false);
      showTest(0);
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
      // Le mappe costano qualche decina di millisecondi: si aggiornano al massimo una volta al secondo.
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
