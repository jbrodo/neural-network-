import '../style.css';
import GUI from 'lil-gui';
import { createRng } from '../util/random';
import { countParams, load, softmax } from '../deep/core';
import { Conv2D, type Sequential } from '../deep/layers';
import { LossChart } from '../viz/lossChart';
import { paintGrid } from '../viz/heatmap';
import { ProbBars, renderConfusion } from '../viz/confusion';
import { DrawPad, paintDigit } from '../mnist/draw';
import { PIXELS } from '../mnist/data';
import { buildCnn, type CnnConfig } from './model';
import type { CnnParams, FromCnnWorker, ToCnnWorker } from './protocol';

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

const state = {
  dataset: 'mnist' as DatasetName,
  filters1: 6,
  kernel1: 5,
  filters2: 12,
  learningRate: 0.002,
  batchSize: 16,
  seed: 1,
};
const config = (): CnnConfig => ({ filters1: state.filters1, kernel1: state.kernel1, filters2: state.filters2, seed: state.seed });
const params = (): CnnParams => ({ learningRate: state.learningRate, batchSize: state.batchSize });
const ds = () => DATASETS[state.dataset];

const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
const send = (m: ToCnnWorker) => worker.postMessage(m);

const playBtn = $<HTMLButtonElement>('#play');
const statusEl = $('#status');
const lossChart = new LossChart($('#loss'), 420, { labels: ['train (media mobile)', 'test'], height: 160 });
const accChart = new LossChart($('#acc'), 420, { labels: ['train (media mobile)', 'test'], height: 160, digits: 3 });

let playing = false;
let ready = false;
let net: Sequential | null = null;
let testImages: Uint8Array | null = null;
let testLabels: Uint8Array | null = null;
let dirty = true;

// ---- Controlli ----
const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
gui
  .add(state, 'dataset', Object.fromEntries(Object.entries(DATASETS).map(([k, v]) => [v.label, k])))
  .name('Dati')
  .onChange(loadData);
const arch = gui.addFolder('Rete');
arch.add(state, 'filters1', [2, 4, 6, 8, 12]).name('Filtri strato 1').onChange(reset);
arch.add(state, 'kernel1', { '3 × 3': 3, '5 × 5': 5, '7 × 7': 7 }).name('Lato filtro 1').onChange(reset);
arch.add(state, 'filters2', [4, 8, 12, 16]).name('Filtri strato 2').onChange(reset);
const tr = gui.addFolder('Allenamento');
const live = () => send({ type: 'params', params: params() });
tr.add(state, 'learningRate', [0.0003, 0.001, 0.002, 0.005, 0.01, 0.03]).name('Learning rate (Adam)').onChange(live);
tr.add(state, 'batchSize', 1, 128, 1).name('Batch').onChange(live);
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent =
  "La CNN ha pochissimi parametri rispetto alla rete densa della pagina Cifre (circa 50 mila con 64 neuroni) eppure arriva presto oltre il 95%: riusa gli stessi filtri in ogni posizione dell'immagine. Con 2 filtri nel primo strato si vede bene cosa impara ciascuno.";
$('#controls').appendChild(tip);

function loadData(): void {
  ready = false;
  playBtn.disabled = true;
  playBtn.textContent = 'Caricamento…';
  statusEl.textContent = 'Caricamento delle immagini…';
  probBars.setNames($('#probs'), ds().names);
  send({ type: 'pause' });
  send({ type: 'init', baseUrl: new URL(ds().dir, document.baseURI).href });
}

function reset(): void {
  if (!ready) return;
  lossChart.reset();
  accChart.reset();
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

// ---- Disegno ----
const pad = new DrawPad($<HTMLCanvasElement>('#pad'), () => (dirty = true));
const sampleLabel = $('#sample-label');
$<HTMLButtonElement>('#clear').onclick = () => {
  pad.clear();
  sampleLabel.textContent = '';
};
function randomSample(): void {
  if (!testImages || !testLabels) return;
  const n = Math.floor(Math.random() * testLabels.length);
  pad.setImage(testImages.subarray(n * PIXELS, (n + 1) * PIXELS));
  sampleLabel.textContent = `Immagine di test n° ${n + 1}, etichetta vera: ${ds().names[testLabels[n]]}`;
}
$<HTMLButtonElement>('#sample').onclick = randomSample;
$<HTMLCanvasElement>('#pad').addEventListener('pointerdown', () => (sampleLabel.textContent = ''));
const seenCtx = $<HTMLCanvasElement>('#seen').getContext('2d')!;
const probBars = new ProbBars($('#probs'), ds().names);

// ---- Feature map strato per strato ----
interface Stage {
  /** Indice dello strato in Sequential.layers la cui uscita si mostra. */
  layer: number;
  ctxs: CanvasRenderingContext2D[];
  side: number;
}
const stagesEl = $('#stages');
let stages: Stage[] = [];
let kernelCtxs: CanvasRenderingContext2D[] = [];
let filter2Ctxs: CanvasRenderingContext2D[] = [];

function makeCanvas(side: number, px: number, cls: string, parent: HTMLElement, title = ''): CanvasRenderingContext2D {
  const c = document.createElement('canvas');
  c.width = c.height = side;
  c.style.width = c.style.height = `${px}px`;
  c.className = cls;
  if (title) c.title = title;
  parent.appendChild(c);
  return c.getContext('2d')!;
}

function stageBlock(title: string, text: string): HTMLDivElement {
  const block = document.createElement('div');
  block.className = 'stage';
  const h = document.createElement('h3');
  h.innerHTML = title;
  const p = document.createElement('p');
  p.className = 'hint';
  p.textContent = text;
  const maps = document.createElement('div');
  maps.className = 'maps';
  block.append(h, p, maps);
  stagesEl.appendChild(block);
  return maps;
}

const shapeText = (s: number[]) => `<span class="shape">${s.join(' × ')}</span>`;

function buildViews(cfg: CnnConfig): void {
  net = buildCnn(cfg, createRng(0));
  const L = net.layers;
  $('#param-count').textContent = countParams(net.params()).toLocaleString('it');
  stagesEl.replaceChildren();
  stages = [];

  const inMaps = stageBlock(`Ingresso ${shapeText(L[0].inShape)}`, 'I pixel della tua immagine.');
  const inputCtx = makeCanvas(28, 84, 'map', inMaps);
  stages.push({ layer: -1, ctxs: [inputCtx], side: 28 });

  const [F1, S1] = L[1].outShape;
  const m1 = stageBlock(
    `Convoluzione ${cfg.kernel1} × ${cfg.kernel1} + ReLU ${shapeText(L[1].outShape)}`,
    `${F1} filtri scorrono sull'immagine: ognuno produce una mappa ${S1} × ${S1} (l'immagine si restringe di ${cfg.kernel1 - 1} pixel perché il filtro non esce dal bordo). La ReLU azzera i valori negativi.`,
  );
  kernelCtxs = [];
  const maps1: CanvasRenderingContext2D[] = [];
  for (let f = 0; f < F1; f++) {
    const fig = document.createElement('figure');
    kernelCtxs.push(makeCanvas(cfg.kernel1, 40, 'kernel', fig, `Filtro ${f + 1}`));
    maps1.push(makeCanvas(S1, 72, 'map', fig, `Mappa ${f + 1}`));
    m1.appendChild(fig);
  }
  stages.push({ layer: 1, ctxs: maps1, side: S1 });

  const addMaps = (layer: number, title: string, text: string, px: number) => {
    const [F, S] = L[layer].outShape;
    const maps = stageBlock(`${title} ${shapeText(L[layer].outShape)}`, text);
    stages.push({ layer, ctxs: Array.from({ length: F }, (_, f) => makeCanvas(S, px, 'map', maps, `Mappa ${f + 1}`)), side: S });
  };
  addMaps(2, 'Max pooling 2 × 2', 'Ogni quadratino 2 × 2 diventa un solo pixel, il più acceso: le mappe si dimezzano e piccoli spostamenti contano meno.', 48);
  addMaps(4, 'Convoluzione 3 × 3 + ReLU', 'Il secondo strato combina le mappe del primo: ogni filtro guarda tutte le mappe insieme e cerca forme più grandi.', 48);
  addMaps(5, 'Max pooling 2 × 2', `Ancora dimezzate: restano ${L[5].outShape.join(' × ')} = ${L[5].outShape.reduce((a, b) => a * b)} numeri, che lo strato denso trasforma nelle ${10} probabilità.`, 40);

  // Filtri del secondo strato: una riga per filtro, una colonna per mappa d'ingresso.
  const f2 = $('#filters2');
  f2.replaceChildren();
  f2.style.gridTemplateColumns = `auto repeat(${F1}, 26px)`;
  filter2Ctxs = [];
  const F2 = L[3].outShape[0];
  const corner = document.createElement('span');
  f2.appendChild(corner);
  for (let c = 0; c < F1; c++) {
    const h = document.createElement('span');
    h.className = 'col-head';
    h.textContent = String(c + 1);
    f2.appendChild(h);
  }
  for (let o = 0; o < F2; o++) {
    const h = document.createElement('span');
    h.className = 'row-head';
    h.textContent = String(o + 1);
    f2.appendChild(h);
    for (let c = 0; c < F1; c++) filter2Ctxs.push(makeCanvas(3, 26, 'kernel', f2, `Filtro ${o + 1}, mappa ${c + 1}`));
  }
  dirty = true;
}

function paintKernels(ctxs: CanvasRenderingContext2D[], W: Float32Array, k: number): void {
  let max = 0;
  for (let i = 0; i < W.length; i++) max = Math.max(max, Math.abs(W[i]));
  ctxs.forEach((ctx, n) => paintGrid(ctx, W.subarray(n * k * k, (n + 1) * k * k), k, (v) => (max > 0 ? v / max : 0), false));
}

const probs = new Float32Array(10);
function render(): void {
  requestAnimationFrame(render);
  if (!net || !dirty) return;
  dirty = false;
  const input = pad.toInput();
  paintDigit(seenCtx, input);
  const logits = net.forward(input);
  softmax(logits, probs);
  probBars.update(pad.empty ? null : probs);

  for (const st of stages) {
    const data = st.layer < 0 ? input : net.outputs[st.layer];
    const area = st.side * st.side;
    let max = 0;
    for (let i = 0; i < st.ctxs.length * area; i++) max = Math.max(max, data[i]);
    st.ctxs.forEach((ctx, f) => paintGrid(ctx, data.subarray(f * area, (f + 1) * area), st.side, (v) => (max > 0 ? v / max : 0), false));
  }
  const [conv1, conv2] = net.layers.filter((l): l is Conv2D => l instanceof Conv2D);
  paintKernels(kernelCtxs, conv1.W.w, conv1.k);
  paintKernels(filter2Ctxs, conv2.W.w, conv2.k);
}

// ---- Messaggi dal worker ----
worker.onmessage = (e: MessageEvent<FromCnnWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'ready':
      ready = true;
      testImages = msg.testImages;
      testLabels = msg.testLabels;
      statusEl.textContent = `Dati caricati: ${msg.trainCount.toLocaleString('it')} immagini di addestramento, ${msg.testLabels.length.toLocaleString('it')} di test.`;
      playBtn.disabled = false;
      setPlaying(false);
      if (pad.empty) randomSample();
      reset();
      break;
    case 'error':
      statusEl.textContent = `Errore nel caricamento dei dati: ${msg.message}`;
      playBtn.textContent = 'Errore';
      break;
    case 'model':
      buildViews(msg.config);
      break;
    case 'progress':
      if (!net) break;
      load(net.params(), msg.weights);
      dirty = true;
      $('#epoch').textContent = msg.epoch.toFixed(2);
      $('#steps').textContent = msg.steps.toLocaleString('it');
      if (msg.playing) $('#speed').textContent = Math.round(msg.samplesPerSec).toLocaleString('it');
      if (!Number.isNaN(msg.trainLoss)) {
        $('#train-loss').textContent = msg.trainLoss.toFixed(3);
        $('#train-acc').textContent = `${(msg.trainAcc * 100).toFixed(1)}%`;
        lossChart.push(msg.epoch, msg.trainLoss, null);
        accChart.push(msg.epoch, msg.trainAcc, null);
      }
      break;
    case 'test':
      $('#test-acc').textContent = `${(msg.accuracy * 100).toFixed(1)}%`;
      lossChart.push(msg.epoch, null, msg.loss);
      accChart.push(msg.epoch, null, msg.accuracy);
      $('#confusion-hint').textContent = `Sulle prime ${msg.count.toLocaleString('it')} immagini di test. Riga = classe vera, colonna = classe prevista.`;
      renderConfusion($<HTMLTableElement>('#confusion'), msg.confusion, ds().names, state.dataset === 'mnist' ? undefined : ds().names.map((n) => n.slice(0, 3)));
      break;
  }
};

loadData();
requestAnimationFrame(render);
