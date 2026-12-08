import '../style.css';
import GUI from 'lil-gui';
import { MLP } from '../nn/mlp';
import type { ActivationName } from '../nn/activations';
import type { OptimizerName } from '../nn/optimizer';
import { createRng } from '../util/random';
import { LossChart } from '../viz/lossChart';
import { paintGrid } from '../viz/heatmap';
import { NEG, POS } from '../viz/colors';
import { DrawPad, paintDigit } from './draw';
import { PIXELS, SIDE } from './data';
import type { Engine, FromMnistWorker, MnistConfig, MnistParams, ToMnistWorker, Weights } from './protocol';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;

/** La stessa pagina serve due dataset di immagini 28 × 28 con 10 classi: lo sceglie <body data-dataset>. */
const DATASETS = {
  mnist: {
    dir: 'mnist/',
    names: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
    short: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
  },
  fashion: {
    dir: 'fashion/',
    names: ['Maglietta', 'Pantaloni', 'Maglione', 'Vestito', 'Cappotto', 'Sandalo', 'Camicia', 'Sneaker', 'Borsa', 'Stivaletto'],
    short: ['Mag', 'Pan', 'Mgl', 'Ves', 'Cap', 'San', 'Cam', 'Snk', 'Bor', 'Sti'],
  },
};
const ds = DATASETS[(document.body.dataset.dataset as keyof typeof DATASETS) ?? 'mnist'] ?? DATASETS.mnist;
const MAX_WEIGHT_IMAGES = 64;

const state = {
  hidden: '64',
  activation: 'relu' as ActivationName,
  learningRate: 0.001,
  batchSize: 32,
  optimizer: 'adam' as OptimizerName,
  l2: 0,
  seed: 1,
  engine: 'cpu' as Engine,
};

function parseHidden(text: string): number[] | null {
  const parts = text.trim().split(/[,\s]+/).filter(Boolean).map(Number);
  if (parts.length < 1 || parts.length > 3 || parts.some((n) => !Number.isInteger(n) || n < 1 || n > 512)) return null;
  return parts;
}
const config = (): MnistConfig => ({ hidden: parseHidden(state.hidden) ?? [64], activation: state.activation, seed: state.seed });
const params = (): MnistParams => ({ learningRate: state.learningRate, batchSize: state.batchSize, optimizer: state.optimizer, l2: state.l2 });

const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
const send = (m: ToMnistWorker) => worker.postMessage(m);

const playBtn = $<HTMLButtonElement>('#play');
const statusEl = $('#status');
const lossChart = new LossChart($('#loss'), 420, { labels: ['train (media mobile)', 'test'], height: 160 });
const accChart = new LossChart($('#acc'), 420, { labels: ['train (media mobile)', 'test'], height: 160, digits: 3 });

let playing = false;
let ready = false;
let model: MLP | null = null;
let weights: Weights[] | null = null;
let testImages: Uint8Array | null = null;
let testLabels: Uint8Array | null = null;
let dirtyWeights = false;
let dirtyDrawing = true;

// ---- Controlli ----
const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
const net = gui.addFolder('Rete');
const hiddenCtl = net.add(state, 'hidden').name('Strati nascosti');
hiddenCtl.onFinishChange((v: string) => {
  hiddenCtl.domElement.classList.toggle('invalid', parseHidden(v) === null);
  if (parseHidden(v)) reset();
});
net.add(state, 'activation', { ReLU: 'relu', tanh: 'tanh', sigmoide: 'sigmoid' }).name('Attivazione').onChange(reset);
const tr = gui.addFolder('Allenamento');
const live = () => send({ type: 'params', params: params() });
tr.add(state, 'learningRate', [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]).name('Learning rate').onChange(live);
tr.add(state, 'batchSize', 1, 512, 1).name('Batch').onChange(live);
tr.add(state, 'optimizer', { Adam: 'adam', SGD: 'sgd' }).name('Ottimizzatore').onChange(live);
tr.add(state, 'l2', [0, 0.0001, 0.001, 0.01]).name('Regolarizz. L2').onChange(live);
const engineCtl = gui
  .add(state, 'engine', { CPU: 'cpu', 'GPU (WebGPU)': 'gpu' })
  .name('Motore')
  .onChange((v: Engine) => send({ type: 'engine', engine: v }))
  .disable();
const gpuInfoEl = document.createElement('p');
gpuInfoEl.className = 'hint gpu-info';
$('#controls').appendChild(gpuInfoEl);
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent =
  "Con SGD prova learning rate 0.1. Con un po' di regolarizzazione L2 (0.001) le immagini dei pesi diventano più pulite. Per vedere la differenza tra CPU e GPU prova 512 neuroni e batch 256, poi cambia motore e guarda gli esempi al secondo.";
$('#controls').appendChild(tip);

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
const pad = new DrawPad($<HTMLCanvasElement>('#pad'), () => (dirtyDrawing = true));
const sampleLabel = $('#sample-label');
$<HTMLButtonElement>('#clear').onclick = () => {
  pad.clear();
  sampleLabel.textContent = '';
};
$<HTMLButtonElement>('#sample').onclick = () => {
  if (!testImages || !testLabels) return;
  const n = Math.floor(Math.random() * testLabels.length);
  pad.setImage(testImages.subarray(n * PIXELS, (n + 1) * PIXELS));
  sampleLabel.textContent = `Immagine di test n° ${n + 1}, etichetta vera: ${ds.names[testLabels[n]]}`;
};
$<HTMLCanvasElement>('#pad').addEventListener('pointerdown', () => (sampleLabel.textContent = ''));
const seenCtx = $<HTMLCanvasElement>('#seen').getContext('2d')!;

const probsEl = $('#probs');
const probBars: HTMLDivElement[] = [];
const probPcts: HTMLSpanElement[] = [];
for (let d = 0; d < 10; d++) {
  const label = document.createElement('b');
  label.textContent = ds.names[d];
  const track = document.createElement('div');
  const bar = document.createElement('div');
  bar.className = 'bar';
  track.appendChild(bar);
  const pct = document.createElement('span');
  pct.className = 'pct';
  probsEl.append(label, track, pct);
  probBars.push(bar);
  probPcts.push(pct);
}

// ---- Pesi del primo strato come immagini ----
const weightsEl = $('#weights');
let weightCtxs: CanvasRenderingContext2D[] = [];
const hiddenActsEl = $('#hidden-acts');
let actCells: HTMLDivElement[] = [];

function buildModelViews(sizes: number[], activation: ActivationName): void {
  model = new MLP(sizes, activation, createRng(0));
  const nShow = Math.min(sizes[1], MAX_WEIGHT_IMAGES);
  weightsEl.replaceChildren();
  weightCtxs = Array.from({ length: nShow }, (_, j) => {
    const c = document.createElement('canvas');
    c.width = c.height = SIDE;
    c.title = `Neurone ${j + 1}`;
    weightsEl.appendChild(c);
    return c.getContext('2d')!;
  });
  if (sizes[1] > MAX_WEIGHT_IMAGES) {
    const note = document.createElement('span');
    note.className = 'hint';
    note.textContent = `(mostrati i primi ${MAX_WEIGHT_IMAGES} di ${sizes[1]})`;
    weightsEl.appendChild(note);
  }
  hiddenActsEl.replaceChildren();
  actCells = Array.from({ length: sizes[1] }, (_, j) => {
    const d = document.createElement('div');
    d.title = `Neurone ${j + 1}`;
    hiddenActsEl.appendChild(d);
    return d;
  });
}

// ---- Matrice di confusione ed errori ----
const confusionEl = $<HTMLTableElement>('#confusion');
function renderConfusion(conf: Uint32Array): void {
  const rows: string[] = ['<tr><th></th>' + Array.from({ length: 10 }, (_, p) => `<th title="${ds.names[p]}">${ds.short[p]}</th>`).join('') + '</tr>'];
  for (let t = 0; t < 10; t++) {
    let total = 0;
    for (let p = 0; p < 10; p++) total += conf[t * 10 + p];
    const cells = Array.from({ length: 10 }, (_, p) => {
      const v = conf[t * 10 + p];
      const frac = total ? v / total : 0;
      const k = t === p ? frac : Math.min(1, frac * 5);
      const base = t === p ? POS : NEG;
      const bg = `rgba(${base.join(',')},${(k * 0.9).toFixed(2)})`;
      const color = k > 0.55 ? '#fff' : '#333';
      return `<td style="background:${bg};color:${color}" title="vera ${ds.names[t]}, prevista ${ds.names[p]}: ${v}">${v || ''}</td>`;
    });
    rows.push(`<tr><th title="${ds.names[t]}">${ds.short[t]}</th>${cells.join('')}</tr>`);
  }
  confusionEl.innerHTML = rows.join('');
}

const errorsEl = $('#errors');
function renderErrors(pred: Uint8Array): void {
  if (!testImages || !testLabels) return;
  errorsEl.replaceChildren();
  let shown = 0;
  for (let n = 0; n < pred.length && shown < 40; n++) {
    if (pred[n] === testLabels[n]) continue;
    const fig = document.createElement('figure');
    const c = document.createElement('canvas');
    c.width = c.height = SIDE;
    paintDigit(c.getContext('2d')!, testImages.subarray(n * PIXELS, (n + 1) * PIXELS), true);
    const cap = document.createElement('figcaption');
    cap.textContent = `${ds.short[testLabels[n]]} → ${ds.short[pred[n]]}`;
    fig.title = `vera: ${ds.names[testLabels[n]]}, prevista: ${ds.names[pred[n]]}`;
    fig.append(c, cap);
    errorsEl.appendChild(fig);
    shown++;
  }
}

// ---- Messaggi dal worker ----
worker.onmessage = (e: MessageEvent<FromMnistWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'ready':
      ready = true;
      testImages = msg.testImages;
      testLabels = msg.testLabels;
      statusEl.textContent = `Dati caricati: ${msg.trainCount.toLocaleString('it')} immagini di addestramento, ${msg.testLabels.length.toLocaleString('it')} di test.`;
      playBtn.disabled = false;
      setPlaying(false);
      reset();
      break;
    case 'error':
      statusEl.textContent = `Errore nel caricamento dei dati: ${msg.message}`;
      playBtn.textContent = 'Errore';
      break;
    case 'gpu':
      if (msg.available) {
        engineCtl.enable();
        gpuInfoEl.textContent = `GPU trovata: ${msg.info}.`;
        if (state.engine === 'cpu' && !gpuInfoEl.dataset.init) {
          state.engine = 'gpu';
          engineCtl.updateDisplay();
          send({ type: 'engine', engine: 'gpu' });
        }
        gpuInfoEl.dataset.init = '1';
      } else {
        engineCtl.disable();
        if (state.engine === 'gpu') {
          state.engine = 'cpu';
          engineCtl.updateDisplay();
          send({ type: 'engine', engine: 'cpu' });
        }
        gpuInfoEl.textContent = `WebGPU non disponibile: ${msg.info} Si usa la CPU.`;
      }
      break;
    case 'gpuCheck': {
      const ok = msg.maxDiff < 1e-4;
      const check = document.createElement('span');
      check.className = ok ? 'ok' : 'bad';
      check.textContent = ok
        ? ` Verifica: un passo sulla GPU e lo stesso passo sulla CPU danno gli stessi pesi (differenza massima ${msg.maxDiff.toExponential(1)}).`
        : ` Attenzione: GPU e CPU danno pesi diversi (differenza massima ${msg.maxDiff.toExponential(1)}).`;
      gpuInfoEl.querySelector('span')?.remove();
      gpuInfoEl.appendChild(check);
      break;
    }
    case 'engine':
      state.engine = msg.engine;
      engineCtl.updateDisplay();
      $('#engine').textContent = msg.engine === 'gpu' ? 'GPU' : 'CPU';
      break;
    case 'model':
      buildModelViews(msg.sizes, msg.activation);
      break;
    case 'progress':
      weights = msg.weights;
      dirtyWeights = true;
      $('#epoch').textContent = msg.epoch.toFixed(2);
      $('#steps').textContent = msg.steps.toLocaleString('it');
      $('#engine').textContent = msg.engine === 'gpu' ? 'GPU' : 'CPU';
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
      renderConfusion(msg.confusion);
      renderErrors(msg.predictions);
      break;
  }
};

// ---- Disegno a ogni fotogramma ----
function render(): void {
  requestAnimationFrame(render);
  if (!model || !weights) return;

  if (dirtyWeights) {
    model.layers.forEach((layer, l) => {
      layer.W.set(weights![l].W);
      layer.b.set(weights![l].b);
    });
    const first = model.layers[0];
    weightCtxs.forEach((ctx, j) => {
      const row = first.W.subarray(j * PIXELS, (j + 1) * PIXELS);
      let max = 0;
      for (let k = 0; k < PIXELS; k++) max = Math.max(max, Math.abs(row[k]));
      paintGrid(ctx, row, SIDE, (v) => (max > 0 ? v / max : 0), false);
    });
  }

  if (dirtyWeights || dirtyDrawing) {
    dirtyWeights = dirtyDrawing = false;
    const input = pad.toInput();
    paintDigit(seenCtx, input);
    const cache = model.forward(input);
    const out = cache.a[cache.a.length - 1];
    const best = model.classify(out);
    for (let d = 0; d < 10; d++) {
      const p = pad.empty ? 0 : out[d];
      probBars[d].style.width = `${(p * 100).toFixed(1)}%`;
      probBars[d].classList.toggle('top', !pad.empty && d === best);
      probPcts[d].textContent = pad.empty ? '' : `${(p * 100).toFixed(0)}%`;
    }
    const acts = cache.a[1];
    let max = 0;
    for (let j = 0; j < acts.length; j++) max = Math.max(max, Math.abs(acts[j]));
    const ranked = Array.from(acts, (v, j) => [v, j] as const).sort((a, b) => b[0] - a[0]);
    const hot = new Set(pad.empty ? [] : ranked.slice(0, 5).map(([, j]) => j));
    actCells.forEach((cell, j) => {
      const k = pad.empty || max === 0 ? 0 : Math.abs(acts[j]) / max;
      const base = acts[j] >= 0 ? POS : NEG;
      cell.style.background = `rgba(${base.join(',')},${(0.08 + k * 0.92).toFixed(2)})`;
    });
    weightCtxs.forEach((ctx, j) => ctx.canvas.classList.toggle('hot', hot.has(j)));
  }
}

statusEl.textContent = 'Caricamento delle immagini…';
send({ type: 'init', baseUrl: new URL(ds.dir, document.baseURI).href });
requestAnimationFrame(render);
