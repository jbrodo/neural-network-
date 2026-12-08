import '../style.css';
import GUI from 'lil-gui';
import { createRng } from '../util/random';
import { load } from '../deep/core';
import type { Sequential } from '../deep/layers';
import { PIXELS } from '../mnist/data';
import { buildCnn, type CnnConfig } from '../cnn/model';
import type { CnnParams, FromCnnWorker, ToCnnWorker } from '../cnn/protocol';
import { setupCanvas } from '../viz/heatmap';
import { sequential } from '../viz/colors';
import { BoundaryView } from '../viz/boundary';
import { DOMAIN, generate, type Dataset, type DatasetName } from '../data/datasets';
import { RegModel } from '../optim/regularization';
import { fitTemperature, reliability, softmaxT, type Reliability } from './calib';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

// =====================================================================
// 1. Calibrazione di una CNN
// =====================================================================
const DATASETS = {
  mnist: { label: 'Cifre (MNIST)', dir: 'mnist/' },
  fashion: { label: 'Moda (Fashion-MNIST)', dir: 'fashion/' },
};
type CnnData = keyof typeof DATASETS;
const CONFIG: CnnConfig = { filters1: 8, kernel1: 5, filters2: 16, seed: 1 };
const PARAMS: CnnParams = { learningRate: 0.002, batchSize: 16 };
const N_CAL = 1000;
const N_EVAL = 2000;
const C = 10;
const state = { dataset: 'fashion' as CnnData, T: 1, auto: true };

const worker = new Worker(new URL('../cnn/worker.ts', import.meta.url), { type: 'module' });
const send = (m: ToCnnWorker) => worker.postMessage(m);

const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
gui.add(state, 'dataset', Object.fromEntries(Object.entries(DATASETS).map(([k, v]) => [v.label, k]))).name('Dati').onChange(loadData);
gui.add(state, 'auto').name('T scelta in automatico').onChange(() => {
  if (state.auto && fitted) state.T = Math.round(fitted * 100) / 100;
  tCtl.updateDisplay();
  renderCalib();
});
const tCtl = gui
  .add(state, 'T', 0.25, 5, 0.01)
  .name('Temperatura T')
  .onChange(() => {
    state.auto = false;
    gui.controllersRecursive().forEach((c) => c.updateDisplay());
    renderCalib();
  });
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent =
  'Misura subito, con la rete appena nata, poi dopo qualche secondo di allenamento e poi dopo qualche epoca: la calibrazione cambia durante l’allenamento. Prova anche a muovere T a mano e guarda l’ECE.';
$('#controls').appendChild(tip);

let net: Sequential | null = null;
let ready = false;
let playing = false;
let testImages: Uint8Array | null = null;
let testLabels: Uint8Array | null = null;
let logits: Float32Array | null = null;
let fitted = 0;
let job: { i: number; net: Sequential; out: Float32Array } | null = null;
const playBtn = $<HTMLButtonElement>('#play');

function loadData(): void {
  ready = false;
  playBtn.disabled = true;
  playBtn.textContent = 'Caricamento…';
  $('#status').textContent = 'Caricamento delle immagini…';
  send({ type: 'pause' });
  send({ type: 'init', baseUrl: new URL(DATASETS[state.dataset].dir, document.baseURI).href });
  logits = null;
  renderCalib();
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
$<HTMLButtonElement>('#measure').onclick = () => {
  if (!net || !testLabels) return;
  const copy = buildCnn(CONFIG, createRng(0));
  load(copy.params(), net.params().map((p) => p.w.slice()));
  job = { i: 0, net: copy, out: new Float32Array((N_CAL + N_EVAL) * C) };
};

function measureTick(): void {
  if (!job || !testImages) return;
  const total = Math.min(N_CAL + N_EVAL, testLabels!.length);
  const x = new Float32Array(PIXELS);
  const t0 = performance.now();
  while (job.i < total && performance.now() - t0 < 14) {
    for (let k = 0; k < PIXELS; k++) x[k] = testImages[job.i * PIXELS + k] / 255;
    job.out.set(job.net.forward(x), job.i * C);
    job.i++;
  }
  $('#status').textContent = `Calcolo le risposte della rete: ${job.i} di ${total} immagini…`;
  if (job.i < total) return;
  logits = job.out;
  job = null;
  fitted = fitTemperature(logits.subarray(0, N_CAL * C), testLabels!.subarray(0, N_CAL), C);
  if (state.auto) state.T = Math.round(fitted * 100) / 100;
  tCtl.updateDisplay();
  $('#status').textContent = `T scelta sulle 1000 immagini di calibrazione: ${fitted.toFixed(2)} (${fitted > 1.05 ? 'la rete era troppo sicura: le probabilità vanno ammorbidite' : fitted < 0.95 ? 'la rete era troppo prudente: le probabilità vanno rese più nette' : 'la rete era già quasi calibrata'}).`;
  renderCalib();
}

const REL = 240;
const relCtx = [setupCanvas($<HTMLCanvasElement>('#rel0'), REL, REL), setupCanvas($<HTMLCanvasElement>('#rel1'), REL, REL)];
const HW = 400;
const HH = 200;
const histCtx = setupCanvas($<HTMLCanvasElement>('#hist'), HW, HH);

function drawReliability(ctx: CanvasRenderingContext2D, r: Reliability | null, color: string): void {
  const dpr = ctx.canvas.width / REL;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, REL, REL);
  const L = 34;
  const B = 28;
  const T = 8;
  const R = 8;
  const S = REL - L - R;
  const px = (v: number) => L + v * S;
  const py = (v: number) => T + (1 - v) * (REL - T - B);
  ctx.font = '10px system-ui';
  ctx.fillStyle = '#888';
  ctx.strokeStyle = 'rgba(0,0,0,0.08)';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let v = 0; v <= 1.001; v += 0.25) {
    ctx.beginPath();
    ctx.moveTo(L, py(v));
    ctx.lineTo(REL - R, py(v));
    ctx.stroke();
    ctx.fillText(`${v * 100}%`, L - 4, py(v));
  }
  ctx.textAlign = 'center';
  ctx.fillText('fiducia', (L + REL) / 2, REL - 6);
  ctx.fillText('0', px(0), REL - B + 10);
  ctx.fillText('100%', px(1) - 8, REL - B + 10);
  if (r) {
    const bins = r.count.length;
    r.acc.forEach((a, b) => {
      if (!Number.isFinite(a)) return;
      const x0 = px(b / bins) + 1;
      const w = S / bins - 2;
      ctx.fillStyle = color;
      ctx.fillRect(x0, py(a), w, py(0) - py(a));
      // divario fino alla fiducia media del gruppo
      const c = r.conf[b];
      ctx.fillStyle = a < c ? 'rgba(214,39,40,0.35)' : 'rgba(44,160,44,0.35)';
      ctx.fillRect(x0, py(Math.max(a, c)), w, Math.abs(py(a) - py(c)));
    });
  } else {
    ctx.fillStyle = '#888';
    ctx.fillText('Premi Misura', (L + REL) / 2, REL / 2);
  }
  ctx.strokeStyle = '#222';
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(px(0), py(0));
  ctx.lineTo(px(1), py(1));
  ctx.stroke();
  ctx.setLineDash([]);
  if (r) {
    ctx.fillStyle = '#222';
    ctx.textAlign = 'left';
    ctx.font = '600 11px system-ui';
    ctx.fillText(`ECE ${pct(r.ece)}`, L + 6, T + 10);
  }
}

function drawHist(): void {
  const ctx = histCtx;
  const dpr = ctx.canvas.width / HW;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, HW, HH);
  if (!logits) return;
  const BINS = 20;
  const counts = [new Array<number>(BINS).fill(0), new Array<number>(BINS).fill(0)];
  const p = new Float32Array(C);
  for (let i = N_CAL; i < N_CAL + N_EVAL && i * C < logits.length; i++) {
    [1, state.T].forEach((T, s) => {
      softmaxT(logits!.subarray(i * C, (i + 1) * C), T, p);
      counts[s][Math.min(BINS - 1, Math.floor(Math.max(...p) * BINS))]++;
    });
  }
  const max = Math.max(...counts[0], ...counts[1], 1);
  const L = 10;
  const B = 24;
  const W = (HW - 2 * L) / BINS;
  ctx.font = '10px system-ui';
  ctx.fillStyle = '#888';
  ctx.textAlign = 'center';
  [0, 0.25, 0.5, 0.75, 1].forEach((v) => ctx.fillText(`${v * 100}%`, L + v * (HW - 2 * L), HH - 8));
  counts.forEach((cs, s) => {
    ctx.fillStyle = s === 0 ? 'rgba(127,127,127,0.55)' : 'rgba(106,61,154,0.55)';
    cs.forEach((c, b) => {
      const h = Math.sqrt(c / max) * (HH - B - 6);
      ctx.fillRect(L + b * W + (s ? W / 2 : 1), HH - B - h, W / 2 - 1, h);
    });
  });
  ctx.fillStyle = '#888';
  ctx.textAlign = 'left';
  ctx.fillText('altezza ∝ √conteggio', L, 10);
}

function renderCalib(): void {
  const labels = testLabels?.subarray(N_CAL, N_CAL + N_EVAL);
  const ev = logits?.subarray(N_CAL * C);
  const r0 = ev && labels ? reliability(ev, labels, C, 1) : null;
  const r1 = ev && labels ? reliability(ev, labels, C, state.T) : null;
  drawReliability(relCtx[0], r0, '#9aa0a6');
  drawReliability(relCtx[1], r1, '#8e6bbf');
  $('#rel1-cap').textContent = `Con temperature scaling (T = ${state.T.toFixed(2)})`;
  drawHist();
  $('#acc').textContent = r0 ? pct(r0.accuracy) : '–';
  $('#ece0').textContent = r0 ? pct(r0.ece) : '–';
  $('#ece1').textContent = r1 ? pct(r1.ece) : '–';
  $('#temp').textContent = logits ? state.T.toFixed(2) : '–';
}

worker.onmessage = (e: MessageEvent<FromCnnWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'ready':
      ready = true;
      testImages = msg.testImages;
      testLabels = msg.testLabels;
      $('#status').textContent = 'Dati caricati. Premi Misura per vedere la rete appena nata, poi Allena e misura di nuovo.';
      playBtn.disabled = false;
      setPlaying(false);
      send({ type: 'reset', config: CONFIG, params: PARAMS });
      break;
    case 'error':
      $('#status').textContent = `Errore nel caricamento dei dati: ${msg.message}`;
      break;
    case 'model':
      net = buildCnn(msg.config, createRng(0));
      break;
    case 'progress':
      if (!net) break;
      $('#epoch').textContent = msg.epoch.toFixed(2);
      load(net.params(), msg.weights);
      break;
  }
};

// =====================================================================
// 2. Incertezza su un problema 2D: ensemble e MC dropout
// =====================================================================
const MEMBERS = 5;
const MC_SAMPLES = 20;
const u = { dataset: 'moons' as DatasetName, points: 40, hidden: 32, seed: 1 };
let uTrain: Dataset;
let ensemble: RegModel[] = [];
let dropNet: RegModel;
let uStep = 0;
let uPlaying = false;
const U_MAX = 4000;

const uGui = new GUI({ container: $('#u-controls'), title: 'Parametri', width: 260 });
uGui.add(u, 'dataset', { 'Due lune': 'moons', Cerchio: 'circle', XOR: 'xor', 'Due nuvole': 'gauss' }).name('Forma').onChange(uNewData);
uGui.add(u, 'points', [10, 20, 40, 100, 300]).name('Punti di train').onChange(uNewData);
uGui.add(u, 'hidden', [16, 32, 64]).name('Neuroni per strato').onChange(uReset);

const GRID = 40;
const gridX = new Float32Array(GRID * GRID * 2);
for (let r = 0; r < GRID; r++) {
  for (let c = 0; c < GRID; c++) {
    gridX[2 * (r * GRID + c)] = -DOMAIN + (2 * DOMAIN * (c + 0.5)) / GRID;
    gridX[2 * (r * GRID + c) + 1] = DOMAIN - (2 * DOMAIN * (r + 0.5)) / GRID;
  }
}
const CARDS = [
  { title: 'Una rete sola', text: 'Probabilità della classe blu. Sicura ovunque, anche dove non ha visto niente.', unc: false },
  { title: 'Media di 5 reti (ensemble)', text: 'Media delle cinque probabilità: più sfumata lontano dai dati.', unc: false },
  { title: 'Disaccordo fra le 5 reti', text: 'Viola = le reti rispondono in modo diverso: incertezza del modello.', unc: true },
  { title: 'MC dropout: 20 risposte', text: 'Viola = la stessa rete con neuroni spenti a caso cambia idea.', unc: true },
];
const uViews = CARDS.map((k) => {
  const card = document.createElement('figure');
  card.className = 'reg-card';
  const h = document.createElement('figcaption');
  h.innerHTML = `<b>${k.title}</b>`;
  const canvas = document.createElement('canvas');
  const view = new BoundaryView(canvas, 190);
  if (k.unc) view.color = sequential;
  const p = document.createElement('p');
  p.className = 'hint';
  p.textContent = k.text;
  card.append(h, canvas, p);
  $('#u-cards').appendChild(card);
  return view;
});

function uNewData(): void {
  uTrain = generate(u.dataset, u.points, 0.25, createRng(u.seed + 500));
  // per i dati "due nuvole" e gli altri, i punti stanno nella parte centrale del piano
  uViews.forEach((v) => v.setData(uTrain, uTrain));
  uReset();
}
function uReset(): void {
  const s = { hidden: u.hidden, learningRate: 0.01, batchSize: 16, weightDecay: 0, dropout: 0.3 };
  ensemble = Array.from({ length: MEMBERS }, (_, k) => new RegModel('none', s, 10 + k));
  dropNet = new RegModel('dropout', s, 10);
  uStep = 0;
  uRender();
}

function uRender(): void {
  const N = GRID * GRID;
  const preds = ensemble.map((m) => m.predict(gridX, N));
  const mean = new Float32Array(N);
  const std = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let s = 0;
    for (const p of preds) s += p[i];
    mean[i] = s / MEMBERS;
    let v = 0;
    for (const p of preds) v += (p[i] - mean[i]) ** 2;
    std[i] = Math.sqrt(v / MEMBERS);
  }
  const mcSum = new Float32Array(N);
  const mcSq = new Float32Array(N);
  for (let s = 0; s < MC_SAMPLES; s++) {
    const out = dropNet.net.forward(gridX, N, true);
    for (let i = 0; i < N; i++) {
      const p = 1 / (1 + Math.exp(-out[i]));
      mcSum[i] += p;
      mcSq[i] += p * p;
    }
  }
  const mcStd = mcSum.map((s, i) => Math.sqrt(Math.max(0, mcSq[i] / MC_SAMPLES - (s / MC_SAMPLES) ** 2)));
  const prob = (v: number) => 2 * v - 1;
  const unc = (v: number) => v / 0.3;
  uViews[0].draw(preds[0], GRID, prob);
  uViews[1].draw(mean, GRID, prob);
  uViews[2].draw(std, GRID, unc);
  uViews[3].draw(mcStd, GRID, unc);
  $('#u-step').textContent = uStep.toLocaleString('it');
}

function uSetPlaying(p: boolean): void {
  uPlaying = p;
  $('#u-play').textContent = p ? '⏸ Pausa' : '▶ Avvia';
}
$<HTMLButtonElement>('#u-play').onclick = () => {
  if (uStep >= U_MAX) uReset();
  uSetPlaying(!uPlaying);
};
$<HTMLButtonElement>('#u-reset').onclick = uReset;
$<HTMLButtonElement>('#u-data').onclick = () => {
  u.seed++;
  uNewData();
};

// =====================================================================
let frame = 0;
function loop(): void {
  requestAnimationFrame(loop);
  frame++;
  measureTick();
  if (uPlaying) {
    const t0 = performance.now();
    while (performance.now() - t0 < 12 && uStep < U_MAX) {
      for (const m of ensemble) m.step(uTrain);
      dropNet.step(uTrain);
      uStep++;
    }
    if (uStep >= U_MAX) uSetPlaying(false);
    if (frame % 8 === 0 || !uPlaying) uRender();
  }
}

loadData();
uNewData();
requestAnimationFrame(loop);
