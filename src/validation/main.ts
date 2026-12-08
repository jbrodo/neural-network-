import '../style.css';
import GUI from 'lil-gui';
import { createRng } from '../util/random';
import { setupCanvas } from '../viz/heatmap';
import { MultiChart } from '../viz/multiChart';
import { BoundaryView } from '../viz/boundary';
import { DOMAIN, generate, type Dataset, type DatasetName } from '../data/datasets';
import { RegModel, type RegSettings } from '../optim/regularization';
import { snapshot, load } from '../deep/core';
import { EarlyStopper, foldOf, foldSplit, meanStd, subset } from './experiments';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
const pct = (v: number) => `${(v * 100).toFixed(0)}%`;
const SHAPES = { Cerchio: 'circle', 'Due lune': 'moons', XOR: 'xor', Spirale: 'spiral' };

const GRID = 40;
const gridX = new Float32Array(GRID * GRID * 2);
for (let r = 0; r < GRID; r++) {
  for (let c = 0; c < GRID; c++) {
    gridX[2 * (r * GRID + c)] = -DOMAIN + (2 * DOMAIN * (c + 0.5)) / GRID;
    gridX[2 * (r * GRID + c) + 1] = DOMAIN - (2 * DOMAIN * (r + 0.5)) / GRID;
  }
}
const drawModel = (view: BoundaryView, m: RegModel) => view.draw(m.predict(gridX, GRID * GRID), GRID, (v) => 2 * v - 1);
const settings = (hidden: number, lr = 0.01): RegSettings => ({ hidden, learningRate: lr, batchSize: 16, weightDecay: 0, dropout: 0 });

// =====================================================================
// 1. Arresto anticipato
// =====================================================================
const EVAL_EVERY = 20;
const MAX_STEPS = 8000;
const es = {
  dataset: 'circle' as DatasetName,
  noise: 0.35,
  trainPoints: 60,
  hidden: 32,
  learningRate: 0.003,
  patience: 25,
  autoStop: false,
  seed: 2,
};
let esTrain: Dataset;
let esVal: Dataset;
let esTest: Dataset;
let esModel: RegModel;
let stopper: EarlyStopper;
let bestWeights: Float32Array[] = [];
let esStep = 0;
let esPlaying = false;

const esGui = new GUI({ container: $('#es-controls'), title: 'Parametri', width: 260 });
const esData = esGui.addFolder('Dati');
esData.add(es, 'dataset', SHAPES).name('Forma').onChange(esNewData);
esData.add(es, 'noise', { basso: 0.2, medio: 0.35, alto: 0.5 }).name('Rumore').onChange(esNewData);
esData.add(es, 'trainPoints', [20, 40, 60, 120, 240]).name('Punti di train').onChange(esNewData);
const esNet = esGui.addFolder('Rete');
esNet.add(es, 'hidden', [8, 16, 32, 64, 128]).name('Neuroni per strato').onChange(esReset);
esNet.add(es, 'learningRate', [0.003, 0.01, 0.03]).name('Learning rate (Adam)').onChange(esReset);
const esStop = esGui.addFolder('Arresto anticipato');
esStop.add(es, 'autoStop').name('Fermati da solo');
esStop
  .add(es, 'patience', { '5 controlli': 5, '25 controlli': 25, '100 controlli': 100 })
  .name('Pazienza')
  .onChange((v: number) => (stopper.patience = v));
const esTip = document.createElement('p');
esTip.className = 'hint';
esTip.textContent = `La validazione viene misurata ogni ${EVAL_EVERY} passi (un "controllo"). Lascia spento "Fermati da solo" la prima volta, per vedere cosa succede continuando.`;
$('#es-controls').appendChild(esTip);

const esView = new BoundaryView($<HTMLCanvasElement>('#es-boundary'), 300);
esView.showTest = true;
const esChart = new MultiChart(
  $('#es-chart'),
  [
    { label: 'train', color: '#4e79a7' },
    { label: 'validazione', color: '#e15759' },
  ],
  { width: 420, height: 230, log: true, xLabel: 'passo' },
);
const showBest = $<HTMLInputElement>('#es-show-best');
showBest.onchange = () => esDraw();

function esNewData(): void {
  const rng = createRng(es.seed);
  esTrain = generate(es.dataset, es.trainPoints, es.noise, rng);
  esVal = generate(es.dataset, 60, es.noise, rng);
  esTest = generate(es.dataset, 300, es.noise, rng);
  esView.setData(esTrain, esVal);
  esReset();
}

function esReset(): void {
  esModel = new RegModel('none', settings(es.hidden, es.learningRate), es.seed);
  stopper = new EarlyStopper(es.patience);
  bestWeights = snapshot(esModel.net.params());
  esStep = 0;
  esChart.reset();
  esChart.marker = null;
  $('#es-test-out').innerHTML =
    '300 punti mai visti, né dalla rete né da te. Guardali solo alla fine: se usi il test per decidere qualcosa, diventa un secondo set di validazione e il voto non è più onesto.';
  esEvaluate();
  esDraw();
}

function esEvaluate(): void {
  const e = esModel.evaluate(esTrain, esVal);
  if (stopper.update(esStep, e.testLoss)) {
    bestWeights = snapshot(esModel.net.params());
    esChart.marker = { x: esStep, label: `migliore: ${esStep}` };
  }
  esChart.push(esStep, [e.trainLoss, e.testLoss]);
}

/** Esegue `fn` con i pesi migliori caricati, poi rimette quelli attuali. */
function withBest<T>(fn: () => T): T {
  const now = snapshot(esModel.net.params());
  load(esModel.net.params(), bestWeights);
  const out = fn();
  load(esModel.net.params(), now);
  return out;
}

function esDraw(): void {
  if (showBest.checked) withBest(() => drawModel(esView, esModel));
  else drawModel(esView, esModel);
  esChart.draw();
  $('#es-step').textContent = esStep.toLocaleString('it');
  $('#es-best').textContent = stopper.bestStep < 0 ? '–' : `${stopper.bestStep.toLocaleString('it')} (perdita ${stopper.best.toFixed(3)})`;
  $('#es-wait').textContent = `${stopper.waited} / ${stopper.patience}`;
}

function esSetPlaying(p: boolean): void {
  esPlaying = p;
  $('#es-play').textContent = p ? '⏸ Pausa' : '▶ Avvia';
}

$<HTMLButtonElement>('#es-play').onclick = () => {
  if (esStep >= MAX_STEPS) esReset();
  esSetPlaying(!esPlaying);
};
$<HTMLButtonElement>('#es-reset').onclick = esReset;
$<HTMLButtonElement>('#es-data').onclick = () => {
  es.seed++;
  esNewData();
};
$<HTMLButtonElement>('#es-test').onclick = () => {
  const last = esModel.evaluate(esTrain, esTest);
  const best = withBest(() => esModel.evaluate(esTrain, esTest));
  $('#es-test-out').innerHTML =
    `Accuratezza sul test con i pesi del <b>passo migliore</b> (${stopper.bestStep}): <b>${pct(best.testAcc)}</b>. ` +
    `Con i pesi <b>attuali</b> (passo ${esStep}): <b>${pct(last.testAcc)}</b>. ` +
    `Sul train invece: ${pct(best.trainAcc)} contro ${pct(last.trainAcc)}. Più passi rendono la rete più brava sul train, non per forza sul mondo.`;
};

function esTick(): void {
  const t0 = performance.now();
  while (performance.now() - t0 < 10 && esStep < MAX_STEPS) {
    esModel.step(esTrain);
    esStep++;
    if (esStep % EVAL_EVERY === 0) {
      esEvaluate();
      if (es.autoStop && stopper.shouldStop) {
        esSetPlaying(false);
        load(esModel.net.params(), bestWeights);
        showBest.checked = true;
        break;
      }
    }
  }
  if (esStep >= MAX_STEPS) esSetPlaying(false);
  esDraw();
}

// =====================================================================
// 2. Complessità del modello
// =====================================================================
const SIZES = [1, 2, 3, 4, 6, 8, 12, 16, 32, 64];
const SEEDS = [1, 2, 3];
const cx = { dataset: 'circle' as DatasetName, noise: 0.35, trainPoints: 40, steps: 3000, seed: 2 };
let cxTrain: Dataset;
let cxVal: Dataset;
let trainErr: number[] = [];
let valErr: number[] = [];
/** Lavoro in corso: indice della dimensione e del seme, modello e passi fatti. */
let job: { s: number; k: number; model: RegModel; step: number; tr: number; va: number } | null = null;

const cxGui = new GUI({ container: $('#cx-controls'), title: 'Parametri', width: 260 });
cxGui.add(cx, 'dataset', SHAPES).name('Forma').onChange(cxNewData);
cxGui.add(cx, 'noise', { basso: 0.2, medio: 0.35, alto: 0.5 }).name('Rumore').onChange(cxNewData);
cxGui.add(cx, 'trainPoints', [20, 40, 80, 160, 320]).name('Punti di train').onChange(cxNewData);
cxGui.add(cx, 'steps', [500, 1500, 3000, 6000]).name('Passi per rete').onChange(cxClear);
const cxTip = document.createElement('p');
cxTip.className = 'hint';
cxTip.textContent = 'Prova ad aumentare i punti di train: la parte destra della U si abbassa, perché con più dati anche una rete grande fatica a imparare il rumore a memoria.';
$('#cx-controls').appendChild(cxTip);

const cxCanvas = $<HTMLCanvasElement>('#cx-chart');
const CX_W = 440;
const CX_H = 260;
const cxCtx = setupCanvas(cxCanvas, CX_W, CX_H);
const thumbs = SIZES.map((h) => {
  const fig = document.createElement('figure');
  fig.className = 'thumb';
  const canvas = document.createElement('canvas');
  const view = new BoundaryView(canvas, 104);
  const cap = document.createElement('figcaption');
  cap.textContent = `${h} neuroni`;
  fig.append(canvas, cap);
  $('#cx-thumbs').appendChild(fig);
  return { view, cap, fig };
});

function cxNewData(): void {
  const rng = createRng(cx.seed + 100);
  cxTrain = generate(cx.dataset, cx.trainPoints, cx.noise, rng);
  cxVal = generate(cx.dataset, 300, cx.noise, rng);
  thumbs.forEach((t) => t.view.setData(cxTrain, cxVal));
  cxClear();
}

function cxClear(): void {
  job = null;
  trainErr = SIZES.map(() => NaN);
  valErr = SIZES.map(() => NaN);
  thumbs.forEach((t, i) => {
    t.view.draw(new Float32Array(GRID * GRID).fill(0.5), GRID, () => 0);
    t.cap.textContent = `${SIZES[i]} neuroni`;
    t.fig.classList.remove('chosen');
  });
  $('#cx-play').textContent = '▶ Avvia la prova';
  $('#cx-now').textContent = '–';
  cxDrawChart();
}

function cxStart(s: number, k: number, tr = 0, va = 0): void {
  job = { s, k, model: new RegModel('none', settings(SIZES[s]), SEEDS[k]), step: 0, tr, va };
}

function cxTick(): void {
  if (!job) return;
  const t0 = performance.now();
  while (job && performance.now() - t0 < 12) {
    job.model.step(cxTrain);
    job.step++;
    if (job.step < cx.steps) continue;
    const e = job.model.evaluate(cxTrain, cxVal);
    const tr = job.tr + (1 - e.trainAcc) / SEEDS.length;
    const va = job.va + (1 - e.testAcc) / SEEDS.length;
    if (job.k === 0) drawModel(thumbs[job.s].view, job.model);
    if (job.k + 1 < SEEDS.length) {
      cxStart(job.s, job.k + 1, tr, va);
    } else {
      trainErr[job.s] = tr;
      valErr[job.s] = va;
      thumbs[job.s].cap.textContent = `${SIZES[job.s]} neuroni · val ${pct(va)}`;
      if (job.s + 1 < SIZES.length) cxStart(job.s + 1, 0);
      else {
        job = null;
        $('#cx-play').textContent = '↺ Rifai la prova';
        const best = valErr.indexOf(Math.min(...valErr));
        thumbs[best].fig.classList.add('chosen');
      }
    }
  }
  $('#cx-now').textContent = job ? `${SIZES[job.s]} neuroni per strato, seme ${job.k + 1} di ${SEEDS.length}` : 'finito';
  cxDrawChart();
}

function cxDrawChart(): void {
  const ctx = cxCtx;
  const dpr = cxCanvas.width / CX_W;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, CX_W, CX_H);
  const L = 44;
  const R = 10;
  const T = 26;
  const B = 36;
  const hi = 0.55;
  const px = (i: number) => L + ((i + 0.5) / SIZES.length) * (CX_W - L - R);
  const py = (v: number) => T + (1 - v / hi) * (CX_H - T - B);
  ctx.font = '11px system-ui';
  ctx.strokeStyle = 'rgba(0,0,0,0.08)';
  ctx.fillStyle = '#888';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let v = 0; v <= 0.5; v += 0.1) {
    ctx.beginPath();
    ctx.moveTo(L, py(v));
    ctx.lineTo(CX_W - R, py(v));
    ctx.stroke();
    ctx.fillText(pct(v), L - 5, py(v));
  }
  ctx.textAlign = 'center';
  SIZES.forEach((h, i) => ctx.fillText(String(h), px(i), CX_H - B + 12));
  ctx.fillText('neuroni per strato nascosto', (L + CX_W) / 2, CX_H - 8);
  ctx.textAlign = 'left';
  ctx.fillText('← troppo semplice', L + 4, T - 14);
  ctx.textAlign = 'right';
  ctx.fillText('troppo complessa →', CX_W - R, T - 14);
  const line = (v: number[], color: string, label: string) => {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    let started = false;
    v.forEach((y, i) => {
      if (!Number.isFinite(y)) return;
      if (started) ctx.lineTo(px(i), py(y));
      else ctx.moveTo(px(i), py(y));
      started = true;
    });
    ctx.stroke();
    v.forEach((y, i) => {
      if (!Number.isFinite(y)) return;
      ctx.beginPath();
      ctx.arc(px(i), py(y), 3, 0, Math.PI * 2);
      ctx.fill();
    });
    const last = v.reduce((a, y, i) => (Number.isFinite(y) ? i : a), -1);
    if (last >= 0) {
      ctx.textAlign = 'right';
      ctx.textBaseline = 'bottom';
      ctx.fillText(label, px(last) - 6, py(v[last]) - 4);
      ctx.textBaseline = 'middle';
    }
  };
  line(trainErr, '#4e79a7', 'train');
  line(valErr, '#e15759', 'validazione');
  if (!job && valErr.every(Number.isFinite)) {
    const best = valErr.indexOf(Math.min(...valErr));
    ctx.strokeStyle = '#222';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(px(best), py(valErr[best]), 8, 0, Math.PI * 2);
    ctx.stroke();
  }
  if (trainErr.every((v) => !Number.isFinite(v)) && !job) {
    ctx.fillStyle = '#888';
    ctx.textAlign = 'center';
    ctx.fillText('Premi Avvia la prova', CX_W / 2, CX_H / 2);
  }
}

$<HTMLButtonElement>('#cx-play').onclick = () => {
  if (job) return;
  cxClear();
  cxStart(0, 0);
  $('#cx-play').textContent = 'In corso…';
};

// =====================================================================
// 3. Validazione incrociata
// =====================================================================
const kf = { dataset: 'circle' as DatasetName, noise: 0.35, points: 50, k: 5, hidden: 16, steps: 1500, seed: 1 };
let kfData: Dataset;
let folds: number[] = [];
let kfAcc: number[] = [];
let kfJob: { f: number; model: RegModel; train: Dataset; val: Dataset; step: number } | null = null;
let kfThumbs: { view: BoundaryView; cap: HTMLElement }[] = [];

const kfGui = new GUI({ container: $('#kf-controls'), title: 'Parametri', width: 260 });
kfGui.add(kf, 'dataset', SHAPES).name('Forma').onChange(kfNewData);
kfGui.add(kf, 'points', [30, 50, 100]).name('Punti in tutto').onChange(kfNewData);
kfGui.add(kf, 'k', [3, 5, 10]).name('k (numero di parti)').onChange(kfNewFolds);
kfGui.add(kf, 'hidden', [4, 16, 64]).name('Neuroni per strato').onChange(kfClear);

const strip = $<HTMLCanvasElement>('#kf-strip');
const STRIP_W = 440;

function kfNewData(): void {
  kfData = generate(kf.dataset, kf.points, kf.noise, createRng(kf.seed + 200));
  kfNewFolds();
}

function kfNewFolds(): void {
  folds = foldOf(kfData.n, kf.k, createRng(kf.seed + 300));
  $('#kf-thumbs').replaceChildren();
  kfThumbs = Array.from({ length: kf.k }, (_, f) => {
    const fig = document.createElement('figure');
    fig.className = 'thumb';
    const canvas = document.createElement('canvas');
    const view = new BoundaryView(canvas, 104);
    view.showTest = true;
    const { train, val } = foldSplit(folds, f);
    view.setData(subset(kfData, train), subset(kfData, val));
    const cap = document.createElement('figcaption');
    fig.append(canvas, cap);
    $('#kf-thumbs').appendChild(fig);
    return { view, cap };
  });
  kfClear();
}

function kfClear(): void {
  kfJob = null;
  kfAcc = [];
  kfThumbs.forEach((t, f) => {
    t.view.draw(new Float32Array(GRID * GRID).fill(0.5), GRID, () => 0);
    t.cap.textContent = `giro ${f + 1}`;
  });
  $('#kf-play').textContent = '▶ Avvia';
  kfRender();
}

function kfStart(f: number): void {
  const { train, val } = foldSplit(folds, f);
  kfJob = { f, model: new RegModel('none', settings(kf.hidden), kf.seed), train: subset(kfData, train), val: subset(kfData, val), step: 0 };
}

function kfTick(): void {
  if (!kfJob) return;
  const t0 = performance.now();
  while (kfJob && performance.now() - t0 < 12) {
    kfJob.model.step(kfJob.train);
    if (++kfJob.step < kf.steps) continue;
    const e = kfJob.model.evaluate(kfJob.train, kfJob.val);
    kfAcc.push(e.testAcc);
    drawModel(kfThumbs[kfJob.f].view, kfJob.model);
    kfThumbs[kfJob.f].cap.textContent = `giro ${kfJob.f + 1}: ${pct(e.testAcc)}`;
    if (kfJob.f + 1 < kf.k) kfStart(kfJob.f + 1);
    else {
      kfJob = null;
      $('#kf-play').textContent = '↺ Rifai';
    }
  }
  kfRender();
}

function kfRender(): void {
  // Striscia: una riga per giro, una cella per punto; arancione = validazione in quel giro.
  const n = kfData.n;
  const cell = Math.min(14, Math.floor((STRIP_W - 60) / n));
  const W = 60 + cell * n;
  const rowH = Math.max(cell, 13);
  const H = kf.k * (rowH + 3) + 4;
  const ctx = setupCanvas(strip, W, H);
  const dpr = strip.width / W;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  // Ordina i punti per parte, così le parti si vedono come blocchi.
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => folds[a] - folds[b] || a - b);
  ctx.font = '11px system-ui';
  ctx.textBaseline = 'middle';
  for (let f = 0; f < kf.k; f++) {
    const y = 4 + f * (rowH + 3);
    const active = kfJob?.f === f;
    ctx.fillStyle = active ? '#222' : '#888';
    ctx.fillText(`giro ${f + 1}`, 0, y + rowH / 2);
    order.forEach((i, pos) => {
      ctx.fillStyle = folds[i] === f ? '#e07a3f' : f < kfAcc.length || active ? '#9cc3e4' : '#e3e3df';
      ctx.fillRect(60 + pos * cell, y, cell - 1, rowH);
    });
  }
  // Tabella dei risultati
  const rows = kfAcc.map((a, f) => `<tr><td>giro ${f + 1}</td><td class="num">${pct(a)}</td></tr>`).join('');
  let summary = '';
  if (kfAcc.length === kf.k) {
    const { mean, std } = meanStd(kfAcc);
    summary = `<tr><th>media ± dev.</th><th class="num">${pct(mean)} ± ${pct(std)}</th></tr><tr><td colspan="2" class="hint">Con una sola divisione avresti letto un numero qualsiasi tra ${pct(Math.min(...kfAcc))} e ${pct(Math.max(...kfAcc))}.</td></tr>`;
    $('#kf-mean').textContent = `${pct(mean)} ± ${pct(std)}`;
  } else $('#kf-mean').textContent = '–';
  $<HTMLTableElement>('#kf-table').innerHTML =
    `<tr><td colspan="2" class="hint"><i class="dot" style="background:#e07a3f;border-radius:2px"></i>validazione <i class="dot" style="background:#9cc3e4;border-radius:2px;margin-left:10px"></i>train</td></tr>` +
    `<tr><th>Giro</th><th class="num">Accuratezza di validazione</th></tr>${rows}${summary}`;
}

$<HTMLButtonElement>('#kf-play').onclick = () => {
  if (kfJob) return;
  kfClear();
  kfStart(0);
  $('#kf-play').textContent = 'In corso…';
};
$<HTMLButtonElement>('#kf-data').onclick = () => {
  kf.seed++;
  kfNewData();
};

// =====================================================================
function loop(): void {
  requestAnimationFrame(loop);
  if (esPlaying) esTick();
  cxTick();
  kfTick();
}

esNewData();
cxNewData();
kfNewData();
requestAnimationFrame(loop);
