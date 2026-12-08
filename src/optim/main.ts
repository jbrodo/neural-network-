import '../style.css';
import GUI from 'lil-gui';
import { gaussian, createRng } from '../util/random';
import { setupCanvas } from '../viz/heatmap';
import { MultiChart } from '../viz/multiChart';
import { BoundaryView } from '../viz/boundary';
import { DOMAIN, generate, type Dataset, type DatasetName } from '../data/datasets';
import { OPTIMIZERS, SURFACES, Walker } from './surfaces';
import { REG_KINDS, RegModel, type RegSettings } from './regularization';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;

// =====================================================================
// 1. Ottimizzatori sulla superficie di perdita
// =====================================================================
const MAX_STEPS = 1000;
const opt = {
  surface: 'valle',
  lrSgd: SURFACES.valle.lr[0],
  lrMomentum: SURFACES.valle.lr[1],
  lrAdaptive: SURFACES.valle.lr[2],
  noise: 0,
  speed: 2,
  show: Object.fromEntries(OPTIMIZERS.map((o) => [o.name, true])) as Record<string, boolean>,
};
let start: [number, number] = SURFACES.valle.start;
let walkers: Walker[] = [];
let optStep = 0;
let optPlaying = false;
const noiseRng = createRng(3);

const optGui = new GUI({ container: $('#opt-controls'), title: 'Parametri', width: 260 });
optGui
  .add(opt, 'surface', Object.fromEntries(Object.entries(SURFACES).map(([k, s]) => [s.label, k])))
  .name('Superficie')
  .onChange((k: string) => {
    const s = SURFACES[k];
    [opt.lrSgd, opt.lrMomentum, opt.lrAdaptive] = s.lr;
    lrCtls.forEach((c) => c.updateDisplay());
    start = s.start;
    paintSurface();
    resetOpt();
  });
const lrCtls = [
  optGui.add(opt, 'lrSgd', 0.001, 1, 0.001).name('η per SGD').onChange(resetOpt),
  optGui.add(opt, 'lrMomentum', 0.001, 0.5, 0.001).name('η per Momentum').onChange(resetOpt),
  optGui.add(opt, 'lrAdaptive', 0.001, 0.5, 0.001).name('η per RMSProp e Adam').onChange(resetOpt),
];
optGui
  .add(opt, 'noise', { nessuno: 0, poco: 0.5, medio: 1.5, molto: 4 })
  .name('Rumore del mini-batch')
  .onChange(resetOpt);
optGui.add(opt, 'speed', { lento: 1, normale: 2, veloce: 8 }).name('Velocità');
const optTip = document.createElement('p');
optTip.className = 'hint';
optTip.textContent =
  "Il momentum somma i gradienti passati, quindi fa passi fino a 10 volte più lunghi: per questo ha un η suo, più piccolo. Con il rumore il gradiente di ogni passo è un po' sbagliato, come quando si stima su un piccolo batch invece che su tutti i dati. Prova anche ad alzare η di SGD sulla valle stretta finché diverge.";
$('#opt-controls').appendChild(optTip);

const optChart = new MultiChart(
  $('#opt-chart'),
  OPTIMIZERS.map((o) => ({ label: o.label, color: o.color })),
  { width: 420, height: 220, log: true, xLabel: 'passo' },
);

// Tabella con le regole di aggiornamento e la perdita attuale
const table = $<HTMLTableElement>('#opt-table');
const lossCells: HTMLTableCellElement[] = [];
table.innerHTML = '<tr><th></th><th>Ottimizzatore</th><th>Regola</th><th>Perdita</th></tr>';
for (const o of OPTIMIZERS) {
  const tr = document.createElement('tr');
  const cb = document.createElement('input');
  cb.type = 'checkbox';
  cb.checked = true;
  cb.onchange = () => {
    opt.show[o.name] = cb.checked;
    optChart.setVisible(OPTIMIZERS.map((x) => opt.show[x.name]));
    drawSurface();
  };
  const c0 = document.createElement('td');
  c0.appendChild(cb);
  const c1 = document.createElement('td');
  c1.innerHTML = `<i class="dot" style="background:${o.color}"></i>${o.label}`;
  const c2 = document.createElement('td');
  c2.className = 'rule';
  c2.textContent = o.rule;
  const c3 = document.createElement('td');
  c3.className = 'num';
  lossCells.push(c3);
  tr.append(c0, c1, c2, c3);
  table.appendChild(tr);
}

// Mappa della superficie
const surfCanvas = $<HTMLCanvasElement>('#surface');
const SURF_W = 440;
let surfH = 300;
let surfCtx = setupCanvas(surfCanvas, SURF_W, surfH);
const bg = document.createElement('canvas');

const surface = () => SURFACES[opt.surface];
const toPx = (x: number, y: number): [number, number] => {
  const [x0, x1, y0, y1] = surface().view;
  return [((x - x0) / (x1 - x0)) * SURF_W, (1 - (y - y0) / (y1 - y0)) * surfH];
};

function paintSurface(): void {
  const s = surface();
  const [x0, x1, y0, y1] = s.view;
  surfH = Math.round((SURF_W * (y1 - y0)) / (x1 - x0));
  surfCtx = setupCanvas(surfCanvas, SURF_W, surfH);
  $('#surface-title').textContent = s.label;
  $('#surface-text').textContent = s.text;
  const GW = SURF_W / 2;
  const GH = Math.round(surfH / 2);
  const vals = new Float64Array(GW * GH);
  let lo = Infinity;
  for (let r = 0; r < GH; r++) {
    for (let c = 0; c < GW; c++) {
      const v = s.f(x0 + ((c + 0.5) / GW) * (x1 - x0), y1 - ((r + 0.5) / GH) * (y1 - y0));
      vals[r * GW + c] = v;
      lo = Math.min(lo, v);
    }
  }
  let hi = -Infinity;
  for (let k = 0; k < vals.length; k++) {
    vals[k] = Math.log(vals[k] - lo + 0.05);
    hi = Math.max(hi, vals[k]);
  }
  const base = Math.log(0.05);
  const LEVELS = 14;
  const band = (k: number) => Math.floor(((vals[k] - base) / (hi - base)) * LEVELS);
  bg.width = GW;
  bg.height = GH;
  const bctx = bg.getContext('2d')!;
  const img = bctx.createImageData(GW, GH);
  const LOW = [31, 59, 90];
  const HIGH = [246, 244, 238];
  for (let r = 0; r < GH; r++) {
    for (let c = 0; c < GW; c++) {
      const k = r * GW + c;
      const t = (vals[k] - base) / (hi - base);
      const edge = (c + 1 < GW && band(k + 1) !== band(k)) || (r + 1 < GH && band(k + GW) !== band(k));
      for (let i = 0; i < 3; i++) {
        let v = LOW[i] + (HIGH[i] - LOW[i]) * Math.sqrt(t);
        if (edge) v *= 0.82;
        img.data[k * 4 + i] = v;
      }
      img.data[k * 4 + 3] = 255;
    }
  }
  bctx.putImageData(img, 0, 0);
}

function drawSurface(): void {
  const ctx = surfCtx;
  const dpr = surfCanvas.width / SURF_W;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(bg, 0, 0, SURF_W, surfH);
  const [sx, sy] = toPx(start[0], start[1]);
  ctx.fillStyle = '#fff';
  ctx.strokeStyle = '#111';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.rect(sx - 5, sy - 5, 10, 10);
  ctx.fill();
  ctx.stroke();
  walkers.forEach((w, i) => {
    const o = OPTIMIZERS[i];
    if (!opt.show[o.name]) return;
    ctx.strokeStyle = o.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let k = 0; k < w.path.length; k += 2) {
      const [x, y] = toPx(w.path[k], w.path[k + 1]);
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    const [x, y] = toPx(w.x, w.y);
    ctx.fillStyle = o.color;
    ctx.strokeStyle = '#fff';
    ctx.beginPath();
    ctx.arc(x, y, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  });
}

function resetOpt(): void {
  walkers = OPTIMIZERS.map((o) => new Walker(o.name, start));
  optStep = 0;
  optChart.reset();
  updateOptStats();
  drawSurface();
}

function updateOptStats(): void {
  const s = surface();
  $('#opt-step').textContent = String(optStep);
  walkers.forEach((w, i) => {
    const v = s.f(w.x, w.y);
    lossCells[i].textContent = Math.abs(w.x) >= 1e3 || Math.abs(w.y) >= 1e3 ? 'diverge!' : v.toFixed(4);
  });
}

function stepOpt(): void {
  const s = surface();
  walkers.forEach((w, i) => {
    const o = OPTIMIZERS[i];
    const g = s.grad(w.x, w.y);
    if (opt.noise > 0) {
      g[0] += opt.noise * gaussian(noiseRng);
      g[1] += opt.noise * gaussian(noiseRng);
    }
    w.step(g, o.name === 'sgd' ? opt.lrSgd : o.name === 'momentum' ? opt.lrMomentum : opt.lrAdaptive);
  });
  optStep++;
  // Perdita misurata rispetto al minimo della superficie, per l'asse logaritmico.
  const fmin = surfaceMin();
  optChart.push(
    optStep,
    walkers.map((w) => s.f(w.x, w.y) - fmin + 1e-6),
  );
}

let cachedMin: { key: string; v: number } | null = null;
function surfaceMin(): number {
  if (cachedMin?.key === opt.surface) return cachedMin.v;
  const s = surface();
  const [x0, x1, y0, y1] = s.view;
  let v = Infinity;
  for (let i = 0; i <= 400; i++) for (let j = 0; j <= 400; j++) v = Math.min(v, s.f(x0 + (i / 400) * (x1 - x0), y0 + (j / 400) * (y1 - y0)));
  cachedMin = { key: opt.surface, v: v - 1e-4 };
  return cachedMin.v;
}

surfCanvas.addEventListener('pointerdown', (e) => {
  const r = surfCanvas.getBoundingClientRect();
  const [x0, x1, y0, y1] = surface().view;
  start = [x0 + ((e.clientX - r.left) / r.width) * (x1 - x0), y1 - ((e.clientY - r.top) / r.height) * (y1 - y0)];
  resetOpt();
});
const optPlayBtn = $<HTMLButtonElement>('#opt-play');
optPlayBtn.onclick = () => {
  if (optStep >= MAX_STEPS) resetOpt();
  optPlaying = !optPlaying;
  optPlayBtn.textContent = optPlaying ? '⏸ Pausa' : '▶ Avvia';
};
$<HTMLButtonElement>('#opt-reset').onclick = resetOpt;

// =====================================================================
// 2. Regolarizzazione
// =====================================================================
const reg = {
  dataset: 'circle' as DatasetName,
  noise: 0.35,
  trainPoints: 30,
  hidden: 64,
  learningRate: 0.01,
  batchSize: 16,
  weightDecay: 0.5,
  dropout: 0.3,
  seed: 1,
};
let train: Dataset;
let test: Dataset;
let models: RegModel[] = [];
let regStep = 0;
let regPlaying = false;
const GRID = 40;
const gridX = new Float32Array(GRID * GRID * 2);
for (let r = 0; r < GRID; r++) {
  for (let c = 0; c < GRID; c++) {
    gridX[2 * (r * GRID + c)] = -DOMAIN + (2 * DOMAIN * (c + 0.5)) / GRID;
    gridX[2 * (r * GRID + c) + 1] = DOMAIN - (2 * DOMAIN * (r + 0.5)) / GRID;
  }
}

const regGui = new GUI({ container: $('#reg-controls'), title: 'Parametri', width: 260 });
const dataF = regGui.addFolder('Dati');
dataF.add(reg, 'dataset', { 'Due lune': 'moons', Cerchio: 'circle', XOR: 'xor', Spirale: 'spiral' }).name('Forma').onChange(newData);
dataF.add(reg, 'noise', { basso: 0.2, medio: 0.35, alto: 0.5 }).name('Rumore').onChange(newData);
dataF.add(reg, 'trainPoints', [15, 30, 60, 120, 240]).name('Punti di train').onChange(newData);
const netF = regGui.addFolder('Rete e allenamento');
netF.add(reg, 'hidden', [16, 32, 64, 128]).name('Neuroni per strato').onChange(resetReg);
netF.add(reg, 'learningRate', [0.003, 0.01, 0.03]).name('Learning rate (Adam)').onChange(resetReg);
netF.add(reg, 'batchSize', [8, 16, 32]).name('Batch').onChange(resetReg);
const regF = regGui.addFolder('Intensità');
regF.add(reg, 'weightDecay', { 0.1: 0.1, 0.5: 0.5, 2: 2 }).name('Weight decay λ').onChange(resetReg);
regF.add(reg, 'dropout', { '10%': 0.1, '30%': 0.3, '50%': 0.5 }).name('Dropout').onChange(resetReg);

const regChart = new MultiChart(
  $('#reg-chart'),
  REG_KINDS.flatMap((k) => [
    { label: k.label, color: k.color },
    { label: '', color: k.color, dash: true },
  ]),
  { width: 420, height: 240, log: true, xLabel: 'passo' },
);

const cards = REG_KINDS.map((k) => {
  const card = document.createElement('figure');
  card.className = 'reg-card';
  const h = document.createElement('figcaption');
  h.innerHTML = `<i class="dot" style="background:${k.color}"></i><b>${k.label}</b>`;
  const canvas = document.createElement('canvas');
  const view = new BoundaryView(canvas, 190);
  view.showTest = true;
  const p = document.createElement('p');
  p.className = 'hint';
  p.textContent = k.text;
  const m = document.createElement('p');
  m.className = 'reg-metrics';
  card.append(h, canvas, m, p);
  $('#reg-cards').appendChild(card);
  return { view, metrics: m };
});

function newData(): void {
  const rng = createRng(reg.seed);
  train = generate(reg.dataset, reg.trainPoints, reg.noise, rng);
  test = generate(reg.dataset, 200, reg.noise, rng);
  cards.forEach((c) => c.view.setData(train, test));
  resetReg();
}

function resetReg(): void {
  const s: RegSettings = { hidden: reg.hidden, learningRate: reg.learningRate, batchSize: reg.batchSize, weightDecay: reg.weightDecay, dropout: reg.dropout };
  models = REG_KINDS.map((k) => new RegModel(k.kind, s, reg.seed));
  regStep = 0;
  regChart.reset();
  renderReg(true);
}

function renderReg(withChart: boolean): void {
  const vals: number[] = [];
  models.forEach((m, i) => {
    const e = m.evaluate(train, test);
    cards[i].view.draw(m.predict(gridX, GRID * GRID), GRID, (v) => 2 * v - 1);
    cards[i].metrics.innerHTML = `accuratezza train <b>${(e.trainAcc * 100).toFixed(0)}%</b> · test <b>${(e.testAcc * 100).toFixed(0)}%</b><br>perdita train ${e.trainLoss.toFixed(3)} · test ${e.testLoss.toFixed(3)}`;
    vals.push(e.testLoss, e.trainLoss);
  });
  if (withChart) {
    regChart.push(regStep, vals);
    regChart.draw();
  }
  $('#reg-step').textContent = regStep.toLocaleString('it');
}

const regPlayBtn = $<HTMLButtonElement>('#reg-play');
regPlayBtn.onclick = () => {
  regPlaying = !regPlaying;
  regPlayBtn.textContent = regPlaying ? '⏸ Pausa' : '▶ Avvia';
};
$<HTMLButtonElement>('#reg-reset').onclick = resetReg;
$<HTMLButtonElement>('#reg-data').onclick = () => {
  reg.seed++;
  newData();
};

// =====================================================================
let frame = 0;
function loop(): void {
  requestAnimationFrame(loop);
  frame++;
  if (optPlaying) {
    for (let k = 0; k < opt.speed && optStep < MAX_STEPS; k++) stepOpt();
    updateOptStats();
    drawSurface();
    optChart.draw();
    if (optStep >= MAX_STEPS) {
      optPlaying = false;
      optPlayBtn.textContent = '▶ Avvia';
    }
  }
  if (regPlaying) {
    const t0 = performance.now();
    while (performance.now() - t0 < 12) {
      for (const m of models) m.step(train);
      regStep++;
    }
    if (frame % 6 === 0) renderReg(true);
  }
}

paintSurface();
resetOpt();
newData();
requestAnimationFrame(loop);
