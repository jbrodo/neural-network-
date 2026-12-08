import '../style.css';
import GUI from 'lil-gui';
import { createRng, gaussian } from '../util/random';
import { setupCanvas } from '../viz/heatmap';
import { MultiChart } from '../viz/multiChart';
import { generate } from '../data/datasets';
import { ACTS, DeepNet, INITS, type ActName, type InitName } from './deepnet';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;

const state = { init: 'small' as InitName, act: 'tanh' as ActName, depth: 10, width: 64, learningRate: 0.1, seed: 1 };
const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
gui.add(state, 'init', Object.fromEntries(Object.entries(INITS).map(([k, v]) => [v.label, k]))).name('Pesi iniziali').onChange(analyze);
gui.add(state, 'act', Object.fromEntries(Object.entries(ACTS).map(([k, v]) => [v.label, k]))).name('Attivazione').onChange(analyze);
gui.add(state, 'depth', 2, 20, 1).name('Strati nascosti').onChange(analyze);
gui.add(state, 'width', [16, 32, 64, 128]).name('Neuroni per strato').onChange(analyze);
gui.add(state, 'learningRate', [0.01, 0.03, 0.1, 0.3, 1]).name('Learning rate (allenamento)');
gui.add({ f: () => { state.seed++; analyze(); } }, 'f').name('Nuovi pesi casuali');
const initText = document.createElement('p');
initText.className = 'hint';
$('#controls').appendChild(initText);

const N = 500;
const BINS = 40;

function analyze(): void {
  initText.textContent = INITS[state.init].text;
  const rng = createRng(state.seed);
  const sizes = [state.width, ...Array(state.depth).fill(state.width), 1];
  const net = new DeepNet(sizes, state.act, state.init, rng);
  const X = Float32Array.from({ length: N * state.width }, () => gaussian(rng));
  const out = net.forward(X, N);
  // Perdita di prova: errore quadratico verso bersagli casuali.
  const d = out.map((o) => o - gaussian(rng));
  const norms = net.backward(d);
  drawHists(net);
  drawAct();
  drawGrads(norms);
}

// ---- Istogrammi ----
function drawHists(net: DeepNet): void {
  const el = $('#hists');
  el.replaceChildren();
  const [lo, hi] = state.act === 'sigmoid' ? [0, 1] : state.act === 'tanh' ? [-1, 1] : [0, 0];
  for (let l = 1; l < net.a.length; l++) {
    const a = net.a[l];
    let mean = 0;
    for (const v of a) mean += v;
    mean /= a.length;
    let sd = 0;
    for (const v of a) sd += (v - mean) ** 2;
    sd = Math.sqrt(sd / a.length);
    // Per la ReLU l'asse va da 0 al valore più grande trovato.
    let top = hi;
    if (state.act === 'relu') for (const v of a) top = Math.max(top, v);
    if (top <= lo) top = lo + 1e-9;
    const counts = new Array<number>(BINS).fill(0);
    for (const v of a) counts[Math.min(BINS - 1, Math.max(0, Math.floor(((v - lo) / (top - lo)) * BINS)))]++;
    let special = '';
    if (state.act === 'relu') {
      let zeros = 0;
      for (const v of a) if (v === 0) zeros++;
      special = `${((zeros / a.length) * 100).toFixed(0)}% zeri`;
    } else {
      let sat = 0;
      for (const v of a) if ((state.act === 'tanh' && Math.abs(v) > 0.97) || (state.act === 'sigmoid' && (v < 0.03 || v > 0.97))) sat++;
      special = `${((sat / a.length) * 100).toFixed(0)}% saturi`;
    }
    const row = document.createElement('div');
    row.className = 'hist-row';
    const label = document.createElement('span');
    label.className = 'hist-label';
    label.textContent = `${l}`;
    const canvas = document.createElement('canvas');
    const info = document.createElement('span');
    info.className = 'hist-info';
    info.textContent = `dev. std ${sd < 1e-3 ? sd.toExponential(0) : sd.toFixed(3)} · ${special}`;
    row.append(label, canvas, info);
    el.appendChild(row);
    const W = 200;
    const H = 26;
    const ctx = setupCanvas(canvas, W, H);
    ctx.setTransform(canvas.width / W, 0, 0, canvas.height / H, 0, 0);
    ctx.fillStyle = '#f1f1ed';
    ctx.fillRect(0, 0, W, H);
    const max = Math.max(...counts);
    ctx.fillStyle = 'rgb(43,123,185)';
    counts.forEach((c, i) => {
      const h = (c / max) * (H - 2);
      ctx.fillRect((i * W) / BINS, H - h, W / BINS - 0.5, h);
    });
  }
  const axis = document.createElement('div');
  axis.className = 'hist-axis';
  axis.textContent = state.act === 'relu' ? 'asse: da 0 al valore massimo di ogni strato' : `asse: da ${lo} a ${hi}`;
  el.appendChild(axis);
}

// ---- Funzione di attivazione e sua derivata ----
function drawAct(): void {
  const canvas = $<HTMLCanvasElement>('#act-plot');
  const W = 380;
  const H = 170;
  const ctx = setupCanvas(canvas, W, H);
  ctx.setTransform(canvas.width / W, 0, 0, canvas.height / H, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const { f, df, label } = ACTS[state.act];
  const [ylo, yhi] = state.act === 'relu' ? [-1, 4] : [-1.2, 1.2];
  const px = (x: number) => ((x + 5) / 10) * W;
  const py = (y: number) => H - ((y - ylo) / (yhi - ylo)) * H;
  ctx.strokeStyle = 'rgba(0,0,0,0.15)';
  ctx.beginPath();
  ctx.moveTo(0, py(0));
  ctx.lineTo(W, py(0));
  ctx.moveTo(px(0), 0);
  ctx.lineTo(px(0), H);
  ctx.stroke();
  const curve = (g: (x: number) => number, color: string, dash: number[]) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const x = -5 + i / 20;
      if (i === 0) ctx.moveTo(px(x), py(g(x)));
      else ctx.lineTo(px(x), py(g(x)));
    }
    ctx.stroke();
    ctx.setLineDash([]);
  };
  curve(f, '#2b7bb9', []);
  curve(df, '#e07a3f', [5, 4]);
  ctx.font = '12px system-ui';
  ctx.fillStyle = '#2b7bb9';
  ctx.fillText(`${label}(z)`, 8, 16);
  ctx.fillStyle = '#e07a3f';
  ctx.fillText('derivata', 8, 32);
  const texts: Record<ActName, string> = {
    sigmoid: 'La derivata della sigmoide vale al massimo 0,25: anche nel caso migliore, ogni strato divide il gradiente per 4. Per valori lontani da zero è quasi nulla (saturazione).',
    tanh: 'La tanh è centrata sullo zero e ha derivata 1 al centro, ma si satura come la sigmoide quando |z| supera 2-3.',
    relu: 'La ReLU ha derivata 1 per z > 0: il gradiente passa intatto. Ma per z < 0 è zero: un neurone che riceve sempre valori negativi è «morto» e non impara più.',
  };
  $('#act-text').textContent = texts[state.act];
}

// ---- Gradienti per strato ----
function drawGrads(norms: number[]): void {
  const canvas = $<HTMLCanvasElement>('#grad-plot');
  const W = 380;
  const H = 170;
  const ctx = setupCanvas(canvas, W, H);
  ctx.setTransform(canvas.width / W, 0, 0, canvas.height / H, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const logs = norms.map((v) => Math.log10(Math.max(v, 1e-30)));
  const top = Math.ceil(Math.max(...logs));
  const bottom = Math.min(top - 2, Math.floor(Math.min(...logs)));
  const L = 40;
  const B = 18;
  const py = (v: number) => 6 + (1 - (v - bottom) / (top - bottom)) * (H - B - 6);
  ctx.font = '11px system-ui';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  const step = Math.max(1, Math.ceil((top - bottom) / 5));
  for (let t = bottom; t <= top; t += step) {
    ctx.fillStyle = '#888';
    ctx.fillText(`1e${t}`, L - 4, py(t));
    ctx.strokeStyle = 'rgba(0,0,0,0.08)';
    ctx.beginPath();
    ctx.moveTo(L, py(t));
    ctx.lineTo(W, py(t));
    ctx.stroke();
  }
  const bw = (W - L) / norms.length;
  ctx.textAlign = 'center';
  norms.forEach((_, l) => {
    const y = py(Math.max(logs[l], bottom));
    ctx.fillStyle = l === norms.length - 1 ? '#999' : '#2b7bb9';
    ctx.fillRect(L + l * bw + 2, y, bw - 4, H - B - y);
    ctx.fillStyle = '#666';
    ctx.fillText(l === norms.length - 1 ? 'usc.' : String(l + 1), L + l * bw + bw / 2, H - 8);
  });
}

// ---- Allenamento ----
const COLORS = ['#4e79a7', '#f28e2c', '#e15759', '#59a14f', '#af7aa1', '#9c755f'];
let runs: { label: string; color: string; losses: number[] }[] = [];
const chartEl = $('#runs-chart');
let chart: MultiChart | null = null;
function rebuildChart(): void {
  chartEl.replaceChildren();
  chart = new MultiChart(chartEl, runs.map((r) => ({ label: r.label, color: r.color })), { width: 640, height: 240, log: true, xLabel: 'passo' });
  const len = Math.max(0, ...runs.map((r) => r.losses.length));
  for (let k = 0; k < len; k++) chart.push(k * 5, runs.map((r) => r.losses[k] ?? NaN));
  chart.draw();
}
rebuildChart();

let training = false;
$<HTMLButtonElement>('#train').onclick = () => {
  if (training) return;
  training = true;
  const rng = createRng(state.seed + 100);
  const data = generate('circle', 300, 0.1, rng);
  const net = new DeepNet([2, ...Array(state.depth).fill(state.width), 1], state.act, state.init, createRng(state.seed));
  const run = { label: `${ACTS[state.act].label}, ${INITS[state.init].label.split(' ')[0]}, ${state.depth} strati`, color: COLORS[runs.length % COLORS.length], losses: [] as number[] };
  if (runs.length >= COLORS.length) runs.shift();
  runs.push(run);
  rebuildChart();
  const STEPS = 600;
  const B = 32;
  let step = 0;
  const X = new Float32Array(B * 2);
  const y = new Float32Array(B);
  const tick = () => {
    const t0 = performance.now();
    while (step < STEPS && performance.now() - t0 < 25) {
      for (let b = 0; b < B; b++) {
        const i = Math.floor(rng() * data.n);
        X[2 * b] = data.x[2 * i];
        X[2 * b + 1] = data.x[2 * i + 1];
        y[b] = data.y[i];
      }
      const out = net.forward(X, B);
      net.backward(out.map((z, b) => 1 / (1 + Math.exp(-z)) - y[b]));
      net.sgd(state.learningRate);
      if (step % 5 === 0) {
        const o = net.forward(data.x, data.n);
        let loss = 0;
        for (let i = 0; i < data.n; i++) loss += Math.max(o[i], 0) - o[i] * data.y[i] + Math.log1p(Math.exp(-Math.abs(o[i])));
        run.losses.push(loss / data.n);
      }
      step++;
    }
    rebuildChart();
    $('#train-status').textContent = `passo ${step} di ${STEPS} · perdita ${run.losses[run.losses.length - 1]?.toFixed(3) ?? '–'} (a caso: 0,693)`;
    if (step < STEPS) requestAnimationFrame(tick);
    else training = false;
  };
  requestAnimationFrame(tick);
};
$<HTMLButtonElement>('#clear-runs').onclick = () => {
  runs = [];
  rebuildChart();
};

analyze();
