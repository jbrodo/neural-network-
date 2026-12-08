import '../style.css';
import GUI from 'lil-gui';
import { MLP } from '../nn/mlp';
import { Trainer, evaluate } from '../nn/trainer';
import type { ActivationName } from '../nn/activations';
import type { OptimizerName } from '../nn/optimizer';
import type { Dataset } from '../data/datasets';
import { createRng, gaussian, shuffle } from '../util/random';
import { NetworkView } from '../viz/network';
import { LossChart } from '../viz/lossChart';
import { NEG_CSS, POS_CSS } from '../viz/colors';
import { setupCanvas } from '../viz/heatmap';
import type { SnapshotMessage } from '../train/protocol';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
const G = 40;
const Y_MAX = 1.6;

/** Le curve da imparare, tutte su x ∈ [−1, 1] con valori circa in [−1, 1]. */
const FUNCTIONS: Record<string, { label: string; f: (x: number) => number }> = {
  sin: { label: 'Seno', f: (x) => Math.sin(Math.PI * x) },
  abs: { label: 'Valore assoluto', f: (x) => 2 * Math.abs(x) - 1 },
  step: { label: 'Gradino', f: (x) => (x < 0 ? -0.6 : 0.6) },
  cubic: { label: 'Polinomio x³ − x', f: (x) => 2.5 * (x * x * x - x) },
  wave: { label: 'Onda smorzata', f: (x) => Math.sin(3 * Math.PI * x) * Math.exp(-2 * x * x) },
};

const state = {
  fn: 'sin',
  noise: 0.1,
  nPoints: 60,
  trainRatio: 0.7,
  hidden: '8, 8',
  activation: 'tanh' as ActivationName,
  learningRate: 0.01,
  batchSize: 16,
  optimizer: 'adam' as OptimizerName,
  l2: 0,
  speed: 3,
  showParts: true,
  seed: 1,
};

let train: Dataset;
let test: Dataset;
let model: MLP;
let trainer: Trainer;
let playing = false;
let dirty = true;
let lastEpochPushed = -1;

function makeData(): void {
  const rng = createRng(state.seed);
  const f = FUNCTIONS[state.fn].f;
  const pts = Array.from({ length: state.nPoints }, () => {
    const x = rng() * 2 - 1;
    return [x, f(x) + gaussian(rng) * state.noise] as const;
  });
  shuffle(pts, rng);
  const nTrain = Math.max(2, Math.round(pts.length * state.trainRatio));
  const build = (p: (readonly [number, number])[]): Dataset => ({
    n: p.length,
    dim: 1,
    x: Float32Array.from(p, (q) => q[0]),
    y: Float32Array.from(p, (q) => q[1]),
  });
  train = build(pts.slice(0, nTrain));
  test = build(pts.slice(nTrain));
}

function parseHidden(text: string): number[] | null {
  const t = text.trim();
  if (!t) return [];
  const parts = t.split(/[,\s]+/).map(Number);
  if (parts.length > 3 || parts.some((n) => !Number.isInteger(n) || n < 1 || n > 16)) return null;
  return parts;
}

const network = new NetworkView($('#network'), 330);
const chart = new LossChart($('#loss'), 360, { height: 150, labels: ['errore train', 'errore test'], digits: 4 });
const params = () => ({ learningRate: state.learningRate, batchSize: state.batchSize, optimizer: state.optimizer, l2: state.l2 });

function reset(): void {
  makeData();
  const rng = createRng(state.seed + 3);
  model = new MLP([1, ...(parseHidden(state.hidden) ?? [8, 8]), 1], state.activation, rng, { regression: true });
  trainer = new Trainer(model, train, params(), rng);
  network.setStructure(model.sizes, state.activation, {
    inputLabels: ['x'],
    inputTitles: ['x: il valore d\'ingresso, da −1 a 1'],
    outputLabel: 'lineare',
    inputUnit: 'valore',
    outputActivation: 'linear',
  });
  chart.reset();
  lastEpochPushed = -1;
  dirty = true;
}

// ---- Controlli ----
const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
const data = gui.addFolder('Dati');
data
  .add(state, 'fn', Object.fromEntries(Object.entries(FUNCTIONS).map(([k, v]) => [v.label, k])))
  .name('Curva')
  .onChange(reset);
data.add(state, 'noise', 0, 0.5, 0.05).name('Rumore').onFinishChange(reset);
data.add(state, 'nPoints', 10, 200, 5).name('Punti').onFinishChange(reset);
data.add(state, 'trainRatio', 0.3, 0.9, 0.1).name('Quota train').onFinishChange(reset);
data.add({ f: () => { state.seed = Math.floor(Math.random() * 1e9); reset(); } }, 'f').name('Genera nuovi punti');
const net = gui.addFolder('Rete');
const hidCtl = net.add(state, 'hidden').name('Strati nascosti');
hidCtl.onFinishChange((v: string) => {
  hidCtl.domElement.classList.toggle('invalid', parseHidden(v) === null);
  if (parseHidden(v) !== null) reset();
});
net.add(state, 'activation', { tanh: 'tanh', ReLU: 'relu', sigmoide: 'sigmoid', lineare: 'linear' }).name('Attivazione').onChange(reset);
net.add(state, 'showParts').name('Mostra i contributi').onChange(() => (dirty = true));
const tr = gui.addFolder('Allenamento');
const live = () => trainer.setParams(params());
tr.add(state, 'learningRate', [0.001, 0.003, 0.01, 0.03, 0.1]).name('Learning rate').onChange(live);
tr.add(state, 'batchSize', 1, 64, 1).name('Batch').onChange(live);
tr.add(state, 'optimizer', { Adam: 'adam', SGD: 'sgd' }).name('Ottimizzatore').onChange(live);
tr.add(state, 'l2', [0, 0.0001, 0.001, 0.01]).name('Regolarizz. L2').onChange(live);
tr.add(state, 'speed', { lenta: 1, normale: 3, veloce: 15 }).name('Velocità');

const playBtn = $<HTMLButtonElement>('#play');
const setPlaying = (p: boolean) => {
  playing = p;
  playBtn.textContent = p ? '⏸ Pausa' : '▶ Avvia';
};
playBtn.onclick = () => setPlaying(!playing);
$<HTMLButtonElement>('#step').onclick = () => {
  setPlaying(false);
  trainer.runEpoch();
  dirty = true;
};
$<HTMLButtonElement>('#reset').onclick = reset;

// ---- Grafico della curva ----
const PW = 600;
const PH = 320;
const canvas = $<HTMLCanvasElement>('#curve');
const ctx = setupCanvas(canvas, PW, PH);
const caption = $('#curve-caption');
const SAMPLES = 200;

function draw(): void {
  const W = canvas.width;
  const H = canvas.height;
  const dpr = W / PW;
  const px = (x: number) => ((x + 1) / 2) * W;
  const py = (y: number) => ((Y_MAX - y) / (2 * Y_MAX)) * H;
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, W, H);

  // Assi
  ctx.strokeStyle = 'rgba(0,0,0,0.12)';
  ctx.lineWidth = dpr;
  ctx.beginPath();
  ctx.moveTo(0, py(0));
  ctx.lineTo(W, py(0));
  ctx.moveTo(px(0), 0);
  ctx.lineTo(px(0), H);
  ctx.stroke();
  ctx.fillStyle = 'rgba(0,0,0,0.45)';
  ctx.font = `${10 * dpr}px system-ui`;
  ctx.fillText('−1', 3 * dpr, py(0) - 3 * dpr);
  ctx.fillText('1', W - 9 * dpr, py(0) - 3 * dpr);
  ctx.fillText('1', px(0) + 3 * dpr, py(1) + 4 * dpr);
  ctx.fillText('−1', px(0) + 3 * dpr, py(-1) + 4 * dpr);

  const curve = (f: (x: number) => number, color: string, width: number, dash: number[] = []) => {
    ctx.beginPath();
    for (let i = 0; i <= SAMPLES; i++) {
      const x = -1 + (2 * i) / SAMPLES;
      const y = Math.max(-Y_MAX * 1.2, Math.min(Y_MAX * 1.2, f(x)));
      if (i === 0) ctx.moveTo(px(x), py(y));
      else ctx.lineTo(px(x), py(y));
    }
    ctx.setLineDash(dash.map((d) => d * dpr));
    ctx.strokeStyle = color;
    ctx.lineWidth = width * dpr;
    ctx.stroke();
    ctx.setLineDash([]);
  };

  // Curva vera
  curve(FUNCTIONS[state.fn].f, 'rgba(0,0,0,0.35)', 1.5, [5, 4]);

  // Contributi dell'ultimo strato nascosto: w_j · h_j(x). La loro somma più il bias è la previsione.
  const cache = model.createCache();
  const L = model.sizes.length - 1;
  const out = model.layers[L - 1];
  const xin = new Float32Array(1);
  const at = (x: number) => {
    xin[0] = x;
    return model.forward(xin, cache);
  };
  if (state.showParts && L > 1) {
    const n = model.sizes[L - 1];
    for (let j = 0; j < n; j++) {
      const hue = Math.round((j * 360) / n);
      curve((x) => out.W[j] * at(x).a[L - 1][j], `hsla(${hue}, 60%, 50%, 0.45)`, 1);
    }
    curve(() => out.b[0], 'rgba(0,0,0,0.3)', 1, [2, 3]);
  }

  // Neurone nascosto sotto il mouse: la sua uscita h(x)
  const hov = network.hovered;
  if (hov && hov.layer > 0 && hov.layer < L) {
    curve((x) => at(x).a[hov.layer][hov.j], '#7b3fb5', 2.5);
    caption.textContent = `In viola: l'uscita del neurone ${hov.j + 1} dello strato nascosto ${hov.layer} al variare di x.`;
  } else {
    caption.textContent = state.showParts
      ? "Tratteggio grigio: la curva vera. Arancio: la previsione della rete. Le curve sottili colorate sono i neuroni dell'ultimo strato nascosto, ciascuno moltiplicato per il suo peso verso l'uscita: sommate tra loro e al bias (puntini grigi) danno la curva arancio."
      : 'Tratteggio grigio: la curva vera. Arancio: la previsione della rete. Punti blu: train; cerchi vuoti: test.';
  }

  // Previsione della rete
  curve((x) => at(x).a[L][0], NEG_CSS, 3);

  // Punti
  const dot = (d: Dataset, filled: boolean) => {
    for (let i = 0; i < d.n; i++) {
      ctx.beginPath();
      ctx.arc(px(d.x[i]), py(d.y[i]), 3.4 * dpr, 0, 2 * Math.PI);
      if (filled) {
        ctx.fillStyle = POS_CSS;
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = dpr;
      } else {
        ctx.strokeStyle = POS_CSS;
        ctx.lineWidth = 1.6 * dpr;
      }
      ctx.stroke();
    }
  };
  dot(train, true);
  dot(test, false);
}

function gridFor(): { grid: Float32Array; inputs: Float32Array[] } {
  const cells = G * G;
  const grid = new Float32Array(model.neuronCount * cells);
  const input = new Float32Array(cells);
  const cache = model.createCache();
  const xin = new Float32Array(1);
  for (let c = 0; c < G; c++) {
    xin[0] = -1 + (2 * (c + 0.5)) / G;
    model.forward(xin, cache);
    for (let r = 0; r < G; r++) input[r * G + c] = xin[0];
    let k = 0;
    for (let l = 1; l < cache.a.length; l++)
      for (let j = 0; j < cache.a[l].length; j++, k++)
        for (let r = 0; r < G; r++) grid[k * cells + r * G + c] = cache.a[l][j];
  }
  return { grid, inputs: [input] };
}

function frame(): void {
  requestAnimationFrame(frame);
  if (playing) {
    for (let s = 0; s < state.speed; s++) trainer.step();
    dirty = true;
  }
  if (!dirty) return;
  dirty = false;
  const { grid, inputs } = gridFor();
  const snap = { weights: model.layers.map((l) => ({ W: l.W, b: l.b })), gridSize: G, grid } as unknown as SnapshotMessage;
  network.update(snap, inputs);
  draw();
  // lossOf usa ½(a − y)²: l'errore quadratico medio è il doppio.
  const mseTrain = 2 * evaluate(model, train).loss;
  const mseTest = test.n ? 2 * evaluate(model, test).loss : 0;
  const epoch = trainer.epoch;
  $('#epoch').textContent = epoch.toFixed(1);
  $('#train-loss').textContent = mseTrain.toFixed(4);
  $('#test-loss').textContent = mseTest.toFixed(4);
  if (epoch > lastEpochPushed) {
    chart.push(epoch, mseTrain, mseTest);
    lastEpochPushed = epoch;
  }
}

network.onHover = () => (dirty = true);
reset();
requestAnimationFrame(frame);
