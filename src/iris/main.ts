import '../style.css';
import GUI from 'lil-gui';
import { MLP } from '../nn/mlp';
import { Trainer, evaluate } from '../nn/trainer';
import type { ActivationName } from '../nn/activations';
import type { OptimizerName } from '../nn/optimizer';
import type { Dataset } from '../data/datasets';
import { createRng, shuffle } from '../util/random';
import { NetworkView } from '../viz/network';
import { LossChart } from '../viz/lossChart';
import { normalizer } from '../viz/colors';
import { paintGrid, setupCanvas } from '../viz/heatmap';
import type { SnapshotMessage } from '../train/protocol';
import { FEATURES, IRIS, SPECIES } from './data';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
const G = 40;
const SHORT = ['LS', 'WS', 'LP', 'WP'];
/** Un colore per specie: arancio, blu, verde. */
const SPECIES_RGB = [
  [224, 122, 63],
  [43, 123, 185],
  [52, 150, 90],
] as const;
const css = (c: readonly number[], a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

const state = {
  hidden: '5',
  activation: 'tanh' as ActivationName,
  learningRate: 0.01,
  batchSize: 16,
  optimizer: 'adam' as OptimizerName,
  l2: 0,
  trainRatio: 0.7,
  speed: 3,
  xFeature: 2,
  yFeature: 3,
  seed: 1,
};

// ---- Dati: divisione train/test e standardizzazione ----
const range = FEATURES.map((_, f) => {
  const v = IRIS.map((r) => r[f]);
  return [Math.min(...v) - 0.4, Math.max(...v) + 0.4] as const;
});
let train: Dataset;
let test: Dataset;
let trainIdx: number[] = [];
let mean = [0, 0, 0, 0];
let std = [1, 1, 1, 1];

const normalize = (raw: ArrayLike<number>, out: Float32Array) => {
  for (let f = 0; f < 4; f++) out[f] = (raw[f] - mean[f]) / std[f];
  return out;
};

function prepareData(): void {
  const idx = IRIS.map((_, i) => i);
  shuffle(idx, createRng(state.seed));
  const nTrain = Math.round(IRIS.length * state.trainRatio);
  trainIdx = idx.slice(0, nTrain);
  const testIdx = idx.slice(nTrain);
  // Media e deviazione standard calcolate solo sul train, come si fa sempre.
  mean = [0, 1, 2, 3].map((f) => trainIdx.reduce((s, i) => s + IRIS[i][f], 0) / nTrain);
  std = [0, 1, 2, 3].map((f) => Math.sqrt(trainIdx.reduce((s, i) => s + (IRIS[i][f] - mean[f]) ** 2, 0) / nTrain) || 1);
  const build = (ids: number[]): Dataset => {
    const x = new Float32Array(ids.length * 4);
    ids.forEach((i, k) => normalize(IRIS[i], x.subarray(k * 4, k * 4 + 4)));
    return { n: ids.length, dim: 4, x, y: Float32Array.from(ids, (i) => IRIS[i][4]) };
  };
  train = build(trainIdx);
  test = build(testIdx);
  const stats = FEATURES.map(
    (name, f) => `<tr><td>${name}</td><td>${mean[f].toFixed(2)} cm</td><td>${std[f].toFixed(2)} cm</td></tr>`,
  ).join('');
  $('#norm-table').innerHTML = `<tr><th>Misura</th><th>Media</th><th>Deviazione</th></tr>${stats}`;
}

// ---- Rete ----
let model: MLP;
let trainer: Trainer;
let playing = false;
let lastEpochPushed = -1;

function parseHidden(text: string): number[] | null {
  const t = text.trim();
  if (!t) return [];
  const parts = t.split(/[,\s]+/).map(Number);
  if (parts.length > 3 || parts.some((n) => !Number.isInteger(n) || n < 1 || n > 8)) return null;
  return parts;
}

const network = new NetworkView($('#network'), 520);
const chart = new LossChart($('#loss'), 360, { height: 150 });

function reset(): void {
  prepareData();
  const rng = createRng(state.seed + 7);
  model = new MLP([4, ...(parseHidden(state.hidden) ?? [5]), 3], state.activation, rng);
  trainer = new Trainer(model, train, params(), rng);
  network.setStructure(model.sizes, state.activation, {
    inputLabels: SHORT,
    inputTitles: FEATURES.map((f) => `${f} (standardizzata)`),
    outputLabel: 'softmax',
    inputUnit: 'misure',
  });
  chart.reset();
  lastEpochPushed = -1;
  dirty = true;
}
const params = () => ({ learningRate: state.learningRate, batchSize: state.batchSize, optimizer: state.optimizer, l2: state.l2 });

// ---- Controlli ----
const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
const data = gui.addFolder('Dati');
data.add(state, 'trainRatio', 0.3, 0.9, 0.1).name('Quota train').onFinishChange(reset);
const featOpts = Object.fromEntries(FEATURES.map((f, i) => [f, i]));
data.add(state, 'xFeature', featOpts).name('Asse X').onChange(() => (dirty = true));
data.add(state, 'yFeature', featOpts).name('Asse Y').onChange(() => (dirty = true));
data.add({ f: () => { state.seed = Math.floor(Math.random() * 1e9); reset(); } }, 'f').name('Nuova divisione train/test');
const net = gui.addFolder('Rete');
const hidCtl = net.add(state, 'hidden').name('Strati nascosti');
hidCtl.onFinishChange((v: string) => {
  hidCtl.domElement.classList.toggle('invalid', parseHidden(v) === null);
  if (parseHidden(v) !== null) reset();
});
net.add(state, 'activation', { tanh: 'tanh', ReLU: 'relu', sigmoide: 'sigmoid', lineare: 'linear' }).name('Attivazione').onChange(reset);
const tr = gui.addFolder('Allenamento');
const live = () => trainer.setParams(params());
tr.add(state, 'learningRate', [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]).name('Learning rate').onChange(live);
tr.add(state, 'batchSize', 1, 64, 1).name('Batch').onChange(live);
tr.add(state, 'optimizer', { Adam: 'adam', SGD: 'sgd' }).name('Ottimizzatore').onChange(live);
tr.add(state, 'l2', [0, 0.001, 0.01, 0.1]).name('Regolarizz. L2').onChange(live);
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

// ---- Prova un fiore ----
const flower = [5.9, 3.0, 4.2, 1.3];
const sliders = $('#flower');
const flowerVals: HTMLSpanElement[] = [];
FEATURES.forEach((name, f) => {
  const row = document.createElement('label');
  row.className = 'slider-row';
  const input = document.createElement('input');
  input.type = 'range';
  input.min = String(IRIS.reduce((m, r) => Math.min(m, r[f]), 99));
  input.max = String(IRIS.reduce((m, r) => Math.max(m, r[f]), 0));
  input.step = '0.1';
  input.value = String(flower[f]);
  const val = document.createElement('span');
  val.textContent = `${flower[f].toFixed(1)} cm`;
  input.oninput = () => {
    flower[f] = Number(input.value);
    val.textContent = `${flower[f].toFixed(1)} cm`;
    dirty = true;
  };
  const span = document.createElement('span');
  span.textContent = name;
  row.append(span, input, val);
  sliders.appendChild(row);
  flowerVals.push(val);
});
const probsEl = $('#iris-probs');
const probBars = SPECIES.map((name, k) => {
  const label = document.createElement('b');
  label.textContent = name;
  const track = document.createElement('div');
  const bar = document.createElement('div');
  bar.className = 'bar';
  bar.style.background = css(SPECIES_RGB[k]);
  track.appendChild(bar);
  const pct = document.createElement('span');
  pct.className = 'pct';
  probsEl.append(label, track, pct);
  return { bar, pct };
});

// ---- Piano di due misure ----
const PLOT = 340;
const plotCanvas = $<HTMLCanvasElement>('#iris-plot');
const pctx = setupCanvas(plotCanvas, PLOT, PLOT);
const caption = $('#plot-caption');

/** Uscite di tutti i neuroni sulla griglia del piano scelto; le altre due misure restano alla media. */
function computeGrid(): Float32Array {
  const fx = state.xFeature;
  const fy = state.yFeature;
  const cells = G * G;
  const grid = new Float32Array(model.neuronCount * cells);
  const raw = [...mean];
  const x = new Float32Array(4);
  const cache = model.createCache();
  for (let r = 0; r < G; r++) {
    raw[fy] = range[fy][1] - ((r + 0.5) / G) * (range[fy][1] - range[fy][0]);
    for (let c = 0; c < G; c++) {
      raw[fx] = range[fx][0] + ((c + 0.5) / G) * (range[fx][1] - range[fx][0]);
      model.forward(normalize(raw, x), cache);
      let k = 0;
      for (let l = 1; l < cache.a.length; l++)
        for (let j = 0; j < cache.a[l].length; j++, k++) grid[k * cells + r * G + c] = cache.a[l][j];
    }
  }
  return grid;
}

function inputGrids(): Float32Array[] {
  return [0, 1, 2, 3].map((f) => {
    const g = new Float32Array(G * G);
    for (let r = 0; r < G; r++)
      for (let c = 0; c < G; c++) {
        if (f === state.xFeature) g[r * G + c] = (2 * (c + 0.5)) / G - 1;
        else if (f === state.yFeature) g[r * G + c] = 1 - (2 * (r + 0.5)) / G;
      }
    return g;
  });
}

const off = document.createElement('canvas');
off.width = off.height = G;
const offCtx = off.getContext('2d')!;

function drawPlot(grid: Float32Array, nHidden: number): void {
  const cells = G * G;
  const fx = state.xFeature;
  const fy = state.yFeature;
  const hov = network.hovered;
  const L = model.sizes.length - 1;
  if (hov && hov.layer > 0 && hov.layer < L) {
    // Mappa del neurone nascosto sotto il mouse
    let k = 0;
    for (let l = 1; l < hov.layer; l++) k += model.sizes[l];
    k += hov.j;
    const values = grid.subarray(k * cells, (k + 1) * cells);
    paintGrid(pctx, values, G, normalizer(state.activation, values));
    caption.textContent = `Neurone ${hov.j + 1} dello strato nascosto ${hov.layer} sul piano ${FEATURES[fx]} × ${FEATURES[fy]}.`;
  } else {
    // Colore = media dei colori delle specie pesata dalle probabilità della rete
    const img = offCtx.createImageData(G, G);
    for (let i = 0; i < cells; i++) {
      let r = 0, g = 0, b = 0, max = 0;
      for (let k = 0; k < 3; k++) {
        const p = grid[(nHidden + k) * cells + i];
        r += p * SPECIES_RGB[k][0];
        g += p * SPECIES_RGB[k][1];
        b += p * SPECIES_RGB[k][2];
        max = Math.max(max, p);
      }
      const w = 0.25 + 0.45 * max; // più la rete è sicura, più il colore è pieno
      img.data[i * 4] = 255 + (r - 255) * w;
      img.data[i * 4 + 1] = 255 + (g - 255) * w;
      img.data[i * 4 + 2] = 255 + (b - 255) * w;
      img.data[i * 4 + 3] = 255;
    }
    offCtx.putImageData(img, 0, 0);
    pctx.imageSmoothingEnabled = true;
    pctx.drawImage(off, 0, 0, plotCanvas.width, plotCanvas.height);
    caption.textContent = `Specie prevista su ${FEATURES[fx]} × ${FEATURES[fy]}, con le altre due misure alla media. Cerchio pieno = train, bordo scuro = test, × = sbagliato.`;
  }

  const W = plotCanvas.width;
  const dpr = W / PLOT;
  const px = (v: number) => ((v - range[fx][0]) / (range[fx][1] - range[fx][0])) * W;
  const py = (v: number) => (1 - (v - range[fy][0]) / (range[fy][1] - range[fy][0])) * W;

  // Griglia ogni centimetro
  pctx.strokeStyle = 'rgba(0,0,0,0.08)';
  pctx.fillStyle = 'rgba(0,0,0,0.45)';
  pctx.font = `${10 * dpr}px system-ui`;
  pctx.lineWidth = dpr;
  for (let v = Math.ceil(range[fx][0]); v <= range[fx][1]; v++) {
    pctx.beginPath();
    pctx.moveTo(px(v), 0);
    pctx.lineTo(px(v), W);
    pctx.stroke();
    pctx.fillText(`${v}`, px(v) + 2 * dpr, W - 3 * dpr);
  }
  for (let v = Math.ceil(range[fy][0]); v <= range[fy][1]; v++) {
    pctx.beginPath();
    pctx.moveTo(0, py(v));
    pctx.lineTo(W, py(v));
    pctx.stroke();
    pctx.fillText(`${v}`, 3 * dpr, py(v) - 2 * dpr);
  }

  const inTrain = new Set(trainIdx);
  const cache = model.createCache();
  const x = new Float32Array(4);
  IRIS.forEach((row, i) => {
    const pred = model.classify(model.output(normalize(row, x), cache));
    const cx = px(row[fx]);
    const cy = py(row[fy]);
    pctx.beginPath();
    pctx.arc(cx, cy, 3.6 * dpr, 0, 2 * Math.PI);
    pctx.fillStyle = css(SPECIES_RGB[row[4]]);
    pctx.fill();
    pctx.lineWidth = (inTrain.has(i) ? 1 : 1.8) * dpr;
    pctx.strokeStyle = inTrain.has(i) ? '#fff' : '#222';
    pctx.stroke();
    if (pred !== row[4]) {
      const s = 4.5 * dpr;
      pctx.strokeStyle = '#111';
      pctx.lineWidth = 1.6 * dpr;
      pctx.beginPath();
      pctx.moveTo(cx - s, cy - s);
      pctx.lineTo(cx + s, cy + s);
      pctx.moveTo(cx + s, cy - s);
      pctx.lineTo(cx - s, cy + s);
      pctx.stroke();
    }
  });

  // Il fiore dei cursori, come stella
  const sx = px(flower[fx]);
  const sy = py(flower[fy]);
  pctx.beginPath();
  for (let k = 0; k < 10; k++) {
    const rr = (k % 2 ? 4 : 10) * dpr;
    const a = (k * Math.PI) / 5 - Math.PI / 2;
    pctx.lineTo(sx + rr * Math.cos(a), sy + rr * Math.sin(a));
  }
  pctx.closePath();
  pctx.fillStyle = '#ffd43b';
  pctx.fill();
  pctx.strokeStyle = '#111';
  pctx.lineWidth = 1.2 * dpr;
  pctx.stroke();
  $('#axis-x').textContent = `${FEATURES[fx]} (cm) →`;
  $('#axis-y').textContent = `↑ ${FEATURES[fy]} (cm)`;
}

function renderConfusion(): void {
  const conf = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  const cache = model.createCache();
  for (let n = 0; n < test.n; n++) {
    const p = model.classify(model.output(test.x.subarray(n * 4, n * 4 + 4), cache));
    conf[test.y[n] * 3 + p]++;
  }
  const head = `<tr><th></th>${SPECIES.map((s) => `<th>${s}</th>`).join('')}</tr>`;
  const rows = SPECIES.map((s, t) => {
    const total = conf[t * 3] + conf[t * 3 + 1] + conf[t * 3 + 2] || 1;
    const cells = [0, 1, 2].map((p) => {
      const v = conf[t * 3 + p];
      const k = v / total;
      const bg = t === p ? css([43, 123, 185], k * 0.85) : css([224, 122, 63], Math.min(1, k * 4) * 0.85);
      return `<td style="background:${bg};color:${k > 0.55 ? '#fff' : '#333'}">${v || ''}</td>`;
    });
    return `<tr><th>${s}</th>${cells.join('')}</tr>`;
  }).join('');
  $<HTMLTableElement>('#iris-confusion').innerHTML = head + rows;
}

// ---- Ciclo di animazione: allena qualche passo e ridisegna ----
let dirty = true;
function frame(): void {
  requestAnimationFrame(frame);
  if (playing) {
    for (let s = 0; s < state.speed; s++) trainer.step();
    dirty = true;
  }
  if (!dirty) return;
  dirty = false;

  const grid = computeGrid();
  const snap = { weights: model.layers.map((l) => ({ W: l.W, b: l.b })), gridSize: G, grid } as unknown as SnapshotMessage;
  network.update(snap, inputGrids());
  const nHidden = model.neuronCount - 3;
  drawPlot(grid, nHidden);

  const out = model.output(normalize(flower, new Float32Array(4)));
  const best = model.classify(out);
  probBars.forEach(({ bar, pct }, k) => {
    bar.style.width = `${(out[k] * 100).toFixed(1)}%`;
    bar.style.opacity = k === best ? '1' : '0.45';
    pct.textContent = `${(out[k] * 100).toFixed(0)}%`;
  });

  const tr = evaluate(model, train);
  const te = evaluate(model, test);
  const epoch = trainer.epoch;
  $('#epoch').textContent = epoch.toFixed(1);
  $('#train-loss').textContent = tr.loss.toFixed(3);
  $('#test-loss').textContent = te.loss.toFixed(3);
  $('#train-acc').textContent = `${(tr.accuracy * 100).toFixed(1)}%`;
  $('#test-acc').textContent = `${(te.accuracy * 100).toFixed(1)}%`;
  if (epoch > lastEpochPushed) {
    chart.push(epoch, tr.loss, te.loss);
    lastEpochPushed = epoch;
  }
  renderConfusion();
}

network.onHover = () => (dirty = true);
reset();
requestAnimationFrame(frame);
