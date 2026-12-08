import '../style.css';
import GUI from 'lil-gui';
import { createRng } from '../util/random';
import { setupCanvas } from '../viz/heatmap';
import { MultiChart } from '../viz/multiChart';
import { paintDigit } from '../mnist/draw';
import { pca2 } from '../gnn/gcn';
import { augment, PIXELS } from './simclr';
import type { ContrastiveSettings, FromContrastiveWorker, ToContrastiveWorker } from './protocol';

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
const CLASS_COLORS = ['#4e79a7', '#f28e2c', '#e15759', '#76b7b2', '#59a14f', '#edc949', '#af7aa1', '#ff9da7', '#9c755f', '#bab0ab'];
const state = { dataset: 'mnist' as DatasetName };
const settings: ContrastiveSettings = { shift: 2, noise: 0.15, erase: 7, tau: 0.5, learningRate: 0.002, seed: 1 };

const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
const send = (m: ToContrastiveWorker) => worker.postMessage(m);

const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
gui.add(state, 'dataset', Object.fromEntries(Object.entries(DATASETS).map(([k, v]) => [v.label, k]))).name('Dati').onChange(loadData);
const aug = gui.addFolder('Ritocchi (augmentation)');
const onAug = () => {
  send({ type: 'settings', settings });
  drawViews();
};
aug.add(settings, 'shift', [0, 1, 2, 3, 4]).name('Spostamento (pixel)').onChange(onAug);
aug.add(settings, 'noise', [0, 0.1, 0.15, 0.3]).name('Rumore').onChange(onAug);
aug.add(settings, 'erase', [0, 5, 7, 10]).name('Quadrato cancellato').onChange(onAug);
const lf = gui.addFolder('Perdita');
lf.add(settings, 'tau', [0.1, 0.2, 0.5, 1]).name('Temperatura τ').onChange(() => send({ type: 'settings', settings }));
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent =
  'Togli tutti i ritocchi (0 ovunque) e ricomincia: le due viste sono identiche, il compito diventa banale e la rete non impara niente di utile. I ritocchi decidono che cosa la rete impara a ignorare.';
$('#controls').appendChild(tip);

let ready = false;
let playing = false;
let trainImages: Uint8Array | null = null;
let testImages: Uint8Array | null = null;
let testLabels: Uint8Array | null = null;
let embeddings: Float32Array | null = null;
let dim = 32;
let coords: Float32Array | null = null;
let selected = -1;
const playBtn = $<HTMLButtonElement>('#play');
const chart = new MultiChart(
  $('#chart'),
  [
    { label: 'k-NN sulle rappresentazioni', color: '#6a3d9a' },
    { label: 'k-NN sui pixel', color: '#7f7f7f', dash: true },
  ],
  { width: 420, height: 160, xLabel: 'passo', yRange: [0, 1], emptyText: 'Premi Allena' },
);
let pixelKnn = NaN;

function loadData(): void {
  ready = false;
  playBtn.disabled = true;
  playBtn.textContent = 'Caricamento…';
  $('#status').textContent = 'Caricamento delle immagini…';
  send({ type: 'pause' });
  send({ type: 'init', baseUrl: new URL(DATASETS[state.dataset].dir, document.baseURI).href });
  embeddings = coords = null;
  selected = -1;
  chart.reset();
  $('#space-legend').innerHTML = DATASETS[state.dataset].names.map((n, c) => `<span><i style="background:${CLASS_COLORS[c]}"></i>${n}</span>`).join('');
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
  chart.reset();
  send({ type: 'reset', settings });
  if (playing) send({ type: 'play' });
};

// ---- Viste ritoccate ----
const VIEW_ROWS = 6;
const viewCtxs: CanvasRenderingContext2D[][] = [];
for (let r = 0; r < VIEW_ROWS; r++) {
  const row = document.createElement('div');
  row.className = 'view-row';
  viewCtxs.push(
    [0, 1, 2].map((k) => {
      const c = document.createElement('canvas');
      c.width = c.height = 28;
      if (k === 1) row.appendChild(Object.assign(document.createElement('span'), { className: 'arrow', textContent: '→' }));
      row.appendChild(c);
      return c.getContext('2d')!;
    }),
  );
  $('#views').appendChild(row);
}
let viewSeed = 1;
function drawViews(): void {
  if (!trainImages) return;
  const rng = createRng(viewSeed);
  const buf = new Float32Array(PIXELS);
  for (let r = 0; r < VIEW_ROWS; r++) {
    const src = (r * 7 + viewSeed * 13) % 200;
    paintDigit(viewCtxs[r][0], trainImages.subarray(src * PIXELS, (src + 1) * PIXELS), true);
    for (let v = 1; v < 3; v++) {
      augment(trainImages, src * PIXELS, buf, 0, settings, rng);
      paintDigit(viewCtxs[r][v], buf.map((x) => Math.min(1, Math.max(0, x))));
    }
  }
}
$<HTMLButtonElement>('#new-views').onclick = () => {
  viewSeed++;
  drawViews();
};

// ---- Spazio delle rappresentazioni ----
const SP = 360;
const space = $<HTMLCanvasElement>('#space');
const spCtx = setupCanvas(space, SP, SP);
const toXY = (i: number): [number, number] => {
  let max = 1e-6;
  for (const v of coords!) max = Math.max(max, Math.abs(v));
  return [SP / 2 + (coords![2 * i] / max) * (SP / 2 - 10), SP / 2 - (coords![2 * i + 1] / max) * (SP / 2 - 10)];
};
function drawSpace(): void {
  const dpr = space.width / SP;
  spCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  spCtx.fillStyle = '#fbfbf9';
  spCtx.fillRect(0, 0, SP, SP);
  if (!coords || !testLabels) {
    spCtx.fillStyle = '#888';
    spCtx.font = '13px system-ui';
    spCtx.textAlign = 'center';
    spCtx.fillText('In attesa della rete…', SP / 2, SP / 2);
    return;
  }
  let max = 1e-6;
  for (const v of coords) max = Math.max(max, Math.abs(v));
  for (let i = 0; i < testLabels.length; i++) {
    const x = SP / 2 + (coords[2 * i] / max) * (SP / 2 - 10);
    const y = SP / 2 - (coords[2 * i + 1] / max) * (SP / 2 - 10);
    spCtx.fillStyle = CLASS_COLORS[testLabels[i]];
    spCtx.globalAlpha = 0.75;
    spCtx.beginPath();
    spCtx.arc(x, y, 2.6, 0, Math.PI * 2);
    spCtx.fill();
  }
  spCtx.globalAlpha = 1;
  if (selected >= 0) {
    const [x, y] = toXY(selected);
    spCtx.strokeStyle = '#111';
    spCtx.lineWidth = 2;
    spCtx.beginPath();
    spCtx.arc(x, y, 7, 0, Math.PI * 2);
    spCtx.stroke();
  }
}

function showNeighbors(): void {
  const el = $('#neighbors');
  el.replaceChildren();
  if (selected < 0 || !embeddings || !testImages || !testLabels) return;
  const sims = Array.from({ length: testLabels.length }, (_, j) => {
    let s = 0;
    for (let k = 0; k < dim; k++) s += embeddings![selected * dim + k] * embeddings![j * dim + k];
    return [s, j];
  }).sort((a, b) => b[0] - a[0]);
  sims.slice(0, 9).forEach(([s, j], rank) => {
    const fig = document.createElement('figure');
    const c = document.createElement('canvas');
    c.width = c.height = 28;
    paintDigit(c.getContext('2d')!, testImages!.subarray(j * PIXELS, (j + 1) * PIXELS), true);
    const cap = document.createElement('figcaption');
    cap.textContent = rank === 0 ? 'scelta' : s.toFixed(2);
    if (testLabels![j] !== testLabels![selected]) cap.className = 'bad';
    fig.append(c, cap);
    el.appendChild(fig);
  });
}

space.addEventListener('pointerdown', (e) => {
  if (!coords || !testLabels) return;
  const r = space.getBoundingClientRect();
  const x = ((e.clientX - r.left) / r.width) * SP;
  const y = ((e.clientY - r.top) / r.height) * SP;
  let best = -1;
  let bd = Infinity;
  for (let i = 0; i < testLabels.length; i++) {
    const [px, py] = toXY(i);
    const d = (px - x) ** 2 + (py - y) ** 2;
    if (d < bd) [best, bd] = [i, d];
  }
  selected = best;
  drawSpace();
  showNeighbors();
});

worker.onmessage = (e: MessageEvent<FromContrastiveWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'ready':
      ready = true;
      trainImages = msg.trainImages;
      testImages = msg.testImages;
      testLabels = msg.testLabels;
      pixelKnn = msg.pixelKnn;
      $('#pixel').textContent = `${(pixelKnn * 100).toFixed(1)}%`;
      $('#status').textContent =
        'Dati caricati. Premi Allena: ogni passo elabora 128 viste. Dopo un minuto o due le rappresentazioni battono i pixel grezzi.';
      playBtn.disabled = false;
      setPlaying(false);
      drawViews();
      send({ type: 'reset', settings });
      break;
    case 'error':
      $('#status').textContent = `Errore nel caricamento dei dati: ${msg.message}`;
      break;
    case 'progress':
      $('#steps').textContent = msg.steps.toLocaleString('it');
      $('#loss').textContent = Number.isNaN(msg.loss) ? '–' : msg.loss.toFixed(3);
      $('#top1').textContent = Number.isNaN(msg.top1) ? '–' : `${(msg.top1 * 100).toFixed(0)}%`;
      break;
    case 'eval':
      embeddings = msg.embeddings;
      dim = msg.dim;
      coords = pca2(embeddings, testLabels!.length, dim);
      $('#knn').textContent = `${(msg.knn * 100).toFixed(1)}%`;
      chart.push(msg.steps, [msg.knn, pixelKnn]);
      chart.draw();
      drawSpace();
      showNeighbors();
      break;
  }
};

drawSpace();
loadData();
