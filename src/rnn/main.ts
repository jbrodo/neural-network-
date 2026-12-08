import '../style.css';
import GUI from 'lil-gui';
import { createRng } from '../util/random';
import { countParams, sample } from '../deep/core';
import { LossChart } from '../viz/lossChart';
import { setupCanvas } from '../viz/heatmap';
import { NEG, POS } from '../viz/colors';
import { PROVERBI } from '../text/corpus';
import { encode, showChar } from '../text/data';
import { CharRNN, type RnnConfig } from './model';
import type { FromRnnWorker, RnnParams, ToRnnWorker } from './protocol';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;

const state = {
  hidden: 64,
  learningRate: 0.005,
  seqLength: 25,
  batchSize: 8,
  clip: 5,
  temperature: 0.7,
  seed: 1,
};
let text = PROVERBI;
const config = (): RnnConfig => ({ hidden: state.hidden, seed: state.seed });
const params = (): RnnParams => ({ learningRate: state.learningRate, seqLength: state.seqLength, batchSize: state.batchSize, clip: state.clip });

const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
const send = (m: ToRnnWorker) => worker.postMessage(m);

const playBtn = $<HTMLButtonElement>('#play');
const lossChart = new LossChart($('#loss'), 420, { labels: ['train (media mobile)', 'validazione'], height: 180 });

let playing = false;
let rnn: CharRNN | null = null;
let vocab: string[] = [];
let dirty = false;
let lastSample = 0;
const rng = createRng(Date.now() >>> 0);

// ---- Controlli ----
const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
$('#controls').appendChild($('.text-box'));
const arch = gui.addFolder('Rete');
arch.add(state, 'hidden', [16, 32, 64, 128]).name('Neuroni di memoria').onChange(reset);
const tr = gui.addFolder('Allenamento');
const live = () => send({ type: 'params', params: params() });
tr.add(state, 'learningRate', [0.001, 0.002, 0.005, 0.01, 0.02]).name('Learning rate (Adam)').onChange(live);
tr.add(state, 'seqLength', [5, 10, 25, 50, 100]).name('Passi di BPTT').onChange(live);
tr.add(state, 'batchSize', 1, 32, 1).name('Sequenze per passo').onChange(live);
tr.add(state, 'clip', { nessuno: 0, '1': 1, '5': 5, '20': 20 }).name('Taglio gradiente').onChange(live);
gui
  .add(state, 'temperature', 0.1, 1.5, 0.05)
  .name('Temperatura')
  .onChange(() => generate());
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent =
  '«Passi di BPTT» è quanto indietro nel tempo arriva il gradiente: con 5 la rete non può imparare legami più lunghi di 5 caratteri, anche se la memoria in avanti continua. Togli il taglio del gradiente e alza il learning rate per vederlo esplodere.';
$('#controls').appendChild(tip);

$<HTMLButtonElement>('#use-text').onclick = () => {
  const t = $<HTMLTextAreaElement>('#custom-text').value;
  if (t.trim().length < 200) {
    $('#status').textContent = 'Il testo è troppo corto: servono almeno 200 caratteri.';
    return;
  }
  text = t;
  reset();
};
$<HTMLButtonElement>('#use-default').onclick = () => {
  text = PROVERBI;
  reset();
};

function reset(): void {
  lossChart.reset();
  send({ type: 'reset', config: config(), params: params(), text });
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

// ---- Generazione ----
function generate(): void {
  if (!rnn) return;
  lastSample = performance.now();
  const prompt = encode(vocab, $<HTMLInputElement>('#prompt').value);
  let h: Float32Array = new Float32Array(rnn.H);
  const p = new Float32Array(rnn.V);
  let out = prompt.map((i) => vocab[i]).join('');
  let x = prompt.length ? prompt[prompt.length - 1] : vocab.indexOf('\n');
  for (const i of prompt.slice(0, -1)) h = rnn.stepHidden(h, i, new Float32Array(rnn.H));
  for (let k = 0; k < 400; k++) {
    h = rnn.stepHidden(h, Math.max(0, x), new Float32Array(rnn.H));
    x = sample(rnn.predict(h, p, state.temperature), rng);
    out += vocab[x];
  }
  $('#sample').textContent = out;
}
$<HTMLButtonElement>('#generate').onclick = generate;
$<HTMLInputElement>('#prompt').addEventListener('change', generate);
$<HTMLInputElement>('#probe').addEventListener('input', () => (dirty = true));

// ---- Linea del tempo: stato nascosto e previsioni ----
const CELL = 18;
const LABEL_W = 104;
const timeline = $<HTMLCanvasElement>('#timeline');
const gradsCanvas = $<HTMLCanvasElement>('#grads');
let hover = -1;
let timelineWidth = 1;
let probe: { xs: number[]; ys: number[] } = { xs: [], ys: [] };

function analyze(): void {
  if (!rnn) return;
  const enc = encode(vocab, $<HTMLInputElement>('#probe').value);
  probe = { xs: enc.slice(0, -1), ys: enc.slice(1) };
  if (probe.xs.length === 0) return;
  rnn.forward(probe.xs, new Float32Array(rnn.H), probe.ys);
  drawTimeline();
  drawGrads(rnn.backward(true));
}

const rgba = (base: readonly number[], a: number) => `rgba(${base.join(',')},${a.toFixed(3)})`;

function drawTimeline(): void {
  if (!rnn) return;
  const n = probe.xs.length;
  const H = rnn.H;
  const rowH = Math.max(2, Math.floor(160 / H));
  const top = 22;
  const predY = top + H * rowH + 6;
  const width = LABEL_W + n * CELL + 4;
  const height = predY + 26;
  timelineWidth = width;
  const ctx = setupCanvas(timeline, width, height);
  ctx.setTransform(timeline.width / width, 0, 0, timeline.height / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.font = '12px system-ui';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#666';
  ctx.textAlign = 'left';
  ctx.fillText('Ingresso', 0, top / 2);
  ctx.fillText('Stato nascosto', 0, top + (H * rowH) / 2);
  ctx.fillText('Previsione', 0, predY + 10);
  ctx.textAlign = 'center';
  for (let t = 0; t < n; t++) {
    const x = LABEL_W + t * CELL;
    ctx.fillStyle = '#222';
    ctx.font = '13px ui-monospace, monospace';
    ctx.fillText(showChar(vocab[probe.xs[t]]), x + CELL / 2, top / 2);
    const h = rnn.hs[t + 1];
    for (let j = 0; j < H; j++) {
      ctx.fillStyle = rgba(h[j] >= 0 ? POS : NEG, Math.abs(h[j]));
      ctx.fillRect(x, top + j * rowH, CELL - 1, rowH);
    }
    const p = rnn.ps[t];
    let best = 0;
    for (let k = 1; k < p.length; k++) if (p[k] > p[best]) best = k;
    ctx.fillStyle = rgba(POS, p[probe.ys[t]]);
    ctx.fillRect(x, predY, CELL - 1, 20);
    ctx.fillStyle = p[probe.ys[t]] > 0.5 ? '#fff' : '#222';
    ctx.fillText(showChar(vocab[best]), x + CELL / 2, predY + 10);
  }
  if (hover >= 0 && hover < n) {
    ctx.strokeStyle = '#111';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(LABEL_W + hover * CELL - 0.5, 1, CELL, height - 2);
  }
  updateInfo();
}

function updateInfo(): void {
  const el = $('#timeline-info');
  if (!rnn || hover < 0 || hover >= probe.xs.length) {
    el.textContent = 'Passa sopra una colonna per vedere le previsioni in quel punto.';
    return;
  }
  const p = rnn.ps[hover];
  const read = probe.xs
    .slice(0, hover + 1)
    .map((i) => vocab[i])
    .join('');
  const top = Array.from(p, (v, k) => [v, k] as const)
    .sort((a, b) => b[0] - a[0])
    .slice(0, 5)
    .map(([v, k]) => `«${showChar(vocab[k])}» ${(v * 100).toFixed(0)}%`)
    .join(', ');
  el.textContent = `Dopo aver letto «${read}» la rete prevede: ${top}. Quello vero è «${showChar(vocab[probe.ys[hover]])}» (${(p[probe.ys[hover]] * 100).toFixed(0)}%).`;
}

function drawGrads(norms: number[]): void {
  const n = norms.length;
  const plotH = 130;
  const width = LABEL_W + n * CELL + 4;
  const height = plotH + 26;
  const ctx = setupCanvas(gradsCanvas, width, height);
  ctx.setTransform(gradsCanvas.width / width, 0, 0, gradsCanvas.height / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const DECADES = 6;
  const ref = norms[n - 1] || 1;
  ctx.font = '11px system-ui';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'right';
  for (let d = 0; d <= DECADES; d += 2) {
    const y = plotH * (d / DECADES) + 4;
    ctx.fillStyle = '#888';
    ctx.fillText(d === 0 ? '1' : `10⁻${'⁰¹²³⁴⁵⁶'[d]}`, LABEL_W - 8, y);
    ctx.strokeStyle = 'rgba(0,0,0,0.08)';
    ctx.beginPath();
    ctx.moveTo(LABEL_W, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }
  ctx.textAlign = 'center';
  for (let t = 0; t < n; t++) {
    const x = LABEL_W + t * CELL;
    const r = norms[t] / ref;
    const level = r > 0 ? Math.max(0, Math.min(1, 1 + Math.log10(r) / DECADES)) : 0;
    const h = level * plotH;
    ctx.fillStyle = r > 1.0001 ? '#c0392b' : '#2b7bb9';
    ctx.fillRect(x + 2, plotH + 4 - h, CELL - 5, h);
    ctx.fillStyle = '#222';
    ctx.font = '13px ui-monospace, monospace';
    ctx.fillText(showChar(vocab[probe.xs[t]]), x + CELL / 2, plotH + 16);
  }
}

timeline.addEventListener('pointermove', (e) => {
  const r = timeline.getBoundingClientRect();
  const x = ((e.clientX - r.left) / r.width) * timelineWidth;
  const t = Math.floor((x - LABEL_W) / CELL);
  if (t !== hover) {
    hover = t;
    drawTimeline();
  }
});
timeline.addEventListener('pointerleave', () => {
  hover = -1;
  drawTimeline();
});

function render(): void {
  requestAnimationFrame(render);
  if (!rnn || !dirty) return;
  dirty = false;
  analyze();
  if (playing && performance.now() - lastSample > 2000) generate();
}

// ---- Messaggi dal worker ----
worker.onmessage = (e: MessageEvent<FromRnnWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'model': {
      vocab = msg.vocab;
      rnn = new CharRNN(vocab.length, msg.config.hidden, createRng(0));
      $('#param-count').textContent = countParams(rnn.params()).toLocaleString('it');
      $('#status').textContent = `Testo: ${msg.trainChars.toLocaleString('it')} caratteri per l'allenamento, ${msg.valChars.toLocaleString('it')} per la validazione, alfabeto di ${vocab.length} simboli.`;
      $('#loss-hint').textContent = `Tirando a caso tra ${vocab.length} simboli la perdita sarebbe ln ${vocab.length} ≈ ${Math.log(vocab.length).toFixed(2)}. Se la validazione sale mentre il train scende, la rete sta imparando a memoria i proverbi invece delle regole della lingua.`;
      break;
    }
    case 'progress':
      if (!rnn) break;
      rnn.load(msg.weights);
      dirty = true;
      if (!lastSample) generate();
      $('#epoch').textContent = msg.epoch.toFixed(2);
      $('#steps').textContent = msg.steps.toLocaleString('it');
      if (msg.playing) $('#speed').textContent = Math.round(msg.charsPerSec).toLocaleString('it');
      if (!Number.isNaN(msg.trainLoss)) {
        $('#train-loss').textContent = msg.trainLoss.toFixed(3);
        $('#grad-norm').textContent = msg.gradNorm.toFixed(2);
        lossChart.push(msg.epoch, msg.trainLoss, null);
      }
      break;
    case 'val':
      $('#val-loss').textContent = msg.loss.toFixed(3);
      lossChart.push(msg.epoch, null, msg.loss);
      break;
  }
};

reset();
requestAnimationFrame(render);
