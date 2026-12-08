import '../style.css';
import GUI from 'lil-gui';
import { createRng } from '../util/random';
import { countParams, sample, softmax } from '../deep/core';
import { LossChart } from '../viz/lossChart';
import { setupCanvas } from '../viz/heatmap';
import { POS } from '../viz/colors';
import { PROVERBI } from '../text/corpus';
import { encode, showChar } from '../text/data';
import { TinyGPT, type GptConfig } from './model';
import type { FromGptWorker, GptParams, ToGptWorker } from './protocol';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;

const state = {
  context: 32,
  dim: 32,
  heads: 2,
  layers: 2,
  learningRate: 0.003,
  batchSize: 8,
  temperature: 0.7,
  seed: 1,
};
let text = PROVERBI;
const config = (): GptConfig => ({ context: state.context, dim: state.dim, heads: state.heads, layers: state.layers, seed: state.seed });
const params = (): GptParams => ({ learningRate: state.learningRate, batchSize: state.batchSize });

const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
const send = (m: ToGptWorker) => worker.postMessage(m);

const playBtn = $<HTMLButtonElement>('#play');
const promptEl = $<HTMLInputElement>('#prompt');
const lossChart = new LossChart($('#loss'), 420, { labels: ['train (media mobile)', 'validazione'], height: 180 });

let playing = false;
let gpt: TinyGPT | null = null;
let vocab: string[] = [];
let dirty = false;
const rng = createRng(Date.now() >>> 0);

// ---- Controlli ----
const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
$('#controls').appendChild($('.text-box'));
const arch = gui.addFolder('Rete');
arch.add(state, 'context', [8, 16, 32, 48]).name('Contesto (caratteri)').onChange(reset);
arch.add(state, 'dim', [16, 32, 48, 64]).name('Dimensione vettori').onChange(reset);
arch.add(state, 'heads', [1, 2, 4]).name("Teste d'attenzione").onChange(reset);
arch.add(state, 'layers', [1, 2, 3]).name('Blocchi').onChange(reset);
const tr = gui.addFolder('Allenamento');
const live = () => send({ type: 'params', params: params() });
tr.add(state, 'learningRate', [0.0005, 0.001, 0.003, 0.006, 0.01]).name('Learning rate (Adam)').onChange(live);
tr.add(state, 'batchSize', 1, 32, 1).name('Sequenze per passo').onChange(live);
gui
  .add(state, 'temperature', 0.1, 1.5, 0.05)
  .name('Temperatura')
  .onChange(() => (dirty = true));
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent =
  "Con un solo blocco e una testa si vede bene il lavoro dell'attenzione: spesso una testa impara a guardare il carattere appena prima, un'altra l'inizio della parola. Il contesto è la memoria del transformer: oltre quel numero di caratteri non vede nulla.";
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
promptEl.addEventListener('input', () => (dirty = true));
$<HTMLButtonElement>('#clear-prompt').onclick = () => {
  promptEl.value = '';
  dirty = true;
};

/** Gli ultimi caratteri del testo che entrano nel contesto (almeno uno: l'a capo iniziale). */
function contextOf(s: string): number[] {
  const enc = encode(vocab, s);
  const nl = vocab.indexOf('\n');
  const all = nl >= 0 ? [nl, ...enc] : enc;
  return all.slice(-state.context);
}

// ---- Prossimo carattere ----
const nextEl = $('#next');
/** Dieci righe cliccabili, create una volta sola: si aggiornano senza essere ricreate. */
const nextRows = Array.from({ length: 10 }, () => {
  const row = document.createElement('button');
  row.className = 'next-row';
  const ch = document.createElement('b');
  const track = document.createElement('span');
  track.className = 'track';
  const bar = document.createElement('span');
  bar.className = 'bar';
  track.appendChild(bar);
  const pct = document.createElement('span');
  pct.className = 'pct';
  row.append(ch, track, pct);
  row.onclick = () => {
    const k = Number(row.dataset.k);
    if (Number.isInteger(k) && vocab[k] !== undefined) {
      promptEl.value += vocab[k];
      dirty = true;
    }
  };
  nextEl.appendChild(row);
  return row;
});
function renderNext(): void {
  if (!gpt) return;
  const ctx = contextOf(promptEl.value);
  if (!ctx.length) return;
  gpt.forward(ctx);
  const V = gpt.V;
  const last = gpt.logits.subarray((ctx.length - 1) * V, ctx.length * V);
  const p = new Float32Array(V);
  softmax(last, p);
  const top = Array.from(p, (v, k) => [v, k] as const)
    .sort((a, b) => b[0] - a[0])
    .slice(0, 10);
  top.forEach(([v, k], r) => {
    const row = nextRows[r];
    row.dataset.k = String(k);
    row.title = `Aggiungi «${showChar(vocab[k])}»`;
    row.querySelector('b')!.textContent = showChar(vocab[k]);
    row.querySelector<HTMLSpanElement>('.bar')!.style.width = `${(v * 100).toFixed(1)}%`;
    row.querySelector('.pct')!.textContent = `${(v * 100).toFixed(1)}%`;
  });
  renderAttention(ctx);
}

$<HTMLButtonElement>('#generate').onclick = () => {
  if (!gpt) return;
  const start = promptEl.value;
  let all = contextOf(start);
  let added = '';
  const p = new Float32Array(gpt.V);
  for (let k = 0; k < 80; k++) {
    gpt.forward(all);
    softmax(gpt.logits.subarray((all.length - 1) * gpt.V, all.length * gpt.V), p, state.temperature);
    const next = sample(p, rng);
    added += vocab[next];
    all = [...all, next].slice(-state.context);
  }
  const out = $('#sample');
  out.replaceChildren(document.createTextNode(start));
  const b = document.createElement('b');
  b.textContent = added;
  out.appendChild(b);
  dirty = true;
};

// ---- Attenzione ----
const headsEl = $('#heads');
const focusEl = $('#focus');
let headCanvases: { canvas: HTMLCanvasElement; l: number; h: number }[] = [];
let focusRow = -1;
let lastCtx: number[] = [];
const CELL = 11;
const LBL = 14;

function buildHeads(): void {
  headsEl.replaceChildren();
  headCanvases = [];
  for (let l = 0; l < state.layers; l++) {
    for (let h = 0; h < state.heads; h++) {
      const fig = document.createElement('figure');
      const cap = document.createElement('figcaption');
      cap.textContent = `Blocco ${l + 1}, testa ${h + 1}`;
      const canvas = document.createElement('canvas');
      fig.append(cap, canvas);
      headsEl.appendChild(fig);
      headCanvases.push({ canvas, l, h });
      canvas.addEventListener('pointermove', (e) => {
        const r = canvas.getBoundingClientRect();
        const size = LBL + lastCtx.length * CELL;
        const t = Math.floor((((e.clientY - r.top) / r.height) * size - LBL) / CELL);
        if (t !== focusRow && t >= 0 && t < lastCtx.length) {
          focusRow = t;
          renderAttention(lastCtx);
        }
      });
    }
  }
}

function renderAttention(ctxIdx: number[]): void {
  if (!gpt) return;
  lastCtx = ctxIdx;
  const n = ctxIdx.length;
  if (focusRow >= n || focusRow < 0) focusRow = n - 1;
  const size = LBL + n * CELL;
  for (const { canvas, l, h } of headCanvases) {
    const att = gpt.caches[l]?.att[h];
    if (!att) continue;
    const ctx = setupCanvas(canvas, size, size);
    ctx.setTransform(canvas.width / size, 0, 0, canvas.height / size, 0, 0);
    ctx.clearRect(0, 0, size, size);
    ctx.font = '9px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#555';
    for (let t = 0; t < n; t++) {
      const c = showChar(vocab[ctxIdx[t]]);
      ctx.fillText(c, LBL + t * CELL + CELL / 2, LBL / 2);
      ctx.fillText(c, LBL / 2, LBL + t * CELL + CELL / 2);
    }
    for (let t = 0; t < n; t++) {
      for (let u = 0; u <= t; u++) {
        ctx.fillStyle = `rgba(${POS.join(',')},${Math.min(1, att[t * n + u] * 1.4).toFixed(3)})`;
        ctx.fillRect(LBL + u * CELL, LBL + t * CELL, CELL - 1, CELL - 1);
      }
      for (let u = t + 1; u < n; u++) {
        ctx.fillStyle = '#f3f3f3';
        ctx.fillRect(LBL + u * CELL, LBL + t * CELL, CELL - 1, CELL - 1);
      }
    }
    ctx.strokeStyle = '#111';
    ctx.lineWidth = 1.2;
    ctx.strokeRect(LBL - 0.5, LBL + focusRow * CELL - 0.5, n * CELL, CELL);
  }
  // Testo colorato secondo l'attenzione della posizione scelta, una riga per testa.
  focusEl.replaceChildren();
  const title = document.createElement('p');
  title.className = 'hint';
  title.style.minHeight = '0';
  const read = ctxIdx
    .slice(0, focusRow + 1)
    .map((i) => vocab[i])
    .join('');
  title.textContent = `La posizione ${focusRow + 1} (carattere «${showChar(vocab[ctxIdx[focusRow]])}», ha letto «${read.replace(/\n/g, '↵')}») guarda:`;
  focusEl.appendChild(title);
  for (const { l, h } of headCanvases) {
    const att = gpt.caches[l].att[h];
    const line = document.createElement('div');
    line.className = 'focus-line';
    const label = document.createElement('span');
    label.className = 'focus-label';
    label.textContent = `B${l + 1} T${h + 1}`;
    line.appendChild(label);
    for (let u = 0; u < n; u++) {
      const s = document.createElement('span');
      s.className = 'focus-char';
      s.textContent = showChar(vocab[ctxIdx[u]]);
      const a = u <= focusRow ? att[focusRow * n + u] : 0;
      s.style.background = `rgba(${POS.join(',')},${Math.min(1, a * 1.4).toFixed(3)})`;
      if (a > 0.45) s.style.color = '#fff';
      if (u === focusRow) s.classList.add('query');
      if (u > focusRow) s.classList.add('future');
      s.title = `${(a * 100).toFixed(1)}%`;
      line.appendChild(s);
    }
    focusEl.appendChild(line);
  }
}

function render(): void {
  requestAnimationFrame(render);
  if (!gpt || !dirty) return;
  dirty = false;
  renderNext();
}

// ---- Messaggi dal worker ----
worker.onmessage = (e: MessageEvent<FromGptWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'model':
      vocab = msg.vocab;
      gpt = new TinyGPT(vocab.length, msg.config, createRng(0));
      buildHeads();
      $('#param-count').textContent = countParams(gpt.params()).toLocaleString('it');
      $('#status').textContent = `Testo: ${msg.trainChars.toLocaleString('it')} caratteri per l'allenamento, ${msg.valChars.toLocaleString('it')} per la validazione, alfabeto di ${vocab.length} simboli.`;
      $('#loss-hint').textContent = `Tirando a caso tra ${vocab.length} simboli la perdita sarebbe ln ${vocab.length} ≈ ${Math.log(vocab.length).toFixed(2)}. Con un testo così piccolo, dopo un po' la rete impara i proverbi a memoria: la perdita di validazione smette di scendere e risale.`;
      break;
    case 'progress':
      if (!gpt) break;
      gpt.load(msg.weights);
      dirty = true;
      $('#epoch').textContent = msg.epoch.toFixed(2);
      $('#steps').textContent = msg.steps.toLocaleString('it');
      if (msg.playing) $('#speed').textContent = Math.round(msg.charsPerSec).toLocaleString('it');
      if (!Number.isNaN(msg.trainLoss)) {
        $('#train-loss').textContent = msg.trainLoss.toFixed(3);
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
