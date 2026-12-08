import '../style.css';
import GUI from 'lil-gui';
import { createRng } from '../util/random';
import { load } from '../deep/core';
import type { Sequential } from '../deep/layers';
import { PIXELS } from '../mnist/data';
import { paintDigit } from '../mnist/draw';
import { buildCnn, type CnnConfig } from '../cnn/model';
import type { CnnParams, FromCnnWorker, ToCnnWorker } from '../cnn/protocol';
import { diverging } from '../viz/colors';
import { ProbBars } from '../viz/confusion';
import { MultiChart } from '../viz/multiChart';
import { argmax, fgsm, pgd, predict, randomNoise, type AttackName, type AttackOptions } from './attacks';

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
const CONFIG: CnnConfig = { filters1: 8, kernel1: 5, filters2: 16, seed: 1 };
const PARAMS: CnnParams = { learningRate: 0.002, batchSize: 16 };
const state = { dataset: 'mnist' as DatasetName, attack: 'fgsm' as AttackName, eps: 0.15, steps: 10, target: -1 };
const ds = () => DATASETS[state.dataset];

const worker = new Worker(new URL('../cnn/worker.ts', import.meta.url), { type: 'module' });
const send = (m: ToCnnWorker) => worker.postMessage(m);

const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
gui.add(state, 'dataset', Object.fromEntries(Object.entries(DATASETS).map(([k, v]) => [v.label, k]))).name('Dati').onChange(loadData);
gui.add(state, 'attack', { FGSM: 'fgsm', PGD: 'pgd', 'Rumore casuale': 'noise' }).name('Attacco').onChange(() => (dirty = true));
gui.add(state, 'eps', 0, 0.3, 0.01).name('ε (ritocco massimo)').onChange(() => (dirty = true));
gui.add(state, 'steps', [5, 10, 20, 40]).name('Passi di PGD').onChange(() => (dirty = true));
let targetCtl = gui.add(state, 'target', {}).name('Bersaglio');
function buildTargets(): void {
  targetCtl.destroy();
  const opts: Record<string, number> = { 'nessuno (basta sbagliare)': -1 };
  ds().names.forEach((n, k) => (opts[n] = k));
  state.target = -1;
  targetCtl = gui.add(state, 'target', opts).name('Bersaglio').onChange(() => (dirty = true));
}
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent =
  'I pixel vanno da 0 (bianco) a 1 (nero): ε = 0.1 vuol dire che nessun pixel cambia più del 10%. Allena la rete qualche secondo, poi alza ε piano piano e guarda quando cambia la risposta.';
$('#controls').appendChild(tip);

let net: Sequential | null = null;
let ready = false;
let playing = false;
let testImages: Uint8Array | null = null;
let testLabels: Uint8Array | null = null;
let current = 0;
let dirty = true;
let lastWeights = 0;
const playBtn = $<HTMLButtonElement>('#play');

function loadData(): void {
  ready = false;
  playBtn.disabled = true;
  playBtn.textContent = 'Caricamento…';
  $('#status').textContent = 'Caricamento delle immagini…';
  send({ type: 'pause' });
  send({ type: 'init', baseUrl: new URL(ds().dir, document.baseURI).href });
  buildTargets();
  barsOrig.setNames($('#p-orig'), ds().names);
  barsAdv.setNames($('#p-adv'), ds().names);
  epsChart.reset();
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

const image = (n: number) => {
  const x = new Float32Array(PIXELS);
  for (let k = 0; k < PIXELS; k++) x[k] = testImages![n * PIXELS + k] / 255;
  return x;
};
$<HTMLButtonElement>('#sample').onclick = () => {
  if (!testLabels) return;
  current = Math.floor(Math.random() * testLabels.length);
  dirty = true;
};
$<HTMLButtonElement>('#next').onclick = () => {
  if (!testLabels) return;
  current = (current + 1) % testLabels.length;
  dirty = true;
};

const barsOrig = new ProbBars($('#p-orig'), DATASETS.mnist.names);
const barsAdv = new ProbBars($('#p-adv'), DATASETS.mnist.names);
const ctxOf = (id: string) => $<HTMLCanvasElement>(id).getContext('2d')!;
const origCtx = ctxOf('#c-orig');
const pertCtx = ctxOf('#c-pert');
const advCtx = ctxOf('#c-adv');
const pertImg = new ImageData(28, 28);

function attack(name: AttackName, x: Float32Array, label: number, o: AttackOptions, seed = 1): Float32Array {
  if (name === 'fgsm') return fgsm(net!, x, label, o);
  if (name === 'pgd') return pgd(net!, x, label, o);
  return randomNoise(x, o.eps, createRng(seed));
}

function render(): void {
  requestAnimationFrame(render);
  measureTick();
  if (!net || !testImages || !testLabels || !dirty) return;
  dirty = false;
  const x = image(current);
  const label = testLabels[current];
  const adv = attack(state.attack, x, label, { eps: state.eps, steps: state.steps, target: state.target }, current);
  paintDigit(origCtx, x);
  paintDigit(advCtx, adv);
  let max = 1e-6;
  for (let k = 0; k < PIXELS; k++) max = Math.max(max, Math.abs(adv[k] - x[k]));
  for (let k = 0; k < PIXELS; k++) diverging((adv[k] - x[k]) / max, pertImg.data, k * 4);
  pertCtx.putImageData(pertImg, 0, 0);
  $('#pert-cap').textContent = state.eps > 0 ? `Perturbazione (×${(1 / max).toFixed(0)})` : 'Perturbazione';
  const p0 = predict(net, x);
  const p1 = predict(net, adv);
  barsOrig.update(p0);
  barsAdv.update(p1);
  const names = ds().names;
  const a0 = argmax(p0);
  const a1 = argmax(p1);
  const pc = (v: number) => `${(v * 100).toFixed(0)}%`;
  let v = `Etichetta vera: <b>${names[label]}</b>. Prima la rete dice <b>${names[a0]}</b> (${pc(p0[a0])}), dopo dice <b>${names[a1]}</b> (${pc(p1[a1])}). `;
  if (a0 !== label) v += 'La rete sbagliava già sull’originale: scegli un’altra immagine o allena ancora.';
  else if (state.target >= 0 && a1 === state.target) v += '<span class="bad">Bersaglio colpito.</span>';
  else if (a1 !== label) v += '<span class="bad">Ingannata.</span>';
  else v += '<span class="good">Resiste</span>: prova un ε più grande o PGD.';
  $('#verdict').innerHTML = v;
}

// ---- Accuratezza al variare di ε ----
const EPS_LIST = [0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3];
const N_MEASURE = 200;
const epsChart = new MultiChart(
  $('#eps-chart'),
  [
    { label: 'Rumore casuale', color: '#7f7f7f' },
    { label: 'FGSM', color: '#f28e2c' },
    { label: 'PGD (10 passi)', color: '#e15759' },
  ],
  { width: 620, height: 240, xLabel: 'ε', xRange: [0, 0.3], yRange: [0, 1], emptyText: 'Premi Misura' },
);
let measure: { e: number; i: number; ok: number[] } | null = null;
let measureNet: Sequential | null = null;
$<HTMLButtonElement>('#measure').onclick = () => {
  if (!net || !testLabels) return;
  // Copia dei pesi di adesso: la misura non cambia se la rete continua ad allenarsi.
  measureNet = buildCnn(CONFIG, createRng(0));
  load(measureNet.params(), net.params().map((p) => p.w.slice()));
  measure = { e: 0, i: 0, ok: [0, 0, 0] };
  epsChart.reset();
};
function measureTick(): void {
  if (!measure || !measureNet || !testImages || !testLabels) return;
  const t0 = performance.now();
  const saved = net;
  net = measureNet;
  while (measure && performance.now() - t0 < 12) {
    const eps = EPS_LIST[measure.e];
    const x = image(measure.i);
    const y = testLabels[measure.i];
    const o = { eps, steps: 10, target: -1 };
    (['noise', 'fgsm', 'pgd'] as AttackName[]).forEach((name, k) => {
      if (argmax(predict(measureNet!, attack(name, x, y, o, measure!.i))) === y) measure!.ok[k]++;
    });
    if (++measure.i < N_MEASURE) continue;
    epsChart.push(eps, measure.ok.map((c) => c / N_MEASURE));
    epsChart.draw();
    if (++measure.e < EPS_LIST.length) measure = { e: measure.e, i: 0, ok: [0, 0, 0] };
    else measure = null;
  }
  net = saved;
  $('#measure-status').textContent = measure ? `ε = ${EPS_LIST[measure.e]}: immagine ${measure.i} di ${N_MEASURE}…` : 'Fatto.';
}

// ---- Messaggi dal worker ----
worker.onmessage = (e: MessageEvent<FromCnnWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'ready':
      ready = true;
      testImages = msg.testImages;
      testLabels = msg.testLabels;
      $('#status').textContent = 'Dati caricati. Premi Allena: dopo una decina di secondi la rete supera il 90%, ed è il momento di ingannarla.';
      playBtn.disabled = false;
      setPlaying(false);
      current = 0;
      send({ type: 'reset', config: CONFIG, params: PARAMS });
      break;
    case 'error':
      $('#status').textContent = `Errore nel caricamento dei dati: ${msg.message}`;
      break;
    case 'model':
      net = buildCnn(msg.config, createRng(0));
      dirty = true;
      break;
    case 'progress': {
      if (!net) break;
      $('#epoch').textContent = msg.epoch.toFixed(2);
      const now = performance.now();
      if (now - lastWeights > 1000 || !msg.playing) {
        lastWeights = now;
        load(net.params(), msg.weights);
        dirty = true;
      }
      break;
    }
    case 'test':
      $('#test-acc').textContent = `${(msg.accuracy * 100).toFixed(1)}%`;
      break;
  }
};

loadData();
requestAnimationFrame(render);
