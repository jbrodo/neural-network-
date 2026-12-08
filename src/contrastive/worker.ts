/// <reference lib="webworker" />
/** Allenamento contrastivo in un thread separato: niente etichette, solo coppie di viste della stessa immagine. */
import { Adam } from '../deep/core';
import { DenseNet } from '../deep/dense';
import { Ema, TrainLoop } from '../deep/loop';
import { loadMnist, type MnistSet } from '../mnist/data';
import { createRng, type Rng } from '../util/random';
import { augment, infoNce, knnAccuracy, normalizeRows, PIXELS } from './simclr';
import type { ContrastiveSettings, FromContrastiveWorker, ToContrastiveWorker } from './protocol';

declare const self: DedicatedWorkerGlobalScope;

export const EMBED = 32;
export const N_TEST = 1000;
/** Etichette usate solo per misurare: 10 immagini per classe. */
const LABELS_PER_CLASS = 10;
const BATCH = 64;
const PROGRESS_MS = 300;
const EVAL_MS = 4000;

let train: MnistSet | null = null;
let test: MnistSet | null = null;
let labeled: number[] = [];
let net: DenseNet | null = null;
let opt: Adam | null = null;
let s: ContrastiveSettings = { shift: 2, noise: 0.15, erase: 7, tau: 0.5, learningRate: 0.002, seed: 1 };
let rng: Rng = createRng(1);
let steps = 0;
let lastProgress = 0;
let lastEval = 0;
const emaLoss = new Ema(0.05);
const emaTop1 = new Ema(0.05);
const X = new Float32Array(2 * BATCH * PIXELS);

const post = (msg: FromContrastiveWorker, transfer: Transferable[] = []) => self.postMessage(msg, transfer);

const loop = new TrainLoop(step, () => {
  const now = performance.now();
  if (now - lastProgress > PROGRESS_MS) sendProgress();
  if (now - lastEval > EVAL_MS) runEval();
});

self.onmessage = (e: MessageEvent<ToContrastiveWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'init':
      loop.pause();
      void init(msg.baseUrl);
      break;
    case 'reset':
      s = msg.settings;
      rng = createRng(s.seed);
      net = new DenseNet([PIXELS, 256, 128, EMBED], rng);
      opt = new Adam(net.params());
      steps = 0;
      emaLoss.reset();
      emaTop1.reset();
      sendProgress();
      runEval();
      break;
    case 'settings':
      s = msg.settings;
      break;
    case 'play':
      loop.play();
      break;
    case 'pause':
      loop.pause();
      sendProgress();
      runEval();
      break;
  }
};

function pixels(set: MnistSet, idx: number[]): Float32Array {
  const out = new Float32Array(idx.length * PIXELS);
  idx.forEach((i, r) => {
    for (let k = 0; k < PIXELS; k++) out[r * PIXELS + k] = set.images[i * PIXELS + k] / 255;
  });
  return out;
}

async function init(baseUrl: string): Promise<void> {
  try {
    const data = await loadMnist(baseUrl);
    train = data.train;
    test = data.test;
    const count = new Array(10).fill(0);
    labeled = [];
    for (let i = 0; i < train.n && labeled.length < 10 * LABELS_PER_CLASS; i++)
      if (count[train.labels[i]] < LABELS_PER_CLASS) {
        count[train.labels[i]]++;
        labeled.push(i);
      }
    // Riferimento: k-NN direttamente sui pixel, con le stesse poche etichette.
    const testIdx = Array.from({ length: N_TEST }, (_, i) => i);
    const a = pixels(train, labeled);
    const b = pixels(test, testIdx);
    normalizeRows(a, labeled.length, PIXELS);
    normalizeRows(b, N_TEST, PIXELS);
    const pixelKnn = knnAccuracy(a, labeled.map((i) => train!.labels[i]), b, test.labels.subarray(0, N_TEST), PIXELS, 1);
    net = null;
    post({
      type: 'ready',
      trainImages: train.images.slice(0, 200 * PIXELS),
      testImages: test.images.slice(0, N_TEST * PIXELS),
      testLabels: test.labels.slice(0, N_TEST),
      pixelKnn,
    });
  } catch (err) {
    post({ type: 'error', message: String(err) });
  }
}

function step(): void {
  if (!net || !opt || !train) return;
  for (let b = 0; b < BATCH; b++) {
    const i = Math.floor(rng() * train.n);
    augment(train.images, i * PIXELS, X, 2 * b * PIXELS, s, rng);
    augment(train.images, i * PIXELS, X, (2 * b + 1) * PIXELS, s, rng);
  }
  const H = net.forward(X, 2 * BATCH);
  const r = infoNce(H, 2 * BATCH, EMBED, s.tau);
  net.backward(r.dH);
  opt.step(s.learningRate, 1, 5);
  emaLoss.push(r.loss);
  emaTop1.push(r.top1);
  steps++;
}

function sendProgress(): void {
  lastProgress = performance.now();
  post({ type: 'progress', playing: loop.playing, steps, loss: emaLoss.value, top1: emaTop1.value });
}

function embed(set: MnistSet, idx: number[]): Float32Array {
  const H = net!.forward(pixels(set, idx), idx.length).slice();
  normalizeRows(H, idx.length, EMBED);
  return H;
}

function runEval(): void {
  lastEval = performance.now();
  if (!net || !train || !test) return;
  const testIdx = Array.from({ length: N_TEST }, (_, i) => i);
  const te = embed(test, testIdx);
  const tr = embed(train, labeled);
  const knn = knnAccuracy(tr, labeled.map((i) => train!.labels[i]), te, test.labels.subarray(0, N_TEST), EMBED, 1);
  post({ type: 'eval', steps, knn, embeddings: te, dim: EMBED }, [te.buffer]);
}
