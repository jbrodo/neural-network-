/// <reference lib="webworker" />
/**
 * Allenamento dell'autoencoder. È auto-supervisionato: l'obiettivo è l'immagine stessa,
 * le etichette (che cifra è) non vengono mai usate per allenare. Servono solo alla pagina
 * per colorare i punti dello spazio latente.
 */
import { Adam, sigmoidBCE } from '../deep/core';
import { Ema, Throughput, TrainLoop } from '../deep/loop';
import type { Dataset } from '../data/datasets';
import { createRng, shuffle, type Rng } from '../util/random';
import { loadMnist, toDataset } from '../mnist/data';
import { Autoencoder, LATENT } from './model';
import type { AeParams, FromAeWorker, ToAeWorker } from './protocol';

declare const self: DedicatedWorkerGlobalScope;

const PROGRESS_MS = 400;
const TEST_MS = 2500;
const TEST_COUNT = 2000;

let train: Dataset | null = null;
let test: Dataset | null = null;
let ae: Autoencoder | null = null;
let opt: Adam | null = null;
let params: AeParams = { learningRate: 0.001, batchSize: 32, noise: 0 };
let rng: Rng = createRng(1);
let order = new Uint32Array(0);
let cursor = 0;
let seen = 0;
let steps = 0;
let lastProgress = 0;
let lastTest = 0;
const emaLoss = new Ema();
const speed = new Throughput();
const probs = new Float32Array(784);
const dlogits = new Float32Array(784);
const noisy = new Float32Array(784);

const post = (msg: FromAeWorker, transfer: Transferable[] = []) => self.postMessage(msg, transfer);

const loop = new TrainLoop(step, () => {
  const now = performance.now();
  if (now - lastProgress > PROGRESS_MS) sendProgress();
  if (now - lastTest > TEST_MS) runTest();
});

self.onmessage = (e: MessageEvent<ToAeWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'init':
      loop.pause();
      void init(msg.baseUrl);
      break;
    case 'reset':
      rng = createRng(msg.config.seed);
      params = msg.params;
      ae = new Autoencoder(msg.config, rng);
      opt = new Adam(ae.params());
      order = Uint32Array.from({ length: train?.n ?? 0 }, (_, i) => i);
      shuffle(order, rng);
      cursor = seen = steps = 0;
      emaLoss.reset();
      post({ type: 'model', config: msg.config });
      sendProgress();
      runTest();
      break;
    case 'params':
      params = msg.params;
      break;
    case 'play':
      loop.play();
      break;
    case 'pause':
      loop.pause();
      sendProgress();
      runTest();
      break;
  }
};

async function init(baseUrl: string): Promise<void> {
  try {
    const data = await loadMnist(baseUrl);
    train = toDataset(data.train);
    test = toDataset(data.test);
    ae = null;
    post({ type: 'ready', trainCount: data.train.n, testImages: data.test.images.slice(), testLabels: data.test.labels.slice() });
  } catch (err) {
    post({ type: 'error', message: String(err) });
  }
}

function step(): void {
  if (!ae || !opt || !train) return;
  const B = params.batchSize;
  let loss = 0;
  for (let b = 0; b < B; b++) {
    if (cursor >= order.length) {
      shuffle(order, rng);
      cursor = 0;
    }
    const i = order[cursor++];
    const x = train.x.subarray(i * 784, (i + 1) * 784);
    let input = x;
    if (params.noise > 0) {
      for (let k = 0; k < 784; k++) noisy[k] = rng() < params.noise ? 0 : x[k];
      input = noisy;
    }
    // L'obiettivo è l'immagine originale, anche quando l'ingresso è rovinato.
    loss += sigmoidBCE(ae.decoder.forward(ae.encoder.forward(input)), x, probs, dlogits);
    ae.encoder.backward(ae.decoder.backward(dlogits));
  }
  opt.step(params.learningRate, B);
  seen += B;
  steps++;
  emaLoss.push(loss / B);
}

function sendProgress(): void {
  if (!ae || !train) return;
  lastProgress = performance.now();
  const weights = ae.snapshot();
  post(
    {
      type: 'progress',
      playing: loop.playing,
      steps,
      epoch: seen / train.n,
      trainLoss: emaLoss.value,
      samplesPerSec: loop.playing ? speed.rate(seen) : (speed.rate(seen), 0),
      weights,
    },
    weights.map((w) => w.buffer),
  );
}

function runTest(): void {
  if (!ae || !test || !train) return;
  lastTest = performance.now();
  const count = Math.min(TEST_COUNT, test.n);
  const codes = new Float32Array(count * LATENT);
  let loss = 0;
  for (let n = 0; n < count; n++) {
    const x = test.x.subarray(n * 784, (n + 1) * 784);
    const z = ae.encoder.forward(x);
    codes.set(z, n * LATENT);
    loss += sigmoidBCE(ae.decoder.forward(z), x, probs, null);
  }
  post({ type: 'test', epoch: seen / train.n, loss: loss / count, count, codes }, [codes.buffer]);
}
