/// <reference lib="webworker" />
/** Allenamento della rete convoluzionale in un thread separato, un esempio alla volta sulla CPU. */
import { Adam, snapshot, softmaxCrossEntropy } from '../deep/core';
import { Ema, Throughput, TrainLoop } from '../deep/loop';
import type { Sequential } from '../deep/layers';
import type { Dataset } from '../data/datasets';
import { createRng, shuffle, type Rng } from '../util/random';
import { loadMnist, toDataset } from '../mnist/data';
import { buildCnn } from './model';
import type { CnnParams, FromCnnWorker, ToCnnWorker } from './protocol';

declare const self: DedicatedWorkerGlobalScope;

const PROGRESS_MS = 300;
const TEST_MS = 4000;
/** La convoluzione sulla CPU è lenta: si valuta su una parte del test. */
const TEST_COUNT = 1000;

let train: Dataset | null = null;
let test: Dataset | null = null;
let net: Sequential | null = null;
let opt: Adam | null = null;
let params: CnnParams = { learningRate: 0.002, batchSize: 16 };
let rng: Rng = createRng(1);
let order = new Uint32Array(0);
let cursor = 0;
let seen = 0;
let steps = 0;
let lastProgress = 0;
let lastTest = 0;
const emaLoss = new Ema();
const emaAcc = new Ema();
const speed = new Throughput();
const probs = new Float32Array(10);
const dlogits = new Float32Array(10);

const post = (msg: FromCnnWorker, transfer: Transferable[] = []) => self.postMessage(msg, transfer);

const loop = new TrainLoop(step, () => {
  const now = performance.now();
  if (now - lastProgress > PROGRESS_MS) sendProgress();
  if (now - lastTest > TEST_MS) runTest();
});

self.onmessage = (e: MessageEvent<ToCnnWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'init':
      loop.pause();
      void init(msg.baseUrl);
      break;
    case 'reset': {
      rng = createRng(msg.config.seed);
      params = msg.params;
      net = buildCnn(msg.config, rng);
      opt = new Adam(net.params());
      order = Uint32Array.from({ length: train?.n ?? 0 }, (_, i) => i);
      shuffle(order, rng);
      cursor = seen = steps = 0;
      emaLoss.reset();
      emaAcc.reset();
      post({ type: 'model', config: msg.config });
      sendProgress();
      runTest();
      break;
    }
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
    net = null;
    post({ type: 'ready', trainCount: data.train.n, testImages: data.test.images.slice(), testLabels: data.test.labels.slice() });
  } catch (err) {
    post({ type: 'error', message: String(err) });
  }
}

/** Un batch: forward e backward su ogni esempio (i gradienti si sommano), poi un passo di Adam. */
function step(): void {
  if (!net || !opt || !train) return;
  let loss = 0;
  let correct = 0;
  const B = params.batchSize;
  for (let b = 0; b < B; b++) {
    if (cursor >= order.length) {
      shuffle(order, rng);
      cursor = 0;
    }
    const i = order[cursor++];
    const y = train.y[i];
    loss += softmaxCrossEntropy(net.forward(train.x.subarray(i * 784, (i + 1) * 784)), y, probs, dlogits);
    if (argmax(probs) === y) correct++;
    net.backward(dlogits);
  }
  opt.step(params.learningRate, B);
  seen += B;
  steps++;
  emaLoss.push(loss / B);
  emaAcc.push(correct / B);
}

function argmax(v: ArrayLike<number>): number {
  let best = 0;
  for (let k = 1; k < v.length; k++) if (v[k] > v[best]) best = k;
  return best;
}

function sendProgress(): void {
  if (!net || !train) return;
  lastProgress = performance.now();
  const weights = snapshot(net.params());
  post(
    {
      type: 'progress',
      playing: loop.playing,
      steps,
      epoch: seen / train.n,
      trainLoss: emaLoss.value,
      trainAcc: emaAcc.value,
      samplesPerSec: loop.playing ? speed.rate(seen) : (speed.rate(seen), 0),
      weights,
    },
    weights.map((w) => w.buffer),
  );
}

function runTest(): void {
  if (!net || !test || !train) return;
  lastTest = performance.now();
  const count = Math.min(TEST_COUNT, test.n);
  const confusion = new Uint32Array(100);
  const predictions = new Uint8Array(count);
  let loss = 0;
  let correct = 0;
  for (let n = 0; n < count; n++) {
    const y = test.y[n];
    loss += softmaxCrossEntropy(net.forward(test.x.subarray(n * 784, (n + 1) * 784)), y, probs, null);
    const p = argmax(probs);
    if (p === y) correct++;
    confusion[y * 10 + p]++;
    predictions[n] = p;
  }
  post({ type: 'test', epoch: seen / train.n, loss: loss / count, accuracy: correct / count, count, confusion, predictions }, [
    confusion.buffer,
    predictions.buffer,
  ]);
}
