/// <reference lib="webworker" />
/**
 * Allenamento su MNIST in un thread separato. Usa la stessa rete scritta da zero
 * della parte 2D: cambiano solo le dimensioni (784 ingressi, 10 uscite con softmax).
 */
import { MLP } from '../nn/mlp';
import { Trainer } from '../nn/trainer';
import type { Dataset } from '../data/datasets';
import { createRng } from '../util/random';
import { loadMnist, toDataset } from './data';
import type { FromMnistWorker, MnistParams, ToMnistWorker } from './protocol';

declare const self: DedicatedWorkerGlobalScope;

const PROGRESS_MS = 200;
const TEST_MS = 2500;
const BUDGET_MS = 30;

let train: Dataset | null = null;
let test: Dataset | null = null;
let model: MLP | null = null;
let trainer: Trainer | null = null;
let params: MnistParams | null = null;
let playing = false;
let emaLoss = NaN;
let emaAcc = NaN;
let lastProgress = 0;
let lastTest = 0;

const post = (msg: FromMnistWorker, transfer: Transferable[] = []) => self.postMessage(msg, transfer);

self.onmessage = async (e: MessageEvent<ToMnistWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'init':
      try {
        const data = await loadMnist(msg.baseUrl);
        train = toDataset(data.train);
        test = toDataset(data.test);
        post({ type: 'ready', trainCount: data.train.n, testImages: data.test.images.slice(), testLabels: data.test.labels.slice() });
      } catch (err) {
        post({ type: 'error', message: String(err) });
      }
      break;
    case 'reset': {
      if (!train) return;
      const rng = createRng(msg.config.seed);
      params = msg.params;
      model = new MLP([784, ...msg.config.hidden, 10], msg.config.activation, rng);
      trainer = new Trainer(model, train, params, rng);
      emaLoss = emaAcc = NaN;
      post({ type: 'model', sizes: model.sizes, activation: msg.config.activation });
      sendProgress();
      runTest();
      break;
    }
    case 'params':
      params = msg.params;
      trainer?.setParams(params);
      break;
    case 'play':
      if (!playing) {
        playing = true;
        loop();
      }
      break;
    case 'pause':
      playing = false;
      sendProgress();
      runTest();
      break;
  }
};

function loop(): void {
  if (!playing || !trainer) return;
  const t0 = performance.now();
  while (performance.now() - t0 < BUDGET_MS) {
    const loss = trainer.step();
    const acc = trainer.lastBatchAccuracy;
    emaLoss = Number.isNaN(emaLoss) ? loss : 0.97 * emaLoss + 0.03 * loss;
    emaAcc = Number.isNaN(emaAcc) ? acc : 0.97 * emaAcc + 0.03 * acc;
  }
  const now = performance.now();
  if (now - lastProgress > PROGRESS_MS) sendProgress();
  if (now - lastTest > TEST_MS) runTest();
  setTimeout(loop, 0);
}

function sendProgress(): void {
  if (!model || !trainer) return;
  lastProgress = performance.now();
  const weights = model.layers.map((l) => ({ W: l.W.slice(), b: l.b.slice() }));
  post(
    {
      type: 'progress',
      playing,
      steps: trainer.steps,
      epoch: trainer.epoch,
      trainLoss: emaLoss,
      trainAcc: emaAcc,
      weights,
    },
    weights.flatMap((w) => [w.W.buffer, w.b.buffer]),
  );
}

/** Valuta l'intero set di test: perdita, accuratezza, matrice di confusione e previsioni. */
function runTest(): void {
  if (!model || !trainer || !test) return;
  lastTest = performance.now();
  const cache = model.createCache();
  const confusion = new Uint32Array(100);
  const predictions = new Uint8Array(test.n);
  let loss = 0;
  let correct = 0;
  for (let n = 0; n < test.n; n++) {
    const out = model.output(test.x.subarray(n * 784, (n + 1) * 784), cache);
    const y = test.y[n];
    const p = model.classify(out);
    loss += model.lossOf(out, y);
    if (p === y) correct++;
    confusion[y * 10 + p]++;
    predictions[n] = p;
  }
  post(
    { type: 'test', epoch: trainer.epoch, loss: loss / test.n, accuracy: correct / test.n, confusion, predictions },
    [confusion.buffer, predictions.buffer],
  );
}
