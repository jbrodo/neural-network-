/// <reference lib="webworker" />
/**
 * Allenamento su MNIST in un thread separato. Due motori con la stessa rete:
 * - CPU: la rete scritta da zero in src/nn, un esempio alla volta;
 * - GPU: gli shader WebGPU in src/gpu, migliaia di calcoli in parallelo.
 * Si può passare dall'uno all'altro durante l'allenamento: i pesi vengono copiati.
 */
import { MLP } from '../nn/mlp';
import { Trainer } from '../nn/trainer';
import type { Dataset } from '../data/datasets';
import { createRng } from '../util/random';
import { GpuTrainer, requestGpu } from '../gpu/engine';
import { loadMnist, toDataset } from './data';
import type { Engine, FromMnistWorker, MnistParams, ToMnistWorker, Weights } from './protocol';

declare const self: DedicatedWorkerGlobalScope;

const PROGRESS_MS = 200;
const TEST_MS = 2500;
const BUDGET_MS = 30;

let train: Dataset | null = null;
let test: Dataset | null = null;
let model: MLP | null = null;
let trainer: Trainer | null = null;
let params: MnistParams | null = null;
let device: GPUDevice | null = null;
let gpu: GpuTrainer | null = null;
let engine: Engine = 'cpu';
let playing = false;
let loopId = 0;
let emaLoss = NaN;
let emaAcc = NaN;
let lastProgress = 0;
let lastTest = 0;
let lastSamples = 0;

const post = (msg: FromMnistWorker, transfer: Transferable[] = []) => self.postMessage(msg, transfer);

/** Le operazioni sulla GPU sono asincrone: le mettiamo in fila per non sovrapporle. */
let gpuQueue: Promise<unknown> = Promise.resolve();
function serial<T>(fn: () => Promise<T>): Promise<T> {
  const p = gpuQueue.then(fn);
  gpuQueue = p.catch(() => undefined);
  return p;
}

const samplesSeen = () => (engine === 'gpu' && gpu ? gpu.samplesSeen : (trainer?.samplesSeen ?? 0));

self.onmessage = (e: MessageEvent<ToMnistWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'init':
      void init(msg.baseUrl);
      break;
    case 'reset':
      loopId++; // ferma il giro in corso: riparte dopo il reset
      void serial(() => reset(msg)).then(() => playing && startLoop());
      break;
    case 'params':
      params = msg.params;
      trainer?.setParams(params);
      break;
    case 'play':
      if (!playing) {
        playing = true;
        startLoop();
      }
      break;
    case 'pause':
      playing = false;
      loopId++;
      void serial(async () => {
        await sendProgress();
        await runTest();
      });
      break;
    case 'engine':
      loopId++;
      void serial(() => switchEngine(msg.engine));
      break;
  }
};

async function init(baseUrl: string): Promise<void> {
  try {
    const [data, g] = await Promise.all([loadMnist(baseUrl), requestGpu().catch((err) => ({ device: null, reason: String(err) }))]);
    train = toDataset(data.train);
    test = toDataset(data.test);
    if (g.device) {
      device = g.device;
      device.lost.then((info) => post({ type: 'gpu', available: false, info: `GPU persa: ${info.message}` }));
      post({ type: 'gpu', available: true, info: g.name });
    } else {
      post({ type: 'gpu', available: false, info: g.reason });
    }
    post({ type: 'ready', trainCount: data.train.n, testImages: data.test.images.slice(), testLabels: data.test.labels.slice() });
  } catch (err) {
    post({ type: 'error', message: String(err) });
  }
}

async function reset(msg: Extract<ToMnistWorker, { type: 'reset' }>): Promise<void> {
  if (!train || !test) return;
  const rng = createRng(msg.config.seed);
  params = msg.params;
  model = new MLP([784, ...msg.config.hidden, 10], msg.config.activation, rng);
  trainer = new Trainer(model, train, params, rng);
  emaLoss = emaAcc = NaN;
  lastSamples = 0;
  gpu?.destroy();
  gpu = null;
  if (device) {
    gpu = new GpuTrainer(device, model.sizes, msg.config.activation, train, test, createRng(msg.config.seed + 1));
    post({ type: 'gpuCheck', maxDiff: await checkGpu(gpu, model) });
    gpu.setWeights(model);
  }
  post({ type: 'model', sizes: model.sizes, activation: msg.config.activation });
  await sendProgress();
  await runTest();
}

/**
 * Verifica che gli shader calcolino la stessa cosa della CPU: un passo SGD sullo stesso batch
 * con entrambi i motori, poi confronto dei pesi. Non tocca il modello vero.
 */
async function checkGpu(g: GpuTrainer, m: MLP): Promise<number> {
  const lr = 0.1;
  const batch = 32;
  g.setWeights(m);
  const idx = g.nextBatch(batch);
  g.step({ learningRate: lr, l2: 0, optimizer: 'sgd', batchSize: batch });
  const gpuWeights = await g.readWeights();

  const ref = new MLP(m.sizes, m.hiddenActivation, createRng(0));
  ref.layers.forEach((layer, l) => {
    layer.W.set(m.layers[l].W);
    layer.b.set(m.layers[l].b);
  });
  const grads = ref.createGradients();
  const deltas = ref.createDeltas();
  const cache = ref.createCache();
  for (const i of idx) {
    ref.forward(train!.x.subarray(i * 784, (i + 1) * 784), cache);
    ref.backward(cache, train!.y[i], grads, deltas);
  }
  let maxDiff = 0;
  ref.layers.forEach((layer, l) => {
    for (let k = 0; k < layer.W.length; k++) {
      const cpu = layer.W[k] - (lr * grads.W[l][k]) / idx.length;
      maxDiff = Math.max(maxDiff, Math.abs(cpu - gpuWeights[l].W[k]));
    }
    for (let k = 0; k < layer.b.length; k++) {
      const cpu = layer.b[k] - (lr * grads.b[l][k]) / idx.length;
      maxDiff = Math.max(maxDiff, Math.abs(cpu - gpuWeights[l].b[k]));
    }
  });
  g.steps = 0;
  g.samplesSeen = 0;
  return maxDiff;
}

async function switchEngine(next: Engine): Promise<void> {
  if (next === 'gpu' && !device) return;
  if (!model || !trainer) {
    // Nessun modello ancora: basta ricordare la scelta, il reset preparerà entrambi i motori.
    engine = next;
    post({ type: 'engine', engine });
    return;
  }
  if (next === engine) {
    if (playing) startLoop();
    return;
  }
  if (next === 'gpu') {
    if (!gpu) return;
    gpu.setWeights(model);
    gpu.samplesSeen = trainer.samplesSeen;
    gpu.steps = trainer.steps;
  } else if (gpu) {
    const w = await gpu.readWeights();
    model.layers.forEach((layer, l) => {
      layer.W.set(w[l].W);
      layer.b.set(w[l].b);
    });
    trainer.samplesSeen = gpu.samplesSeen;
    trainer.steps = gpu.steps;
    trainer.resetOptimizer();
  }
  engine = next;
  lastSamples = samplesSeen();
  lastProgress = performance.now();
  post({ type: 'engine', engine });
  if (playing) startLoop();
}

function startLoop(): void {
  const id = ++loopId;
  lastSamples = samplesSeen();
  lastProgress = performance.now();
  void serial(async () => {
    while (playing && id === loopId) {
      if (engine === 'gpu' && gpu) await gpuTick();
      else cpuTick();
      const now = performance.now();
      if (now - lastProgress > PROGRESS_MS) await sendProgress();
      if (now - lastTest > TEST_MS) await runTest();
      // Lascia spazio ai messaggi (pausa, cambio di motore…)
      await new Promise((r) => setTimeout(r, 0));
    }
  });
}

function track(loss: number, acc: number): void {
  emaLoss = Number.isNaN(emaLoss) ? loss : 0.95 * emaLoss + 0.05 * loss;
  emaAcc = Number.isNaN(emaAcc) ? acc : 0.95 * emaAcc + 0.05 * acc;
}

function cpuTick(): void {
  if (!trainer) return;
  const t0 = performance.now();
  while (performance.now() - t0 < BUDGET_MS) {
    const loss = trainer.step();
    track(loss, trainer.lastBatchAccuracy);
  }
}

/** Passi accodati per ogni giro sulla GPU: si adatta per restare intorno ai 30 ms. */
let gpuStepsPerTick = 4;
async function gpuTick(): Promise<void> {
  if (!gpu || !params) return;
  const t0 = performance.now();
  for (let s = 0; s < gpuStepsPerTick; s++) gpu.step(params, s === gpuStepsPerTick - 1);
  const stats = await gpu.readStats();
  track(stats.loss, stats.accuracy);
  const dt = performance.now() - t0;
  if (dt < BUDGET_MS * 0.7) gpuStepsPerTick = Math.min(1024, gpuStepsPerTick * 2);
  else if (dt > BUDGET_MS * 2) gpuStepsPerTick = Math.max(1, Math.floor(gpuStepsPerTick / 2));
}

async function sendProgress(): Promise<void> {
  if (!model || !trainer) return;
  const now = performance.now();
  const seen = samplesSeen();
  const samplesPerSec = now > lastProgress ? ((seen - lastSamples) * 1000) / (now - lastProgress) : 0;
  lastProgress = now;
  lastSamples = seen;
  let weights: Weights[];
  if (engine === 'gpu' && gpu) {
    weights = await gpu.readWeights();
  } else {
    weights = model.layers.map((l) => ({ W: l.W.slice(), b: l.b.slice() }));
  }
  post(
    {
      type: 'progress',
      playing,
      steps: engine === 'gpu' && gpu ? gpu.steps : trainer.steps,
      epoch: seen / trainer.data.n,
      trainLoss: emaLoss,
      trainAcc: emaAcc,
      samplesPerSec: playing ? samplesPerSec : 0,
      engine,
      weights,
    },
    weights.flatMap((w) => [w.W.buffer, w.b.buffer]),
  );
}

/** Valuta l'intero set di test: perdita, accuratezza, matrice di confusione e previsioni. */
async function runTest(): Promise<void> {
  if (!model || !trainer || !test) return;
  lastTest = performance.now();
  const epoch = samplesSeen() / trainer.data.n;
  if (engine === 'gpu' && gpu) {
    const r = await gpu.evaluate();
    post({ type: 'test', epoch, ...r }, [r.confusion.buffer, r.predictions.buffer]);
    return;
  }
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
  post({ type: 'test', epoch, loss: loss / test.n, accuracy: correct / test.n, confusion, predictions }, [confusion.buffer, predictions.buffer]);
}
