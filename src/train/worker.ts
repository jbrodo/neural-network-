/// <reference lib="webworker" />
/**
 * L'allenamento gira qui, in un thread separato, così la pagina resta fluida.
 * Circa 30 volte al secondo esegue alcuni passi e invia un'istantanea della rete.
 */
import { MLP } from '../nn/mlp';
import { Trainer, evaluate } from '../nn/trainer';
import { DOMAIN, generate, split, type Dataset } from '../data/datasets';
import { createRng } from '../util/random';
import { GRID_SIZE, type FromWorker, type LiveParams, type SnapshotMessage, type ToWorker } from './protocol';

declare const self: DedicatedWorkerGlobalScope;

const FRAME_MS = 1000 / 30;

let model: MLP | null = null;
let trainer: Trainer | null = null;
let test: Dataset | null = null;
let live: LiveParams | null = null;
let playing = false;
let timer: ReturnType<typeof setTimeout> | null = null;

function post(msg: FromWorker, transfer: Transferable[] = []): void {
  self.postMessage(msg, transfer);
}

self.onmessage = (e: MessageEvent<ToWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'reset': {
      const { config } = msg;
      const rng = createRng(config.seed);
      const all = generate(config.dataset, config.nPoints, config.noise, rng);
      const parts = split(all, config.trainRatio);
      test = parts.test;
      live = msg.params;
      model = new MLP([2, ...config.hidden, 1], config.activation, rng);
      trainer = new Trainer(model, parts.train, live, rng);
      post({ type: 'data', train: parts.train, test: parts.test, sizes: model.sizes, activation: config.activation });
      sendSnapshot();
      break;
    }
    case 'params':
      live = msg.params;
      trainer?.setParams(live);
      break;
    case 'play':
      if (!playing) {
        playing = true;
        loop();
      }
      break;
    case 'pause':
      playing = false;
      if (timer) clearTimeout(timer);
      sendSnapshot();
      break;
    case 'setWeights':
      model?.layers.forEach((layer, l) => {
        layer.W.set(msg.weights[l].W);
        layer.b.set(msg.weights[l].b);
      });
      if (trainer) {
        trainer.samplesSeen += 1;
        trainer.steps += 1;
      }
      sendSnapshot();
      break;
    case 'step':
      playing = false;
      if (timer) clearTimeout(timer);
      trainer?.runEpoch();
      sendSnapshot();
      break;
  }
};

function loop(): void {
  if (!playing || !trainer || !live) return;
  const t0 = performance.now();
  for (let s = 0; s < live.stepsPerFrame; s++) trainer.step();
  sendSnapshot();
  const elapsed = performance.now() - t0;
  timer = setTimeout(loop, Math.max(0, FRAME_MS - elapsed));
}

function sendSnapshot(): void {
  if (!model || !trainer || !test) return;
  const grid = computeGrid(model);
  const msg: SnapshotMessage = {
    type: 'snapshot',
    playing,
    epoch: trainer.epoch,
    steps: trainer.steps,
    train: evaluate(model, trainer.data),
    test: evaluate(model, test),
    weights: model.layers.map((l) => ({ W: l.W.slice(), b: l.b.slice() })),
    gridSize: GRID_SIZE,
    grid,
  };
  post(msg, [grid.buffer, ...msg.weights.flatMap((w) => [w.W.buffer, w.b.buffer])]);
}

/** Valuta la rete su ogni punto della griglia e salva l'uscita di ogni neurone. */
function computeGrid(net: MLP): Float32Array {
  const G = GRID_SIZE;
  const cells = G * G;
  const grid = new Float32Array(net.neuronCount * cells);
  const cache = net.createCache();
  const x = new Float32Array(2);
  for (let r = 0; r < G; r++) {
    x[1] = DOMAIN - (2 * DOMAIN * (r + 0.5)) / G;
    for (let c = 0; c < G; c++) {
      x[0] = -DOMAIN + (2 * DOMAIN * (c + 0.5)) / G;
      net.forward(x, cache);
      let k = 0;
      for (let l = 1; l < cache.a.length; l++) {
        const a = cache.a[l];
        for (let j = 0; j < a.length; j++, k++) grid[k * cells + r * G + c] = a[j];
      }
    }
  }
  return grid;
}
