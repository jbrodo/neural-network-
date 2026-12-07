import type { MLP } from './mlp';
import { createOptimizer, type Optimizer, type OptimizerName } from './optimizer';
import type { Dataset } from '../data/datasets';
import { shuffle, type Rng } from '../util/random';

export interface TrainParams {
  learningRate: number;
  batchSize: number;
  optimizer: OptimizerName;
  l2: number;
}

export interface Metrics {
  loss: number;
  accuracy: number;
}

/**
 * Gestisce il ciclo di allenamento a mini-batch: mescola i dati a ogni epoca,
 * accumula i gradienti sul batch, ne fa la media e aggiorna i pesi.
 */
export class Trainer {
  private optimizer: Optimizer;
  private readonly grads;
  private readonly cache;
  private readonly deltas;
  private order: Uint32Array;
  private cursor = 0;
  /** Esempi visti dall'inizio, per calcolare le epoche. */
  samplesSeen = 0;
  steps = 0;
  /** Accuratezza sull'ultimo batch, prima dell'aggiornamento. */
  lastBatchAccuracy = 0;

  constructor(
    readonly model: MLP,
    readonly data: Dataset,
    public params: TrainParams,
    private readonly rng: Rng,
  ) {
    this.optimizer = createOptimizer(params.optimizer, model);
    this.grads = model.createGradients();
    this.cache = model.createCache();
    this.deltas = model.createDeltas();
    this.order = Uint32Array.from({ length: data.n }, (_, i) => i);
    shuffle(this.order, rng);
  }

  get epoch(): number {
    return this.samplesSeen / this.data.n;
  }

  setParams(params: TrainParams): void {
    if (params.optimizer !== this.optimizer.name) {
      this.optimizer = createOptimizer(params.optimizer, this.model);
    }
    this.params = params;
  }

  /** Riparte con un ottimizzatore nuovo (es. dopo aver cambiato i pesi dall'esterno). */
  resetOptimizer(): void {
    this.optimizer = createOptimizer(this.params.optimizer, this.model);
  }

  /** Un passo di discesa del gradiente su un mini-batch. Restituisce la perdita media del batch. */
  step(): number {
    const { model, data, grads } = this;
    const batch = Math.max(1, Math.min(this.params.batchSize, data.n));
    for (const g of grads.W) g.fill(0);
    for (const g of grads.b) g.fill(0);

    let loss = 0;
    let correct = 0;
    const x = new Float32Array(data.dim);
    for (let s = 0; s < batch; s++) {
      if (this.cursor >= data.n) {
        this.cursor = 0;
        shuffle(this.order, this.rng);
      }
      const idx = this.order[this.cursor++];
      for (let d = 0; d < data.dim; d++) x[d] = data.x[idx * data.dim + d];
      const y = data.y[idx];
      const out = model.output(x, this.cache);
      loss += model.lossOf(out, y);
      if (model.classify(out) === y) correct++;
      model.backward(this.cache, y, grads, this.deltas);
    }

    const inv = 1 / batch;
    for (const g of grads.W) for (let k = 0; k < g.length; k++) g[k] *= inv;
    for (const g of grads.b) for (let k = 0; k < g.length; k++) g[k] *= inv;
    this.optimizer.apply(model, grads, { learningRate: this.params.learningRate, l2: this.params.l2 });

    this.lastBatchAccuracy = correct / batch;
    this.samplesSeen += batch;
    this.steps++;
    return loss * inv;
  }

  /** Esegue passi fino a completare un'epoca intera. */
  runEpoch(): void {
    const target = Math.floor(this.epoch) + 1;
    while (this.epoch < target) this.step();
  }
}

/** Perdita media e accuratezza del modello su un dataset. */
export function evaluate(model: MLP, data: Dataset): Metrics {
  if (data.n === 0) return { loss: 0, accuracy: 0 };
  const cache = model.createCache();
  const x = new Float32Array(data.dim);
  let loss = 0;
  let correct = 0;
  for (let n = 0; n < data.n; n++) {
    for (let d = 0; d < data.dim; d++) x[d] = data.x[n * data.dim + d];
    const out = model.output(x, cache);
    loss += model.lossOf(out, data.y[n]);
    if (model.classify(out) === data.y[n]) correct++;
  }
  return { loss: loss / data.n, accuracy: correct / data.n };
}
