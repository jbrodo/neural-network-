/**
 * Strumenti per valutare un modello in modo onesto: sottoinsiemi del dataset,
 * suddivisione in k parti (k-fold) e arresto anticipato (early stopping).
 */
import type { Dataset } from '../data/datasets';
import { shuffle, type Rng } from '../util/random';

/** Prende gli esempi con gli indici dati. */
export function subset(data: Dataset, idx: ArrayLike<number>): Dataset {
  const n = idx.length;
  const x = new Float32Array(n * data.dim);
  const y = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    const i = idx[k];
    for (let d = 0; d < data.dim; d++) x[k * data.dim + d] = data.x[i * data.dim + d];
    y[k] = data.y[i];
  }
  return { n, dim: data.dim, x, y };
}

/** Assegna ogni esempio a una delle k parti (fold), di dimensioni il più possibile uguali. */
export function foldOf(n: number, k: number, rng: Rng): number[] {
  const order = Array.from({ length: n }, (_, i) => i);
  shuffle(order, rng);
  const fold = new Array<number>(n);
  order.forEach((i, pos) => (fold[i] = pos % k));
  return fold;
}

/** Per la parte `f`: indici di addestramento (tutte le altre parti) e di validazione (la parte f). */
export function foldSplit(fold: number[], f: number): { train: number[]; val: number[] } {
  const train: number[] = [];
  const val: number[] = [];
  fold.forEach((g, i) => (g === f ? val : train).push(i));
  return { train, val };
}

export function meanStd(v: number[]): { mean: number; std: number } {
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  const varc = v.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, v.length - 1);
  return { mean, std: Math.sqrt(varc) };
}

/** Ricorda il passo con la perdita di validazione più bassa e dice quando smettere. */
export class EarlyStopper {
  best = Infinity;
  bestStep = -1;
  /** Valutazioni consecutive senza miglioramenti. */
  waited = 0;

  constructor(public patience: number, private readonly minDelta = 1e-4) {}

  /** Restituisce true se questo è il nuovo migliore. */
  update(step: number, valLoss: number): boolean {
    if (valLoss < this.best - this.minDelta) {
      this.best = valLoss;
      this.bestStep = step;
      this.waited = 0;
      return true;
    }
    this.waited++;
    return false;
  }

  get shouldStop(): boolean {
    return this.waited >= this.patience;
  }
}
