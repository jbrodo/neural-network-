import { MLP, binaryCrossEntropy, type ForwardCache, type Gradients } from './mlp';
import type { ActivationName } from './activations';
import { createRng } from '../util/random';

/** Una fase dell'animazione passo per passo. `layer` è l'indice dello strato (1 = primo nascosto). */
export type Phase =
  | { kind: 'forward'; layer: number }
  | { kind: 'loss' }
  | { kind: 'backward'; layer: number }
  | { kind: 'update' };

export interface WeightSet {
  W: Float32Array;
  b: Float32Array;
}

/**
 * Calcola in anticipo tutto ciò che succede a un singolo esempio:
 * forward strato per strato, perdita, backpropagation e aggiornamento SGD.
 * La vista poi mostra una fase alla volta.
 */
export class StepThrough {
  readonly model: MLP;
  readonly cache: ForwardCache;
  readonly deltas: Float32Array[];
  readonly grads: Gradients;
  readonly phases: Phase[];
  readonly prediction: number;
  readonly loss: number;
  /** Pesi dopo l'aggiornamento w ← w − η·g. */
  readonly updated: WeightSet[];
  /** Perdita sullo stesso esempio dopo l'aggiornamento. */
  readonly lossAfter: number;

  constructor(
    readonly sizes: number[],
    readonly activation: ActivationName,
    weights: WeightSet[],
    readonly x: [number, number],
    readonly y: number,
    readonly learningRate: number,
  ) {
    this.model = new MLP(sizes, activation, createRng(0));
    this.model.layers.forEach((layer, l) => {
      layer.W.set(weights[l].W);
      layer.b.set(weights[l].b);
    });
    this.cache = this.model.forward(x);
    this.prediction = this.cache.a[this.cache.a.length - 1][0];
    this.loss = binaryCrossEntropy(this.prediction, y);
    this.grads = this.model.createGradients();
    this.deltas = this.model.createDeltas();
    this.model.backward(this.cache, y, this.grads, this.deltas);
    this.updated = this.model.layers.map((layer, l) => ({
      W: layer.W.map((w, k) => w - learningRate * this.grads.W[l][k]),
      b: layer.b.map((b, k) => b - learningRate * this.grads.b[l][k]),
    }));

    const after = new MLP(sizes, activation, createRng(0));
    after.layers.forEach((layer, l) => {
      layer.W.set(this.updated[l].W);
      layer.b.set(this.updated[l].b);
    });
    this.lossAfter = binaryCrossEntropy(after.predict(x), y);

    const L = sizes.length - 1;
    this.phases = [];
    for (let l = 1; l <= L; l++) this.phases.push({ kind: 'forward', layer: l });
    this.phases.push({ kind: 'loss' });
    for (let l = L; l >= 1; l--) this.phases.push({ kind: 'backward', layer: l });
    this.phases.push({ kind: 'update' });
  }

  /** Uscite a (dopo l'attivazione) dello strato l; l = 0 è l'ingresso. */
  activations(l: number): Float32Array {
    return this.cache.a[l];
  }

  /** Somme pesate z dello strato l ≥ 1. */
  preActivations(l: number): Float32Array {
    return this.cache.z[l];
  }

  /** Errori δ = ∂L/∂z dello strato l ≥ 1. */
  delta(l: number): Float32Array {
    return this.deltas[l - 1];
  }
}
