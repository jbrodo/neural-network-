import type { Rng } from '../util/random';
import { StackBuilder, type ActivationKind, type Sequential } from '../deep/layers';
import { load, snapshot, type Param } from '../deep/core';

export interface AeConfig {
  /** Neuroni dei due strati nascosti, uguali (a specchio) in codificatore e decodificatore. */
  hidden1: number;
  hidden2: number;
  activation: ActivationKind;
  seed: number;
}

export const LATENT = 2;

/**
 * Autoencoder: il codificatore comprime l'immagine (784 numeri) in un codice di 2 numeri,
 * il decodificatore prova a ricostruire l'immagine dal solo codice.
 * L'ultimo strato del decodificatore dà dei logit: la sigmoide li porta in [0, 1].
 */
export class Autoencoder {
  readonly encoder: Sequential;
  readonly decoder: Sequential;

  constructor(readonly cfg: AeConfig, rng: Rng) {
    const { hidden1: h1, hidden2: h2, activation: act } = cfg;
    this.encoder = new StackBuilder([784, 1, 1], rng).dense(h1).act(act).dense(h2).act(act).dense(LATENT, 1).build();
    this.decoder = new StackBuilder([LATENT, 1, 1], rng).dense(h2).act(act).dense(h1).act(act).dense(784, 1).build();
  }

  params(): Param[] {
    return [...this.encoder.params(), ...this.decoder.params()];
  }
  snapshot(): Float32Array[] {
    return snapshot(this.params());
  }
  load(w: Float32Array[]): void {
    load(this.params(), w);
  }

  encode(x: Float32Array): Float32Array {
    return this.encoder.forward(x);
  }

  /** Immagine (valori 0–1) generata dal codice z. */
  decode(z: ArrayLike<number>, out: Float32Array): Float32Array {
    const logits = this.decoder.forward(Float32Array.from(z));
    for (let k = 0; k < 784; k++) out[k] = 1 / (1 + Math.exp(-logits[k]));
    return out;
  }
}
