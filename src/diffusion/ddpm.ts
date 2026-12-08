/**
 * Un modello di diffusione (DDPM, Ho e colleghi, 2020) su punti del piano.
 * In avanti si aggiunge rumore gaussiano un poco alla volta, in T passi, finché dei dati resta solo rumore.
 * Una rete impara a riconoscere il rumore aggiunto; all'indietro, partendo da rumore puro,
 * si toglie un poco di rumore stimato a ogni passo fino a ottenere punti che sembrano dati veri.
 */
import { Adam, param, type Param } from '../deep/core';
import { linear, linearBack } from '../deep/ops';
import { gaussian, type Rng } from '../util/random';

export interface Schedule {
  T: number;
  beta: Float32Array;
  alpha: Float32Array;
  /** ᾱ_t = α_1 · … · α_t: quanta parte del dato originale resta al passo t. */
  alphaBar: Float32Array;
}

/** Varianze β_t crescenti in modo lineare; indici da 1 a T (l'indice 0 è "nessun rumore"). */
export function makeSchedule(T: number, beta1 = 1e-3, betaT = 0.2 * (50 / T)): Schedule {
  const beta = new Float32Array(T + 1);
  const alpha = new Float32Array(T + 1);
  const alphaBar = new Float32Array(T + 1);
  alphaBar[0] = 1;
  alpha[0] = 1;
  for (let t = 1; t <= T; t++) {
    beta[t] = beta1 + ((betaT - beta1) * (t - 1)) / Math.max(1, T - 1);
    alpha[t] = 1 - beta[t];
    alphaBar[t] = alphaBar[t - 1] * alpha[t];
  }
  return { T, beta, alpha, alphaBar };
}

/** x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε: il rumore a un passo qualsiasi si ottiene in un colpo solo. */
export function noisy(x0: [number, number], eps: [number, number], s: Schedule, t: number): [number, number] {
  const a = Math.sqrt(s.alphaBar[t]);
  const b = Math.sqrt(1 - s.alphaBar[t]);
  return [a * x0[0] + b * eps[0], a * x0[1] + b * eps[1]];
}

export const TIME_FEATURES = 8;

/** Il passo t diventato numeri che la rete capisce: seni e coseni a frequenze diverse. */
export function timeEmbedding(t: number, T: number, out: Float32Array, offset: number): void {
  const u = t / T;
  for (let k = 0; k < TIME_FEATURES / 2; k++) {
    const f = 2 ** k * Math.PI;
    out[offset + 2 * k] = Math.sin(f * u);
    out[offset + 2 * k + 1] = Math.cos(f * u);
  }
}

const IN = 2 + TIME_FEATURES;

/** MLP a batch: [x, y, tempo] → ReLU → … → stima del rumore (2 numeri). */
export class NoiseNet {
  readonly W: Param[] = [];
  readonly b: Param[] = [];
  readonly sizes: number[];
  private acts: Float32Array[] = [];
  private pre: Float32Array[] = [];
  private n = 0;

  constructor(hidden: number, layers: number, rng: Rng) {
    this.sizes = [IN, ...Array(layers).fill(hidden), 2];
    for (let l = 0; l + 1 < this.sizes.length; l++) {
      const [a, b] = [this.sizes[l], this.sizes[l + 1]];
      this.W.push(param('W', a * b, rng, Math.sqrt((l + 2 < this.sizes.length ? 2 : 1) / a)));
      this.b.push(param('b', b, null, 0));
    }
  }

  params(): Param[] {
    return this.W.flatMap((w, l) => [w, this.b[l]]);
  }

  /** X: n × (2 + TIME_FEATURES). */
  forward(X: Float32Array, n: number): Float32Array {
    this.n = n;
    this.acts = [X];
    this.pre = [];
    let h = X;
    for (let l = 0; l + 1 < this.sizes.length; l++) {
      const [a, b] = [this.sizes[l], this.sizes[l + 1]];
      const z = new Float32Array(n * b);
      linear(h, n, a, this.W[l].w, this.b[l].w, b, z);
      this.pre.push(z);
      if (l + 2 < this.sizes.length) {
        h = z.map((v) => (v > 0 ? v : 0));
        this.acts.push(h);
      } else h = z;
    }
    return h;
  }

  backward(dOut: Float32Array): void {
    let d = dOut;
    for (let l = this.sizes.length - 2; l >= 0; l--) {
      const [a, b] = [this.sizes[l], this.sizes[l + 1]];
      const dX = new Float32Array(this.n * a);
      linearBack(this.acts[l], this.n, a, this.W[l].w, b, d, dX, this.W[l].g, this.b[l].g);
      if (l > 0) {
        const z = this.pre[l - 1];
        for (let i = 0; i < dX.length; i++) if (z[i] <= 0) dX[i] = 0;
      }
      d = dX;
    }
  }
}

export class Diffusion {
  readonly net: NoiseNet;
  private readonly opt: Adam;
  steps = 0;
  loss = NaN;

  constructor(
    readonly s: Schedule,
    hidden: number,
    private readonly rng: Rng,
  ) {
    this.net = new NoiseNet(hidden, 3, rng);
    this.opt = new Adam(this.net.params());
  }

  /** Un passo: per ogni esempio un t a caso e un rumore a caso; la rete deve indovinare il rumore (errore quadratico). */
  train(sample: () => [number, number], batch: number, lr: number): number {
    const X = new Float32Array(batch * IN);
    const E = new Float32Array(batch * 2);
    for (let i = 0; i < batch; i++) {
      const t = 1 + Math.floor(this.rng() * this.s.T);
      const eps: [number, number] = [gaussian(this.rng), gaussian(this.rng)];
      const xt = noisy(sample(), eps, this.s, t);
      X[i * IN] = xt[0];
      X[i * IN + 1] = xt[1];
      timeEmbedding(t, this.s.T, X, i * IN + 2);
      E[2 * i] = eps[0];
      E[2 * i + 1] = eps[1];
    }
    const out = this.net.forward(X, batch);
    const d = new Float32Array(batch * 2);
    let L = 0;
    for (let k = 0; k < d.length; k++) {
      d[k] = out[k] - E[k];
      L += d[k] * d[k];
    }
    // derivata di ½·Σ(out − ε)²; Adam divide per il batch
    this.net.backward(d);
    this.opt.step(lr, batch, 5);
    this.steps++;
    this.loss = L / batch / 2;
    return this.loss;
  }

  /** Rumore stimato per n punti (P: n × 2) al passo t. */
  predictNoise(P: Float32Array, n: number, t: number): Float32Array {
    const X = new Float32Array(n * IN);
    for (let i = 0; i < n; i++) {
      X[i * IN] = P[2 * i];
      X[i * IN + 1] = P[2 * i + 1];
      timeEmbedding(t, this.s.T, X, i * IN + 2);
    }
    return this.net.forward(X, n).slice();
  }

  /** Un passo all'indietro, da t a t − 1, su tutti i punti (modificati sul posto). */
  reverseStep(P: Float32Array, n: number, t: number, rng: Rng): void {
    const eps = this.predictNoise(P, n, t);
    const { alpha, alphaBar, beta } = this.s;
    const c = beta[t] / Math.sqrt(1 - alphaBar[t]);
    const sigma = t > 1 ? Math.sqrt(beta[t]) : 0;
    for (let k = 0; k < 2 * n; k++) P[k] = (P[k] - c * eps[k]) / Math.sqrt(alpha[t]) + sigma * gaussian(rng);
  }
}
