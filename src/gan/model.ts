/**
 * Una GAN in due dimensioni. Il generatore G trasforma rumore casuale z (2 numeri) in un punto del piano;
 * il discriminatore D guarda un punto e dice quanto gli sembra «vero» (preso dai dati) invece che «falso»
 * (prodotto da G). Si allenano a turno, uno contro l'altro: D impara a distinguere, G impara a ingannare D.
 */
import { createRng, gaussian, type Rng } from '../util/random';
import { Adam, zeroGrad } from '../deep/core';
import { StackBuilder, type Sequential } from '../deep/layers';

export type TargetName = 'otto' | 'anello' | 'spirale' | 'lune';

export const TARGETS: Record<TargetName, { label: string; sample: (rng: Rng) => [number, number] }> = {
  otto: {
    label: 'Otto nuvole',
    sample: (rng) => {
      const k = Math.floor(rng() * 8);
      const a = (k / 8) * Math.PI * 2;
      return [1.5 * Math.cos(a) + 0.08 * gaussian(rng), 1.5 * Math.sin(a) + 0.08 * gaussian(rng)];
    },
  },
  anello: {
    label: 'Anello',
    sample: (rng) => {
      const a = rng() * Math.PI * 2;
      const r = 1.4 + 0.08 * gaussian(rng);
      return [r * Math.cos(a), r * Math.sin(a)];
    },
  },
  spirale: {
    label: 'Spirale',
    sample: (rng) => {
      const t = Math.sqrt(rng()) * 3 * Math.PI;
      const r = 0.15 + t / (3 * Math.PI) * 1.7;
      return [r * Math.cos(t) + 0.05 * gaussian(rng), r * Math.sin(t) + 0.05 * gaussian(rng)];
    },
  },
  lune: {
    label: 'Due lune',
    sample: (rng) => {
      const a = rng() * Math.PI;
      const up = rng() < 0.5;
      const x = up ? Math.cos(a) - 0.5 : 0.5 - Math.cos(a);
      const y = up ? Math.sin(a) - 0.25 : 0.25 - Math.sin(a);
      return [1.3 * x + 0.06 * gaussian(rng), 1.3 * y + 0.06 * gaussian(rng)];
    },
  },
};

export interface GanParams {
  lrG: number;
  lrD: number;
  batch: number;
  /** Passi del discriminatore per ogni passo del generatore. */
  dSteps: number;
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

export class Gan {
  readonly G: Sequential;
  readonly D: Sequential;
  private readonly optG: Adam;
  private readonly optD: Adam;
  readonly rng: Rng;
  steps = 0;
  lossD = NaN;
  lossG = NaN;
  /** Media di D sui punti veri e su quelli falsi nell'ultimo passo. */
  dReal = NaN;
  dFake = NaN;
  private readonly one = new Float32Array(1);
  private readonly z = new Float32Array(2);

  constructor(
    readonly target: TargetName,
    hidden: number,
    seed: number,
  ) {
    this.rng = createRng(seed);
    this.G = new StackBuilder([2, 1, 1], this.rng).dense(hidden).act('relu').dense(hidden).act('relu').dense(2, 1).build();
    this.D = new StackBuilder([2, 1, 1], this.rng).dense(hidden).act('tanh').dense(hidden).act('tanh').dense(1, 1).build();
    // β₁ = 0,5: con le GAN un momento più corto rende l'allenamento più stabile.
    this.optG = new Adam(this.G.params(), 0.5);
    this.optD = new Adam(this.D.params(), 0.5);
  }

  /** Un punto falso: il generatore applicato a rumore gaussiano (o a uno z dato). */
  generate(z?: ArrayLike<number>): Float32Array {
    if (z) this.z.set(z);
    else {
      this.z[0] = gaussian(this.rng);
      this.z[1] = gaussian(this.rng);
    }
    return this.G.forward(this.z);
  }

  /** Probabilità che D assegna a "vero" per il punto (x, y). */
  judge(x: number, y: number): number {
    return sigmoid(this.D.forward(Float32Array.of(x, y))[0]);
  }

  /** Direzione in cui G vorrebbe spostare un punto falso per ingannare meglio D (−∂perdita/∂x). */
  push(p: Float32Array): [number, number] {
    const logit = this.D.forward(Float32Array.from(p))[0];
    this.one[0] = sigmoid(logit) - 1;
    const dx = this.D.backward(this.one);
    zeroGrad(this.D.params());
    return [-dx[0], -dx[1]];
  }

  step(p: GanParams): void {
    const T = TARGETS[this.target];
    // 1. Discriminatore: punti veri → 1, punti del generatore → 0.
    for (let s = 0; s < p.dSteps; s++) {
      let loss = 0;
      let real = 0;
      let fake = 0;
      for (let b = 0; b < p.batch; b++) {
        const x = Float32Array.from(T.sample(this.rng));
        const q = sigmoid(this.D.forward(x)[0]);
        loss -= Math.log(Math.max(q, 1e-7));
        real += q;
        this.one[0] = q - 1;
        this.D.backward(this.one);
        const f = Float32Array.from(this.generate());
        const r = sigmoid(this.D.forward(f)[0]);
        loss -= Math.log(Math.max(1 - r, 1e-7));
        fake += r;
        this.one[0] = r;
        this.D.backward(this.one);
      }
      this.optD.step(p.lrD, 2 * p.batch);
      this.lossD = loss / (2 * p.batch);
      this.dReal = real / p.batch;
      this.dFake = fake / p.batch;
    }
    // 2. Generatore: vuole che D dica "vero" sui suoi punti. Il gradiente attraversa D (che resta fermo) e arriva a G.
    let loss = 0;
    for (let b = 0; b < p.batch; b++) {
      const f = this.generate();
      const r = sigmoid(this.D.forward(f)[0]);
      loss -= Math.log(Math.max(r, 1e-7));
      this.one[0] = r - 1;
      this.G.backward(this.D.backward(this.one));
    }
    zeroGrad(this.D.params());
    this.optG.step(p.lrG, p.batch);
    this.lossG = loss / p.batch;
    this.steps++;
  }
}
