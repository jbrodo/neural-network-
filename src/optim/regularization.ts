/**
 * Quattro reti identiche allenate sugli stessi pochi punti rumorosi: una senza
 * regolarizzazione, una con weight decay, una con dropout, una con batch norm.
 */
import { Adam } from '../deep/core';
import { BatchMLP } from '../deep/batch';
import type { Dataset } from '../data/datasets';
import { createRng, type Rng } from '../util/random';

export type RegKind = 'none' | 'decay' | 'dropout' | 'batchnorm';

export const REG_KINDS: { kind: RegKind; label: string; color: string; text: string }[] = [
  { kind: 'none', label: 'Nessuna', color: '#7f7f7f', text: 'Rete grande, pochi dati: impara a memoria anche il rumore.' },
  { kind: 'decay', label: 'Weight decay', color: '#4e79a7', text: 'A ogni passo i pesi vengono ristretti un poco: restano solo quelli che servono davvero.' },
  { kind: 'dropout', label: 'Dropout', color: '#f28e2c', text: 'A ogni passo spegne a caso dei neuroni: la rete non può affidarsi a pochi neuroni specializzati.' },
  { kind: 'batchnorm', label: 'Batch norm', color: '#59a14f', text: 'Normalizza ogni neurone sul batch: allenamento più stabile e un po’ di rumore che regolarizza.' },
];

export interface RegSettings {
  hidden: number;
  learningRate: number;
  batchSize: number;
  weightDecay: number;
  dropout: number;
}

export interface Metrics {
  trainLoss: number;
  testLoss: number;
  trainAcc: number;
  testAcc: number;
}

export class RegModel {
  readonly net: BatchMLP;
  private readonly opt: Adam;
  private readonly rng: Rng;

  constructor(
    readonly kind: RegKind,
    private readonly s: RegSettings,
    seed: number,
  ) {
    this.rng = createRng(seed + 17);
    // Stesso seme per tutte: partono dagli stessi pesi.
    this.net = new BatchMLP([2, s.hidden, s.hidden, 1], { dropout: kind === 'dropout' ? s.dropout : 0, batchNorm: kind === 'batchnorm' }, createRng(seed));
    this.opt = new Adam(this.net.params());
  }

  step(data: Dataset): void {
    const B = Math.min(this.s.batchSize, data.n);
    const X = new Float32Array(B * 2);
    const y = new Float32Array(B);
    for (let b = 0; b < B; b++) {
      const i = Math.floor(this.rng() * data.n);
      X[2 * b] = data.x[2 * i];
      X[2 * b + 1] = data.x[2 * i + 1];
      y[b] = data.y[i];
    }
    const out = this.net.forward(X, B, true);
    this.net.backward(out.map((z, b) => 1 / (1 + Math.exp(-z)) - y[b]));
    this.opt.step(this.s.learningRate, B, Infinity, this.kind === 'decay' ? this.s.weightDecay : 0);
  }

  /** Probabilità della classe blu su n punti (modalità di valutazione: niente dropout, medie accumulate). */
  predict(X: Float32Array, n: number): Float32Array {
    return this.net.forward(X, n, false).map((z) => 1 / (1 + Math.exp(-z)));
  }

  evaluate(train: Dataset, test: Dataset): Metrics {
    const m = (d: Dataset) => {
      const p = this.predict(d.x, d.n);
      let loss = 0;
      let ok = 0;
      for (let i = 0; i < d.n; i++) {
        const q = Math.min(Math.max(p[i], 1e-7), 1 - 1e-7);
        loss -= d.y[i] === 1 ? Math.log(q) : Math.log(1 - q);
        if ((p[i] > 0.5 ? 1 : 0) === d.y[i]) ok++;
      }
      return [loss / d.n, ok / d.n];
    };
    const [trainLoss, trainAcc] = m(train);
    const [testLoss, testAcc] = m(test);
    return { trainLoss, testLoss, trainAcc, testAcc };
  }
}
