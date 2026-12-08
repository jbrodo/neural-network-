/**
 * Rete densa che elabora un batch intero alla volta (righe = esempi): strati lineari con ReLU
 * in mezzo e uscita lineare. Più veloce della versione un esempio alla volta di layers.ts.
 */
import { param, type Param } from './core';
import { linear, linearBack } from './ops';
import type { Rng } from '../util/random';

export class DenseNet {
  readonly W: Param[] = [];
  readonly b: Param[] = [];
  private acts: Float32Array[] = [];
  private pre: Float32Array[] = [];
  private n = 0;

  constructor(
    readonly sizes: number[],
    rng: Rng,
  ) {
    for (let l = 0; l + 1 < sizes.length; l++) {
      const [a, b] = [sizes[l], sizes[l + 1]];
      this.W.push(param('W', a * b, rng, Math.sqrt((l + 2 < sizes.length ? 2 : 1) / a)));
      this.b.push(param('b', b, null, 0));
    }
  }

  params(): Param[] {
    return this.W.flatMap((w, l) => [w, this.b[l]]);
  }

  /** X: n × sizes[0]; restituisce n × ultimo. */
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

  /** Accumula i gradienti dei parametri (non calcola il gradiente rispetto all'ingresso, che costerebbe molto). */
  backward(dOut: Float32Array): void {
    let d = dOut;
    for (let l = this.sizes.length - 2; l >= 0; l--) {
      const [a, b] = [this.sizes[l], this.sizes[l + 1]];
      if (l === 0) {
        // Solo i gradienti dei pesi: dX non serve.
        const X = this.acts[0];
        const gW = this.W[0].g;
        const gb = this.b[0].g;
        for (let t = 0; t < this.n; t++)
          for (let j = 0; j < b; j++) {
            const g = d[t * b + j];
            if (g === 0) continue;
            gb[j] += g;
            const w = j * a;
            const x = t * a;
            for (let i = 0; i < a; i++) gW[w + i] += g * X[x + i];
          }
        break;
      }
      const dX = new Float32Array(this.n * a);
      linearBack(this.acts[l], this.n, a, this.W[l].w, b, d, dX, this.W[l].g, this.b[l].g);
      const z = this.pre[l - 1];
      for (let i = 0; i < dX.length; i++) if (z[i] <= 0) dX[i] = 0;
      d = dX;
    }
  }
}
