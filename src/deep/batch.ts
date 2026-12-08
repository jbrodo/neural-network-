/**
 * Rete densa che elabora un intero batch alla volta (righe = esempi), necessaria per la
 * batch normalization, che normalizza ogni neurone usando media e varianza del batch.
 * Serve alla pagina sulla regolarizzazione: dropout, batch norm e weight decay sulla stessa rete.
 */
import type { Rng } from '../util/random';
import { param, type Param } from './core';
import { linear, linearBack } from './ops';

export interface RegOptions {
  /** Probabilità di spegnere ogni neurone nascosto durante l'allenamento (0 = niente dropout). */
  dropout: number;
  batchNorm: boolean;
}

interface Hidden {
  W: Param;
  b: Param;
  gamma: Param;
  beta: Param;
  runMean: Float32Array;
  runVar: Float32Array;
  // valori dell'ultimo forward
  x: Float32Array;
  z: Float32Array;
  xhat: Float32Array;
  rstd: Float32Array;
  a: Float32Array;
  mask: Float32Array;
}

export class BatchMLP {
  readonly hidden: Hidden[] = [];
  readonly Wout: Param;
  readonly bout: Param;
  private hLast: Float32Array = new Float32Array(0);
  private n = 0;
  readonly rng: Rng;

  constructor(
    readonly sizes: number[],
    readonly opts: RegOptions,
    rng: Rng,
  ) {
    this.rng = rng;
    for (let l = 0; l + 2 < sizes.length; l++) {
      const [nIn, nOut] = [sizes[l], sizes[l + 1]];
      this.hidden.push({
        W: param('W', nIn * nOut, rng, Math.sqrt(2 / nIn)),
        b: param('b', nOut, null, 0),
        gamma: param('gamma', nOut, null, 0, 1),
        beta: param('beta', nOut, null, 0),
        runMean: new Float32Array(nOut),
        runVar: new Float32Array(nOut).fill(1),
        x: new Float32Array(0),
        z: new Float32Array(0),
        xhat: new Float32Array(0),
        rstd: new Float32Array(nOut),
        a: new Float32Array(0),
        mask: new Float32Array(0),
      });
    }
    const last = sizes[sizes.length - 2];
    this.Wout = param('W', last, rng, Math.sqrt(1 / last));
    this.bout = param('b', 1, null, 0);
  }

  params(): Param[] {
    const p = this.hidden.flatMap((h) => (this.opts.batchNorm ? [h.W, h.gamma, h.beta] : [h.W, h.b]));
    return [...p, this.Wout, this.bout];
  }

  /**
   * Forward su n esempi (X: n × sizes[0]); restituisce i logit (n).
   * In allenamento usa dropout e le statistiche del batch; altrimenti le medie accumulate.
   */
  forward(X: Float32Array, n: number, train: boolean): Float32Array {
    this.n = n;
    let x: Float32Array = X;
    this.hidden.forEach((h, l) => {
      const [nIn, d] = [this.sizes[l], this.sizes[l + 1]];
      h.x = x;
      h.z = new Float32Array(n * d);
      linear(x, n, nIn, h.W.w, this.opts.batchNorm ? null : h.b.w, d, h.z);
      let pre = h.z;
      if (this.opts.batchNorm) {
        h.xhat = new Float32Array(n * d);
        pre = new Float32Array(n * d);
        for (let j = 0; j < d; j++) {
          let mean: number;
          let v: number;
          if (train) {
            mean = 0;
            for (let t = 0; t < n; t++) mean += h.z[t * d + j];
            mean /= n;
            v = 0;
            for (let t = 0; t < n; t++) v += (h.z[t * d + j] - mean) ** 2;
            v /= n;
            h.runMean[j] = 0.9 * h.runMean[j] + 0.1 * mean;
            h.runVar[j] = 0.9 * h.runVar[j] + 0.1 * v;
          } else {
            mean = h.runMean[j];
            v = h.runVar[j];
          }
          const rstd = 1 / Math.sqrt(v + 1e-5);
          h.rstd[j] = rstd;
          for (let t = 0; t < n; t++) {
            const xh = (h.z[t * d + j] - mean) * rstd;
            h.xhat[t * d + j] = xh;
            pre[t * d + j] = h.gamma.w[j] * xh + h.beta.w[j];
          }
        }
      }
      h.a = new Float32Array(n * d);
      h.mask = new Float32Array(n * d).fill(1);
      const p = train ? this.opts.dropout : 0;
      for (let k = 0; k < n * d; k++) {
        const r = pre[k] > 0 ? pre[k] : 0;
        // Dropout "invertito": chi resta acceso vale 1/(1−p), così in media non cambia nulla.
        if (p > 0) h.mask[k] = this.rng() < p ? 0 : 1 / (1 - p);
        h.a[k] = r * h.mask[k];
      }
      x = h.a;
    });
    this.hLast = x;
    const out = new Float32Array(n);
    linear(x, n, this.sizes[this.sizes.length - 2], this.Wout.w, this.bout.w, 1, out);
    return out;
  }

  /** dOut = ∂L/∂logit per esempio. Accumula i gradienti. */
  backward(dOut: Float32Array): void {
    const n = this.n;
    const last = this.sizes[this.sizes.length - 2];
    let dx: Float32Array = new Float32Array(n * last);
    linearBack(this.hLast, n, last, this.Wout.w, 1, dOut, dx, this.Wout.g, this.bout.g);
    for (let l = this.hidden.length - 1; l >= 0; l--) {
      const h = this.hidden[l];
      const [nIn, d] = [this.sizes[l], this.sizes[l + 1]];
      // indietro attraverso dropout e ReLU
      const dpre = new Float32Array(n * d);
      for (let k = 0; k < n * d; k++) dpre[k] = h.a[k] > 0 ? dx[k] * h.mask[k] : 0;
      let dz = dpre;
      if (this.opts.batchNorm) {
        dz = new Float32Array(n * d);
        for (let j = 0; j < d; j++) {
          let s1 = 0;
          let s2 = 0;
          for (let t = 0; t < n; t++) {
            const g = dpre[t * d + j];
            const xh = h.xhat[t * d + j];
            h.gamma.g[j] += g * xh;
            h.beta.g[j] += g;
            s1 += g * h.gamma.w[j];
            s2 += g * h.gamma.w[j] * xh;
          }
          const rstd = h.rstd[j];
          for (let t = 0; t < n; t++) {
            const dxh = dpre[t * d + j] * h.gamma.w[j];
            dz[t * d + j] = (rstd / n) * (n * dxh - s1 - h.xhat[t * d + j] * s2);
          }
        }
      }
      const dIn = new Float32Array(n * nIn);
      linearBack(h.x, n, nIn, h.W.w, d, dz, dIn, h.W.g, this.opts.batchNorm ? null : h.b.g);
      dx = dIn;
    }
  }
}
