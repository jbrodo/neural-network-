/**
 * Rete ricorrente (RNN) che legge un testo carattere per carattere.
 *
 * Ad ogni passo t riceve un carattere x_t e aggiorna la sua memoria, lo stato nascosto h:
 *   h_t = tanh(Wxh · onehot(x_t) + Whh · h_{t−1} + bh)
 * e da h_t prevede il carattere successivo:  p_t = softmax(Why · h_t + by).
 * Gli stessi pesi vengono usati ad ogni passo: la rete "srotolata" nel tempo è una rete
 * profonda quanto la sequenza, e la backpropagation la attraversa all'indietro (BPTT).
 */
import type { Rng } from '../util/random';
import { load, param, snapshot, softmax, type Param } from '../deep/core';

export interface RnnConfig {
  hidden: number;
  seed: number;
}

export class CharRNN {
  readonly Wxh: Param;
  readonly Whh: Param;
  readonly bh: Param;
  readonly Why: Param;
  readonly by: Param;
  /** Dopo forward: stati nascosti (hs[0] è lo stato iniziale) e probabilità per ogni passo. */
  hs: Float32Array[] = [];
  ps: Float32Array[] = [];
  private xs: number[] = [];
  private ys: number[] = [];
  /** Dopo backward: norma di ∂L/∂h_t per ogni passo. */
  gradNorms: number[] = [];

  constructor(
    readonly V: number,
    readonly H: number,
    rng: Rng,
  ) {
    this.Wxh = param('Wxh', H * V, rng, 0.1);
    // Pesi ricorrenti piccoli: con valori grandi i gradienti esplodono, con valori minuscoli svaniscono.
    this.Whh = param('Whh', H * H, rng, 1 / Math.sqrt(H));
    this.bh = param('bh', H, null, 0);
    this.Why = param('Why', V * H, rng, 1 / Math.sqrt(H));
    this.by = param('by', V, null, 0);
  }

  params(): Param[] {
    return [this.Wxh, this.Whh, this.bh, this.Why, this.by];
  }
  snapshot(): Float32Array[] {
    return snapshot(this.params());
  }
  load(w: Float32Array[]): void {
    load(this.params(), w);
  }

  /** Un passo: nuovo stato da quello precedente e dal carattere x. */
  stepHidden(hPrev: Float32Array, x: number, out: Float32Array): Float32Array {
    const { H, V } = this;
    const Wxh = this.Wxh.w;
    const Whh = this.Whh.w;
    for (let j = 0; j < H; j++) {
      let s = this.bh.w[j] + Wxh[j * V + x];
      const o = j * H;
      for (let i = 0; i < H; i++) s += Whh[o + i] * hPrev[i];
      out[j] = Math.tanh(s);
    }
    return out;
  }

  /** Probabilità del carattere successivo dato lo stato h. */
  predict(h: Float32Array, out: Float32Array, temperature = 1): Float32Array {
    const { H, V } = this;
    const logits = new Float32Array(V);
    for (let k = 0; k < V; k++) {
      let s = this.by.w[k];
      for (let j = 0; j < H; j++) s += this.Why.w[k * H + j] * h[j];
      logits[k] = s;
    }
    softmax(logits, out, temperature);
    return out;
  }

  /**
   * Legge la sequenza xs partendo dallo stato h0. Se ys è dato, restituisce
   * la perdita totale (somma su tutti i passi di −log p(carattere giusto)).
   */
  forward(xs: number[], h0: Float32Array, ys?: number[]): number {
    this.xs = xs;
    this.ys = ys ?? [];
    this.hs = [h0];
    this.ps = [];
    let loss = 0;
    for (let t = 0; t < xs.length; t++) {
      const h = this.stepHidden(this.hs[t], xs[t], new Float32Array(this.H));
      this.hs.push(h);
      const p = this.predict(h, new Float32Array(this.V));
      this.ps.push(p);
      if (ys) loss -= Math.log(Math.max(p[ys[t]], 1e-12));
    }
    return loss;
  }

  /** Ultimo stato nascosto: diventa lo stato iniziale del pezzo di testo successivo. */
  get lastHidden(): Float32Array {
    return this.hs[this.hs.length - 1];
  }

  /**
   * Backpropagation nel tempo: dall'ultimo passo al primo. A ogni passo il gradiente arriva
   * da due parti: dalla previsione fatta lì e dal passo successivo, attraverso Whh.
   * Se `onlyLast` è vero conta solo l'errore dell'ultimo passo e non accumula i gradienti dei pesi:
   * serve a vedere quanto un errore "di adesso" raggiunge i passi lontani nel passato.
   */
  backward(onlyLast = false): number[] {
    const { H, V, xs, ys } = this;
    const T = xs.length;
    const Whh = this.Whh.w;
    const Why = this.Why.w;
    let dhNext = new Float32Array(H);
    const dh = new Float32Array(H);
    const draw = new Float32Array(H);
    const dy = new Float32Array(V);
    const norms = new Array<number>(T).fill(0);
    for (let t = T - 1; t >= 0; t--) {
      const h = this.hs[t + 1];
      const hPrev = this.hs[t];
      dh.set(dhNext);
      if (!onlyLast || t === T - 1) {
        dy.set(this.ps[t]);
        dy[ys[t]] -= 1;
        for (let k = 0; k < V; k++) {
          const g = dy[k];
          if (!onlyLast) this.by.g[k] += g;
          for (let j = 0; j < H; j++) {
            if (!onlyLast) this.Why.g[k * H + j] += g * h[j];
            dh[j] += Why[k * H + j] * g;
          }
        }
      }
      let sq = 0;
      for (let j = 0; j < H; j++) sq += dh[j] * dh[j];
      norms[t] = Math.sqrt(sq);
      // attraverso la tanh: d(tanh)/ds = 1 − h²
      for (let j = 0; j < H; j++) draw[j] = (1 - h[j] * h[j]) * dh[j];
      const next = new Float32Array(H);
      for (let j = 0; j < H; j++) {
        const g = draw[j];
        if (!onlyLast) {
          this.bh.g[j] += g;
          this.Wxh.g[j * V + xs[t]] += g;
        }
        const o = j * H;
        for (let i = 0; i < H; i++) {
          if (!onlyLast) this.Whh.g[o + i] += g * hPrev[i];
          next[i] += Whh[o + i] * g;
        }
      }
      dhNext = next;
    }
    if (!onlyLast) this.gradNorms = norms;
    return norms;
  }
}
