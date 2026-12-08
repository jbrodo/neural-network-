/**
 * Operazioni su matrici memorizzate per righe (n righe × d colonne, X[t·d + i]),
 * con il loro passo all'indietro. Usate dal transformer, che elabora tutte le
 * posizioni di una sequenza insieme.
 */

/** Y = X · Wᵀ + b, con W di forma (dOut × dIn). */
export function linear(X: Float32Array, n: number, dIn: number, W: Float32Array, b: Float32Array | null, dOut: number, Y: Float32Array): void {
  for (let t = 0; t < n; t++) {
    const x = t * dIn;
    const y = t * dOut;
    for (let j = 0; j < dOut; j++) {
      let s = b ? b[j] : 0;
      const w = j * dIn;
      for (let i = 0; i < dIn; i++) s += W[w + i] * X[x + i];
      Y[y + j] = s;
    }
  }
}

/** Indietro di `linear`: accumula gW e gb, scrive (sovrascrivendo) dX. */
export function linearBack(
  X: Float32Array,
  n: number,
  dIn: number,
  W: Float32Array,
  dOut: number,
  dY: Float32Array,
  dX: Float32Array,
  gW: Float32Array,
  gb: Float32Array | null,
): void {
  dX.fill(0, 0, n * dIn);
  for (let t = 0; t < n; t++) {
    const x = t * dIn;
    const y = t * dOut;
    for (let j = 0; j < dOut; j++) {
      const g = dY[y + j];
      if (g === 0) continue;
      if (gb) gb[j] += g;
      const w = j * dIn;
      for (let i = 0; i < dIn; i++) {
        gW[w + i] += g * X[x + i];
        dX[x + i] += W[w + i] * g;
      }
    }
  }
}

/** Normalizzazione per riga (LayerNorm): media 0 e varianza 1, poi scala γ e spostamento β. */
export class LayerNormCache {
  xhat: Float32Array;
  rstd: Float32Array;
  constructor(n: number, d: number) {
    this.xhat = new Float32Array(n * d);
    this.rstd = new Float32Array(n);
  }
}

export function layerNorm(X: Float32Array, n: number, d: number, gamma: Float32Array, beta: Float32Array, Y: Float32Array, c: LayerNormCache): void {
  for (let t = 0; t < n; t++) {
    const o = t * d;
    let mean = 0;
    for (let i = 0; i < d; i++) mean += X[o + i];
    mean /= d;
    let v = 0;
    for (let i = 0; i < d; i++) v += (X[o + i] - mean) ** 2;
    const rstd = 1 / Math.sqrt(v / d + 1e-5);
    c.rstd[t] = rstd;
    for (let i = 0; i < d; i++) {
      const xh = (X[o + i] - mean) * rstd;
      c.xhat[o + i] = xh;
      Y[o + i] = gamma[i] * xh + beta[i];
    }
  }
}

/** Indietro di `layerNorm`: accumula gγ, gβ e AGGIUNGE il gradiente dell'ingresso a dX. */
export function layerNormBack(
  dY: Float32Array,
  n: number,
  d: number,
  gamma: Float32Array,
  c: LayerNormCache,
  dX: Float32Array,
  gGamma: Float32Array,
  gBeta: Float32Array,
): void {
  for (let t = 0; t < n; t++) {
    const o = t * d;
    let m1 = 0;
    let m2 = 0;
    for (let i = 0; i < d; i++) {
      const g = dY[o + i];
      const xh = c.xhat[o + i];
      gGamma[i] += g * xh;
      gBeta[i] += g;
      const dxh = g * gamma[i];
      m1 += dxh;
      m2 += dxh * xh;
    }
    m1 /= d;
    m2 /= d;
    const rstd = c.rstd[t];
    for (let i = 0; i < d; i++) dX[o + i] += rstd * (dY[o + i] * gamma[i] - m1 - c.xhat[o + i] * m2);
  }
}
