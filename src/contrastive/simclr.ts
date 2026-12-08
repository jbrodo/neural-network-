/**
 * Apprendimento contrastivo alla SimCLR (Chen e colleghi, 2020), senza etichette:
 * due versioni ritoccate della stessa immagine devono avere rappresentazioni vicine,
 * le versioni di immagini diverse lontane. La perdita è InfoNCE (o NT-Xent).
 */
import type { Rng } from '../util/random';
import { gaussian } from '../util/random';

export const SIDE = 28;
export const PIXELS = SIDE * SIDE;

export interface AugmentOptions {
  /** Spostamento massimo in pixel. */
  shift: number;
  /** Deviazione standard del rumore. */
  noise: number;
  /** Lato del quadrato cancellato (0 = niente). */
  erase: number;
}

/** Scrive in `out` (da `offset`) una versione ritoccata dell'immagine `img` (byte 0–255). */
export function augment(img: ArrayLike<number>, src: number, out: Float32Array, offset: number, o: AugmentOptions, rng: Rng): void {
  const dx = Math.round((rng() * 2 - 1) * o.shift);
  const dy = Math.round((rng() * 2 - 1) * o.shift);
  // anche un piccolo cambio di contrasto
  const gain = 0.75 + 0.5 * rng();
  for (let y = 0; y < SIDE; y++)
    for (let x = 0; x < SIDE; x++) {
      const sx = x - dx;
      const sy = y - dy;
      const v = sx >= 0 && sx < SIDE && sy >= 0 && sy < SIDE ? img[src + sy * SIDE + sx] / 255 : 0;
      out[offset + y * SIDE + x] = Math.min(1, v * gain) + (o.noise ? o.noise * gaussian(rng) : 0);
    }
  if (o.erase > 0) {
    const ex = Math.floor(rng() * (SIDE - o.erase));
    const ey = Math.floor(rng() * (SIDE - o.erase));
    for (let y = ey; y < ey + o.erase; y++) for (let x = ex; x < ex + o.erase; x++) out[offset + y * SIDE + x] = 0;
  }
}

/** Normalizza ogni riga a lunghezza 1 (in place); restituisce le lunghezze originali. */
export function normalizeRows(H: Float32Array, n: number, d: number): Float32Array {
  const norms = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < d; j++) s += H[i * d + j] ** 2;
    norms[i] = Math.sqrt(s) + 1e-8;
    for (let j = 0; j < d; j++) H[i * d + j] /= norms[i];
  }
  return norms;
}

/**
 * InfoNCE su 2N rappresentazioni: la riga i e la riga i ^ 1 (0↔1, 2↔3, …) sono le due viste della stessa immagine.
 * H (2N × d) non normalizzato. Restituisce la perdita media, il gradiente rispetto a H e la percentuale
 * di righe per cui la vista gemella è la più simile tra tutte.
 */
export function infoNce(H: Float32Array, n: number, d: number, tau: number): { loss: number; dH: Float32Array; top1: number } {
  const Z = H.slice();
  const norms = normalizeRows(Z, n, d);
  const dZ = new Float32Array(n * d);
  const row = new Float64Array(n);
  let loss = 0;
  let top1 = 0;
  for (let i = 0; i < n; i++) {
    const p = i ^ 1;
    let max = -Infinity;
    for (let k = 0; k < n; k++) {
      if (k === i) continue;
      let s = 0;
      for (let j = 0; j < d; j++) s += Z[i * d + j] * Z[k * d + j];
      row[k] = s / tau;
      max = Math.max(max, row[k]);
    }
    if (row[p] === max) top1++;
    let sum = 0;
    for (let k = 0; k < n; k++) if (k !== i) sum += row[k] = Math.exp(row[k] - max);
    loss -= Math.log(row[p] / sum);
    for (let k = 0; k < n; k++) {
      if (k === i) continue;
      const g = (row[k] / sum - (k === p ? 1 : 0)) / n / tau;
      for (let j = 0; j < d; j++) {
        dZ[i * d + j] += g * Z[k * d + j];
        dZ[k * d + j] += g * Z[i * d + j];
      }
    }
  }
  // indietro attraverso la normalizzazione: dH = (dZ − z (z·dZ)) / |h|
  const dH = new Float32Array(n * d);
  for (let i = 0; i < n; i++) {
    let dot = 0;
    for (let j = 0; j < d; j++) dot += Z[i * d + j] * dZ[i * d + j];
    for (let j = 0; j < d; j++) dH[i * d + j] = (dZ[i * d + j] - Z[i * d + j] * dot) / norms[i];
  }
  return { loss: loss / n, dH, top1: top1 / n };
}

/** Classificazione k-NN con similarità coseno (righe già normalizzate): accuratezza sul test. */
export function knnAccuracy(train: Float32Array, trainLabels: ArrayLike<number>, test: Float32Array, testLabels: ArrayLike<number>, d: number, k: number): number {
  const nTr = trainLabels.length;
  const nTe = testLabels.length;
  let ok = 0;
  const sims = new Float32Array(nTr);
  for (let i = 0; i < nTe; i++) {
    for (let t = 0; t < nTr; t++) {
      let s = 0;
      for (let j = 0; j < d; j++) s += test[i * d + j] * train[t * d + j];
      sims[t] = s;
    }
    const idx = Array.from({ length: nTr }, (_, t) => t)
      .sort((a, b) => sims[b] - sims[a])
      .slice(0, k);
    const votes = new Float32Array(10);
    for (const t of idx) votes[trainLabels[t]] += 1 + sims[t] * 1e-3;
    let best = 0;
    for (let c = 1; c < 10; c++) if (votes[c] > votes[best]) best = c;
    if (best === testLabels[i]) ok++;
  }
  return ok / nTe;
}
