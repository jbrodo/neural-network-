/**
 * Interpretabilità più avanzata per una CNN su immagini 28 × 28:
 * Integrated Gradients, massimizzazione delle attivazioni e immagini che attivano di più un filtro.
 */
import { softmax, zeroGrad } from '../deep/core';
import type { Sequential } from '../deep/layers';
import type { Rng } from '../util/random';

const P = 784;

/**
 * Gradiente rispetto ai pixel di Σ_j d[j] · (uscita dello strato `layer`)_j.
 * Si fa il forward completo, poi la backpropagation solo dallo strato scelto in giù.
 */
export function gradientAt(net: Sequential, x: Float32Array, layer: number, d: Float32Array): Float32Array {
  net.forward(x);
  let g = d;
  for (let l = layer; l >= 0; l--) g = net.layers[l].backward(g);
  zeroGrad(net.params());
  return g.slice();
}

const last = (net: Sequential) => net.layers.length - 1;

/** Punteggio (logit) della classe `cls`. */
export function logit(net: Sequential, x: Float32Array, cls: number): number {
  return net.forward(x)[cls];
}

export interface IgResult {
  attr: Float32Array;
  /** Somma delle attribuzioni: per la proprietà di completezza ≈ logit(x) − logit(baseline). */
  sum: number;
  delta: number;
  /** Probabilità della classe lungo il cammino, da α = 0 (baseline) a α = 1 (immagine). */
  path: number[];
  /** Gradiente semplice nel punto x, per confronto. */
  plainGrad: Float32Array;
}

/**
 * Integrated Gradients (Sundararajan e colleghi, 2017): media dei gradienti lungo la retta
 * dalla baseline all'immagine, moltiplicata per (immagine − baseline). Regola dei punti medi con `steps` punti.
 */
export function integratedGradients(net: Sequential, x: Float32Array, baseline: Float32Array, cls: number, steps: number): IgResult {
  const C = net.outShape[0] * net.outShape[1] * net.outShape[2];
  const d = new Float32Array(C);
  d[cls] = 1;
  const avg = new Float32Array(P);
  const xi = new Float32Array(P);
  for (let k = 0; k < steps; k++) {
    const a = (k + 0.5) / steps;
    for (let i = 0; i < P; i++) xi[i] = baseline[i] + a * (x[i] - baseline[i]);
    const g = gradientAt(net, xi, last(net), d);
    for (let i = 0; i < P; i++) avg[i] += g[i] / steps;
  }
  const attr = new Float32Array(P);
  let sum = 0;
  for (let i = 0; i < P; i++) sum += attr[i] = (x[i] - baseline[i]) * avg[i];
  const path: number[] = [];
  const probs = new Float32Array(C);
  for (let k = 0; k <= 20; k++) {
    const a = k / 20;
    for (let i = 0; i < P; i++) xi[i] = baseline[i] + a * (x[i] - baseline[i]);
    softmax(net.forward(xi), probs);
    path.push(probs[cls]);
  }
  const delta = logit(net, x, cls) - logit(net, baseline, cls);
  return { attr, sum, delta, path, plainGrad: gradientAt(net, x, last(net), d) };
}

export type Baseline = 'nero' | 'sfocata' | 'rumore';

export function makeBaseline(kind: Baseline, x: Float32Array, rng: Rng): Float32Array {
  const b = new Float32Array(P);
  if (kind === 'rumore') for (let i = 0; i < P; i++) b[i] = rng() * 0.3;
  if (kind === 'sfocata') {
    // sfocatura a riquadro 7 × 7: resta la luminosità media, sparisce la forma
    const R = 3;
    for (let y = 0; y < 28; y++)
      for (let xx = 0; xx < 28; xx++) {
        let s = 0;
        let c = 0;
        for (let dy = -R; dy <= R; dy++)
          for (let dx = -R; dx <= R; dx++) {
            const yy = y + dy;
            const xc = xx + dx;
            if (yy < 0 || yy >= 28 || xc < 0 || xc >= 28) continue;
            s += x[yy * 28 + xc];
            c++;
          }
        b[y * 28 + xx] = s / c;
      }
  }
  return b;
}

export type Target = { kind: 'class'; index: number } | { kind: 'filter'; layer: number; index: number };

/**
 * Massimizzazione dell'attivazione: parte da un'immagine grigia e la modifica, per salita del gradiente,
 * in modo da far crescere il più possibile la classe o il filtro scelto.
 * Piccoli spostamenti casuali a ogni passo e un freno sulla luminosità rendono l'immagine più leggibile.
 */
export function activationMax(net: Sequential, target: Target, rng: Rng, steps = 120, lr = 0.05, l2 = 0.02): Float32Array {
  let x = new Float32Array(P).map(() => 0.1 + 0.05 * rng());
  const layer = target.kind === 'class' ? last(net) : target.layer;
  const shape = net.layers[layer].outShape;
  const n = shape[0] * shape[1] * shape[2];
  const d = new Float32Array(n);
  if (target.kind === 'class') d[target.index] = 1;
  else {
    const area = shape[1] * shape[2];
    for (let k = 0; k < area; k++) d[target.index * area + k] = 1 / area;
  }
  for (let s = 0; s < steps; s++) {
    // jitter: sposta l'immagine di un pixel a caso, poi la rimette a posto dopo il passo
    const dx = Math.floor(rng() * 3) - 1;
    const dy = Math.floor(rng() * 3) - 1;
    const xs = roll(x, dx, dy);
    const g = roll(gradientAt(net, xs, layer, d), -dx, -dy);
    let max = 1e-9;
    for (let i = 0; i < P; i++) max = Math.max(max, Math.abs(g[i]));
    const next = new Float32Array(P);
    for (let i = 0; i < P; i++) next[i] = Math.min(1, Math.max(0, x[i] + (lr * g[i]) / max - l2 * x[i]));
    x = next;
  }
  return x;
}

function roll(x: Float32Array, dx: number, dy: number): Float32Array {
  if (!dx && !dy) return x;
  const out = new Float32Array(P);
  for (let y = 0; y < 28; y++)
    for (let xx = 0; xx < 28; xx++) {
      const sy = (y - dy + 28) % 28;
      const sx = (xx - dx + 28) % 28;
      out[y * 28 + xx] = x[sy * 28 + sx];
    }
  return out;
}

/** Per ogni filtro dello strato `layer`: le `k` immagini (indici) con l'attivazione massima più alta. */
export function topActivating(net: Sequential, images: Uint8Array, count: number, layer: number, k: number): { index: number; value: number }[][] {
  const shape = net.layers[layer].outShape;
  const area = shape[1] * shape[2];
  const best: { index: number; value: number }[][] = Array.from({ length: shape[0] }, () => []);
  const x = new Float32Array(P);
  for (let n = 0; n < count; n++) {
    for (let i = 0; i < P; i++) x[i] = images[n * P + i] / 255;
    net.forward(x);
    const out = net.outputs[layer];
    for (let f = 0; f < shape[0]; f++) {
      let m = -Infinity;
      for (let a = 0; a < area; a++) m = Math.max(m, out[f * area + a]);
      const list = best[f];
      if (list.length < k || m > list[list.length - 1].value) {
        list.push({ index: n, value: m });
        list.sort((p, q) => q.value - p.value);
        if (list.length > k) list.pop();
      }
    }
  }
  return best;
}
