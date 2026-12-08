/**
 * Mappe di salienza per una rete che classifica immagini 28 × 28.
 * Tutte usano solo forward e backward della rete: il gradiente del punteggio di una classe
 * rispetto ai pixel d'ingresso si ottiene con la stessa backpropagation dell'allenamento,
 * fermandosi all'ingresso invece che ai pesi.
 */
import { gaussian, type Rng } from '../util/random';
import { softmax, zeroGrad } from '../deep/core';
import type { Sequential } from '../deep/layers';

const P = 784;

/** ∂(logit della classe)/∂pixel. */
export function gradient(net: Sequential, x: Float32Array, cls: number): Float32Array {
  const logits = net.forward(x);
  const d = new Float32Array(logits.length);
  d[cls] = 1;
  const g = net.backward(d).slice();
  zeroGrad(net.params());
  return g;
}

export function gradTimesInput(net: Sequential, x: Float32Array, cls: number): Float32Array {
  const g = gradient(net, x, cls);
  for (let k = 0; k < P; k++) g[k] *= x[k];
  return g;
}

/** SmoothGrad: media dei |gradienti| su copie dell'immagine con rumore gaussiano. */
export function smoothGrad(net: Sequential, x: Float32Array, cls: number, rng: Rng, n = 24, sigma = 0.15): Float32Array {
  const sum = new Float32Array(P);
  const noisy = new Float32Array(P);
  for (let s = 0; s < n; s++) {
    for (let k = 0; k < P; k++) noisy[k] = x[k] + sigma * gaussian(rng);
    const g = gradient(net, noisy, cls);
    for (let k = 0; k < P; k++) sum[k] += Math.abs(g[k]) / n;
  }
  return sum;
}

/** Occlusione: calo della probabilità della classe quando un quadrato size × size viene spento. */
export function occlusion(net: Sequential, x: Float32Array, cls: number, size = 6, stride = 2): Float32Array {
  const probs = new Float32Array(10);
  softmax(net.forward(x), probs);
  const base = probs[cls];
  const heat = new Float32Array(P);
  const count = new Float32Array(P);
  const xo = new Float32Array(P);
  for (let y0 = 0; y0 + size <= 28; y0 += stride) {
    for (let x0 = 0; x0 + size <= 28; x0 += stride) {
      xo.set(x);
      for (let y = y0; y < y0 + size; y++) for (let xx = x0; xx < x0 + size; xx++) xo[y * 28 + xx] = 0;
      softmax(net.forward(xo), probs);
      const drop = base - probs[cls];
      for (let y = y0; y < y0 + size; y++)
        for (let xx = x0; xx < x0 + size; xx++) {
          heat[y * 28 + xx] += drop;
          count[y * 28 + xx]++;
        }
    }
  }
  for (let k = 0; k < P; k++) heat[k] = count[k] ? heat[k] / count[k] : 0;
  return heat;
}
