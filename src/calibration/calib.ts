/**
 * Calibrazione: una rete è calibrata se, tra tutte le risposte date con fiducia 80%,
 * circa l'80% sono giuste. Qui: diagramma di affidabilità, ECE e temperature scaling.
 */

/** Softmax con temperatura di una riga di logit. */
export function softmaxT(logits: ArrayLike<number>, T: number, out: Float32Array): Float32Array {
  let max = -Infinity;
  for (let k = 0; k < out.length; k++) max = Math.max(max, logits[k] / T);
  let sum = 0;
  for (let k = 0; k < out.length; k++) sum += out[k] = Math.exp(logits[k] / T - max);
  for (let k = 0; k < out.length; k++) out[k] /= sum;
  return out;
}

export interface Reliability {
  /** Per ogni intervallo di fiducia: fiducia media, accuratezza e numero di esempi. */
  conf: number[];
  acc: number[];
  count: number[];
  /** Expected Calibration Error: media pesata di |accuratezza − fiducia| sugli intervalli. */
  ece: number;
  accuracy: number;
  meanConf: number;
}

/** `logits` in fila (n × C); la fiducia è la probabilità della classe scelta. */
export function reliability(logits: Float32Array, labels: ArrayLike<number>, C: number, T: number, bins = 10): Reliability {
  const n = labels.length;
  const sumConf = new Array<number>(bins).fill(0);
  const sumOk = new Array<number>(bins).fill(0);
  const count = new Array<number>(bins).fill(0);
  const p = new Float32Array(C);
  let ok = 0;
  let conf = 0;
  for (let i = 0; i < n; i++) {
    softmaxT(logits.subarray(i * C, (i + 1) * C), T, p);
    let best = 0;
    for (let k = 1; k < C; k++) if (p[k] > p[best]) best = k;
    const b = Math.min(bins - 1, Math.floor(p[best] * bins));
    sumConf[b] += p[best];
    const right = best === labels[i] ? 1 : 0;
    sumOk[b] += right;
    count[b]++;
    ok += right;
    conf += p[best];
  }
  let ece = 0;
  for (let b = 0; b < bins; b++) if (count[b]) ece += (count[b] / n) * Math.abs(sumOk[b] / count[b] - sumConf[b] / count[b]);
  return {
    conf: sumConf.map((s, b) => (count[b] ? s / count[b] : NaN)),
    acc: sumOk.map((s, b) => (count[b] ? s / count[b] : NaN)),
    count,
    ece,
    accuracy: ok / n,
    meanConf: conf / n,
  };
}

/** Perdita logaritmica media (negative log-likelihood) alla temperatura T. */
export function nll(logits: Float32Array, labels: ArrayLike<number>, C: number, T: number): number {
  const p = new Float32Array(C);
  let s = 0;
  for (let i = 0; i < labels.length; i++) {
    softmaxT(logits.subarray(i * C, (i + 1) * C), T, p);
    s -= Math.log(Math.max(p[labels[i]], 1e-12));
  }
  return s / labels.length;
}

/** Temperature scaling: cerca la T che minimizza la NLL sul set di calibrazione (griglia logaritmica, poi rifinitura). */
export function fitTemperature(logits: Float32Array, labels: ArrayLike<number>, C: number): number {
  let best = 1;
  let bestL = Infinity;
  for (let k = 0; k <= 60; k++) {
    const T = 0.2 * 25 ** (k / 60); // da 0.2 a 5
    const L = nll(logits, labels, C, T);
    if (L < bestL) [best, bestL] = [T, L];
  }
  let step = best * 0.06;
  for (let it = 0; it < 20; it++) {
    for (const T of [best - step, best + step]) {
      if (T <= 0.05) continue;
      const L = nll(logits, labels, C, T);
      if (L < bestL) [best, bestL] = [T, L];
    }
    step /= 2;
  }
  return best;
}
