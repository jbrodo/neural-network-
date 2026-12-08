/**
 * Mattoni comuni alle reti "profonde" (CNN, autoencoder, RNN, transformer).
 *
 * Ogni parametro è un vettore di numeri `w` con accanto il suo gradiente `g`.
 * La backpropagation somma i gradienti in `g` esempio dopo esempio; l'ottimizzatore
 * li divide per la dimensione del batch, aggiorna `w` e li azzera.
 */
import { gaussian, type Rng } from '../util/random';

export interface Param {
  name: string;
  w: Float32Array;
  g: Float32Array;
}

/** Nuovo parametro con valori gaussiani di deviazione `std` (0 = tutti zero). */
export function param(name: string, n: number, rng: Rng | null, std: number, fill = 0): Param {
  const w = new Float32Array(n);
  if (rng && std > 0) for (let k = 0; k < n; k++) w[k] = gaussian(rng) * std;
  else if (fill !== 0) w.fill(fill);
  return { name, w, g: new Float32Array(n) };
}

export function countParams(params: Param[]): number {
  return params.reduce((s, p) => s + p.w.length, 0);
}

/** Copia dei pesi, per mandarli dal worker alla pagina. */
export function snapshot(params: Param[]): Float32Array[] {
  return params.map((p) => p.w.slice());
}

export function load(params: Param[], weights: Float32Array[]): void {
  params.forEach((p, k) => p.w.set(weights[k]));
}

export function zeroGrad(params: Param[]): void {
  for (const p of params) p.g.fill(0);
}

/**
 * Adam su una lista di parametri. `step` divide i gradienti per il batch,
 * li taglia se la loro norma supera `clip` (utile nelle RNN, dove possono esplodere),
 * aggiorna i pesi, azzera i gradienti e restituisce la norma prima del taglio.
 */
export class Adam {
  private t = 0;
  private readonly m: Float32Array[];
  private readonly v: Float32Array[];

  constructor(
    private readonly params: Param[],
    private readonly beta1 = 0.9,
    private readonly beta2 = 0.999,
    private readonly eps = 1e-8,
  ) {
    this.m = params.map((p) => new Float32Array(p.w.length));
    this.v = params.map((p) => new Float32Array(p.w.length));
  }

  /**
   * `weightDecay` (stile AdamW) restringe a ogni passo i pesi delle connessioni (parametri di nome "W")
   * di una frazione lr·λ: i pesi che non servono si spengono piano piano.
   */
  step(lr: number, batch: number, clip = Infinity, weightDecay = 0): number {
    let sq = 0;
    for (const p of this.params) for (let k = 0; k < p.g.length; k++) sq += (p.g[k] / batch) ** 2;
    const norm = Math.sqrt(sq);
    const scale = (norm > clip ? clip / norm : 1) / batch;
    this.t++;
    const c1 = 1 - Math.pow(this.beta1, this.t);
    const c2 = 1 - Math.pow(this.beta2, this.t);
    this.params.forEach((p, i) => {
      const m = this.m[i];
      const v = this.v[i];
      for (let k = 0; k < p.w.length; k++) {
        const g = p.g[k] * scale;
        m[k] = this.beta1 * m[k] + (1 - this.beta1) * g;
        v[k] = this.beta2 * v[k] + (1 - this.beta2) * g * g;
        p.w[k] -= (lr * (m[k] / c1)) / (Math.sqrt(v[k] / c2) + this.eps);
      }
      if (weightDecay > 0 && p.name === 'W') for (let k = 0; k < p.w.length; k++) p.w[k] *= 1 - lr * weightDecay;
      p.g.fill(0);
    });
    return norm;
  }
}

/**
 * Softmax + entropia incrociata per un vettore di punteggi (logit).
 * Scrive le probabilità in `probs` e il gradiente della perdita rispetto ai logit in `dlogits`
 * (che vale semplicemente probabilità − one-hot). Restituisce la perdita.
 */
export function softmaxCrossEntropy(
  logits: ArrayLike<number>,
  label: number,
  probs: Float32Array,
  dlogits: Float32Array | null,
  scale = 1,
): number {
  softmax(logits, probs);
  if (dlogits) {
    for (let k = 0; k < probs.length; k++) dlogits[k] = probs[k] * scale;
    dlogits[label] -= scale;
  }
  return -Math.log(Math.max(probs[label], 1e-12));
}

export function softmax(logits: ArrayLike<number>, out: Float32Array, temperature = 1): void {
  let max = -Infinity;
  for (let k = 0; k < out.length; k++) max = Math.max(max, logits[k]);
  let sum = 0;
  for (let k = 0; k < out.length; k++) {
    out[k] = Math.exp((logits[k] - max) / temperature);
    sum += out[k];
  }
  for (let k = 0; k < out.length; k++) out[k] /= sum;
}

/**
 * Sigmoide + entropia binaria pixel per pixel (per ricostruire immagini con valori in [0, 1]).
 * Restituisce la perdita media per pixel; il gradiente è (p − y), sommato sui pixel.
 */
export function sigmoidBCE(logits: Float32Array, target: ArrayLike<number>, probs: Float32Array, dlogits: Float32Array | null): number {
  let loss = 0;
  for (let k = 0; k < logits.length; k++) {
    const z = logits[k];
    const p = 1 / (1 + Math.exp(-z));
    probs[k] = p;
    const y = target[k];
    // forma stabile di −[y log p + (1−y) log(1−p)]
    loss += Math.max(z, 0) - z * y + Math.log1p(Math.exp(-Math.abs(z)));
    if (dlogits) dlogits[k] = p - y;
  }
  return loss / logits.length;
}

/** Estrae un indice da una distribuzione di probabilità. */
export function sample(probs: ArrayLike<number>, rng: Rng): number {
  let r = rng();
  for (let k = 0; k < probs.length; k++) {
    r -= probs[k];
    if (r <= 0) return k;
  }
  return probs.length - 1;
}
