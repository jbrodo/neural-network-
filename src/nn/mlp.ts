import { ACTIVATIONS, type Activation, type ActivationName } from './activations';
import { gaussian, type Rng } from '../util/random';

/**
 * Uno strato denso: ogni neurone j riceve tutti gli ingressi i.
 * I pesi sono in una matrice nOut × nIn salvata per righe: W[j * nIn + i].
 */
export interface Layer {
  nIn: number;
  nOut: number;
  W: Float32Array;
  b: Float32Array;
  act: Activation;
}

/** Valori intermedi del forward, che servono alla backpropagation. */
export interface ForwardCache {
  /** a[0] è l'ingresso, a[l] l'uscita dello strato l. */
  a: Float32Array[];
  /** z[l] sono le somme pesate (pre-attivazioni) dello strato l; z[0] è vuoto. */
  z: Float32Array[];
}

/** Gradienti con la stessa forma dei parametri. */
export interface Gradients {
  W: Float32Array[];
  b: Float32Array[];
}

/**
 * Percettrone multistrato per classificazione.
 * Gli strati nascosti usano l'attivazione scelta. Per l'uscita:
 * - un solo neurone: sigmoide (probabilità della classe 1) con entropia incrociata binaria, y ∈ {0, 1};
 * - più neuroni: softmax (una probabilità per classe) con entropia incrociata, y = indice della classe;
 * - regressione (opts.regression): uscita lineare con errore quadratico ½(a − y)², y = valore reale.
 */
export class MLP {
  readonly layers: Layer[] = [];
  /** true se l'uscita ha più classi e usa la softmax. */
  readonly softmax: boolean;
  /** true per la regressione: uscita lineare e errore quadratico medio. */
  readonly regression: boolean;

  constructor(
    readonly sizes: number[],
    readonly hiddenActivation: ActivationName,
    rng: Rng,
    opts: { regression?: boolean } = {},
  ) {
    if (sizes.length < 2) throw new Error('Servono almeno ingresso e uscita');
    this.regression = opts.regression ?? false;
    this.softmax = !this.regression && sizes[sizes.length - 1] > 1;
    for (let l = 1; l < sizes.length; l++) {
      const nIn = sizes[l - 1];
      const nOut = sizes[l];
      const isOutput = l === sizes.length - 1;
      const act = ACTIVATIONS[isOutput ? (this.softmax || this.regression ? 'linear' : 'sigmoid') : hiddenActivation];
      // Inizializzazione: Xavier per tanh/sigmoide/lineare, He per ReLU.
      const std = act.name === 'relu' ? Math.sqrt(2 / nIn) : Math.sqrt(1 / nIn);
      const W = new Float32Array(nOut * nIn);
      for (let k = 0; k < W.length; k++) W[k] = gaussian(rng) * std;
      const b = new Float32Array(nOut).fill(act.name === 'relu' ? 0.01 : 0);
      this.layers.push({ nIn, nOut, W, b, act });
    }
  }

  get outputLayer(): Layer {
    return this.layers[this.layers.length - 1];
  }

  /** Propagazione in avanti di un singolo esempio. */
  forward(x: ArrayLike<number>, cache?: ForwardCache): ForwardCache {
    const c = cache ?? this.createCache();
    const a0 = c.a[0];
    for (let i = 0; i < a0.length; i++) a0[i] = x[i];
    const last = this.layers.length - 1;
    for (let l = 0; l <= last; l++) {
      const { nIn, nOut, W, b, act } = this.layers[l];
      const input = c.a[l];
      const z = c.z[l + 1];
      const a = c.a[l + 1];
      for (let j = 0; j < nOut; j++) {
        let sum = b[j];
        const row = j * nIn;
        for (let i = 0; i < nIn; i++) sum += W[row + i] * input[i];
        z[j] = sum;
        a[j] = act.f(sum);
      }
      if (l === last && this.softmax) softmaxInPlace(z, a);
    }
    return c;
  }

  /** Uscita della rete: probabilità di ogni classe (vista sulla cache, non copiata). */
  output(x: ArrayLike<number>, cache?: ForwardCache): Float32Array {
    const c = this.forward(x, cache);
    return c.a[c.a.length - 1];
  }

  /** Perdita di un esempio data l'uscita della rete. */
  lossOf(out: Float32Array, y: number): number {
    if (this.regression) return 0.5 * (out[0] - y) ** 2;
    return this.softmax ? -Math.log(Math.max(1e-7, out[y])) : binaryCrossEntropy(out[0], y);
  }

  /** Classe prevista: indice della probabilità massima (o soglia 0.5 con un'uscita sola). */
  classify(out: Float32Array): number {
    if (!this.softmax) return out[0] >= 0.5 ? 1 : 0;
    let best = 0;
    for (let j = 1; j < out.length; j++) if (out[j] > out[best]) best = j;
    return best;
  }

  /** Probabilità della classe 1 per l'ingresso x (uscita binaria). */
  predict(x: ArrayLike<number>, cache?: ForwardCache): number {
    const c = this.forward(x, cache);
    return c.a[c.a.length - 1][0];
  }

  /**
   * Backpropagation di un esempio già passato in forward: somma in `grads`
   * il gradiente della perdita rispetto a ogni peso e bias.
   * Con sigmoide (o softmax) ed entropia incrociata, l'errore in uscita è semplicemente a − y
   * (con y codificato one-hot nel caso di più classi).
   */
  backward(cache: ForwardCache, y: number, grads: Gradients, deltas: Float32Array[]): void {
    const L = this.layers.length;
    const out = cache.a[L];
    const dOut = deltas[L - 1];
    // Anche con uscita lineare ed errore quadratico ½(a − y)² la derivata è a − y.
    if (this.softmax) for (let j = 0; j < out.length; j++) dOut[j] = out[j] - (j === y ? 1 : 0);
    else dOut[0] = out[0] - y;

    for (let l = L - 1; l >= 0; l--) {
      const { nIn, nOut, W } = this.layers[l];
      const delta = deltas[l];
      const input = cache.a[l];
      const gW = grads.W[l];
      const gb = grads.b[l];
      for (let j = 0; j < nOut; j++) {
        const d = delta[j];
        gb[j] += d;
        const row = j * nIn;
        for (let i = 0; i < nIn; i++) gW[row + i] += d * input[i];
      }
      if (l > 0) {
        // Errore dello strato precedente: (Wᵀ · δ) ⊙ f'(z)
        const prev = deltas[l - 1];
        const prevAct = this.layers[l - 1].act;
        const zPrev = cache.z[l];
        const aPrev = cache.a[l];
        for (let i = 0; i < nIn; i++) {
          let sum = 0;
          for (let j = 0; j < nOut; j++) sum += W[j * nIn + i] * delta[j];
          prev[i] = sum * prevAct.df(zPrev[i], aPrev[i]);
        }
      }
    }
  }

  createCache(): ForwardCache {
    return {
      a: this.sizes.map((n) => new Float32Array(n)),
      z: this.sizes.map((n, l) => new Float32Array(l === 0 ? 0 : n)),
    };
  }

  createGradients(): Gradients {
    return {
      W: this.layers.map((l) => new Float32Array(l.W.length)),
      b: this.layers.map((l) => new Float32Array(l.b.length)),
    };
  }

  createDeltas(): Float32Array[] {
    return this.layers.map((l) => new Float32Array(l.nOut));
  }

  /** Numero totale di neuroni negli strati nascosti e di uscita. */
  get neuronCount(): number {
    return this.layers.reduce((s, l) => s + l.nOut, 0);
  }
}

/** Entropia incrociata binaria, con protezione contro log(0). */
export function binaryCrossEntropy(p: number, y: number): number {
  const eps = 1e-7;
  const q = Math.min(1 - eps, Math.max(eps, p));
  return -(y * Math.log(q) + (1 - y) * Math.log(1 - q));
}

/** Softmax numericamente stabile: a_j = e^(z_j − max) / Σ e^(z_k − max). */
export function softmaxInPlace(z: Float32Array, out: Float32Array): void {
  let max = -Infinity;
  for (let j = 0; j < z.length; j++) max = Math.max(max, z[j]);
  let sum = 0;
  for (let j = 0; j < z.length; j++) {
    out[j] = Math.exp(z[j] - max);
    sum += out[j];
  }
  for (let j = 0; j < z.length; j++) out[j] /= sum;
}
