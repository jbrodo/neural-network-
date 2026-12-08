/**
 * Una rete densa profonda, a batch, con inizializzazione e attivazione a scelta.
 * Serve a vedere cosa succede ai segnali (in avanti) e ai gradienti (all'indietro)
 * attraverso molti strati quando i pesi partono troppo piccoli, troppo grandi o "giusti".
 */
import { gaussian, type Rng } from '../util/random';
import { linear, linearBack } from '../deep/ops';

export type InitName = 'zero' | 'small' | 'large' | 'xavier' | 'he';
export type ActName = 'sigmoid' | 'tanh' | 'relu';

export const INITS: Record<InitName, { label: string; text: string; std: (nIn: number) => number }> = {
  zero: { label: 'Tutti zero', text: 'Tutti i neuroni di uno strato calcolano la stessa cosa e ricevono lo stesso gradiente: restano gemelli per sempre.', std: () => 0 },
  small: { label: 'Piccoli N(0; 0,01²)', text: 'A ogni strato il segnale si rimpicciolisce: dopo pochi strati è quasi zero, e così il gradiente.', std: () => 0.01 },
  large: { label: 'Grandi N(0; 1)', text: 'A ogni strato il segnale cresce: sigmoide e tanh si saturano (derivata ≈ 0), con ReLU i valori esplodono.', std: () => 1 },
  xavier: { label: 'Xavier N(0; 1/n)', text: 'Varianza 1/n (n = ingressi del neurone): pensata per tanh e sigmoide, mantiene la varianza del segnale circa costante.', std: (n) => Math.sqrt(1 / n) },
  he: { label: 'He N(0; 2/n)', text: 'Varianza 2/n: il doppio di Xavier, perché la ReLU azzera metà dei valori. È la scelta giusta per la ReLU.', std: (n) => Math.sqrt(2 / n) },
};

export const ACTS: Record<ActName, { label: string; f: (z: number) => number; df: (z: number) => number }> = {
  sigmoid: { label: 'Sigmoide', f: (z) => 1 / (1 + Math.exp(-z)), df: (z) => { const s = 1 / (1 + Math.exp(-z)); return s * (1 - s); } },
  tanh: { label: 'tanh', f: (z) => Math.tanh(z), df: (z) => 1 - Math.tanh(z) ** 2 },
  relu: { label: 'ReLU', f: (z) => (z > 0 ? z : 0), df: (z) => (z > 0 ? 1 : 0) },
};

export class DeepNet {
  readonly W: Float32Array[] = [];
  readonly b: Float32Array[] = [];
  readonly gW: Float32Array[] = [];
  readonly gb: Float32Array[] = [];
  /** Dopo forward: pre-attivazioni z e uscite a di ogni strato nascosto (a[0] è l'ingresso). */
  z: Float32Array[] = [];
  a: Float32Array[] = [];
  n = 0;

  constructor(
    readonly sizes: number[],
    readonly act: ActName,
    init: InitName,
    rng: Rng,
  ) {
    for (let l = 0; l + 1 < sizes.length; l++) {
      const [nIn, nOut] = [sizes[l], sizes[l + 1]];
      // L'ultimo strato (uscita) usa sempre Xavier, così il confronto riguarda solo gli strati nascosti.
      const std = l + 2 === sizes.length ? Math.sqrt(1 / nIn) : INITS[init].std(nIn);
      this.W.push(Float32Array.from({ length: nIn * nOut }, () => (std > 0 ? gaussian(rng) * std : 0)));
      this.b.push(new Float32Array(nOut));
      this.gW.push(new Float32Array(nIn * nOut));
      this.gb.push(new Float32Array(nOut));
    }
  }

  get layers(): number {
    return this.W.length;
  }

  /** Restituisce l'uscita lineare dell'ultimo strato (n × sizes[last]). */
  forward(X: Float32Array, n: number): Float32Array {
    this.n = n;
    this.a = [X];
    this.z = [];
    const f = ACTS[this.act].f;
    let x = X;
    for (let l = 0; l < this.layers; l++) {
      const out = new Float32Array(n * this.sizes[l + 1]);
      linear(x, n, this.sizes[l], this.W[l], this.b[l], this.sizes[l + 1], out);
      this.z.push(out);
      if (l + 1 === this.layers) return out;
      const a = out.map(f);
      this.a.push(a);
      x = a;
    }
    return x;
  }

  /** Accumula i gradienti e restituisce la norma di ∂L/∂W per ogni strato. */
  backward(dOut: Float32Array): number[] {
    const df = ACTS[this.act].df;
    const n = this.n;
    let d = dOut;
    const norms: number[] = [];
    for (let l = this.layers - 1; l >= 0; l--) {
      const before = this.gW[l].slice();
      const dx = new Float32Array(n * this.sizes[l]);
      linearBack(this.a[l], n, this.sizes[l], this.W[l], this.sizes[l + 1], d, dx, this.gW[l], this.gb[l]);
      let sq = 0;
      for (let k = 0; k < before.length; k++) sq += (this.gW[l][k] - before[k]) ** 2;
      norms[l] = Math.sqrt(sq);
      if (l > 0) {
        const z = this.z[l - 1];
        for (let k = 0; k < dx.length; k++) dx[k] *= df(z[k]);
      }
      d = dx;
    }
    return norms;
  }

  /** Discesa del gradiente semplice (SGD), per vedere l'effetto dell'inizializzazione senza aiuti. */
  sgd(lr: number): void {
    for (let l = 0; l < this.layers; l++) {
      for (let k = 0; k < this.W[l].length; k++) this.W[l][k] -= (lr * this.gW[l][k]) / this.n;
      for (let k = 0; k < this.b[l].length; k++) this.b[l][k] -= (lr * this.gb[l][k]) / this.n;
      this.gW[l].fill(0);
      this.gb[l].fill(0);
    }
  }
}
