/**
 * Strati per reti a "pila" (una dopo l'altra): densi, convoluzionali, pooling e attivazioni.
 * Lavorano su un esempio alla volta. I tensori sono vettori piatti; un'immagine con
 * C canali di H × W pixel è memorizzata come [canale][riga][colonna].
 *
 * Ogni strato ricorda l'ingresso dell'ultimo forward, così backward può calcolare
 * i gradienti dei suoi parametri e quello da passare allo strato precedente.
 */
import type { Rng } from '../util/random';
import { param, type Param } from './core';

/** Forma di un tensore: [canali, altezza, larghezza]; un vettore è [n, 1, 1]. */
export type Shape = [number, number, number];

export interface Layer {
  readonly kind: string;
  readonly inShape: Shape;
  readonly outShape: Shape;
  forward(x: Float32Array): Float32Array;
  /** Riceve ∂L/∂uscita, accumula i gradienti dei parametri e restituisce ∂L/∂ingresso. */
  backward(dy: Float32Array): Float32Array;
  params(): Param[];
}

export const size = (s: Shape) => s[0] * s[1] * s[2];

/** Strato denso (completamente connesso): y = W·x + b, con W[j·nIn + i]. */
export class Dense implements Layer {
  readonly kind = 'dense';
  readonly W: Param;
  readonly b: Param;
  readonly outShape: Shape;
  private x!: Float32Array;
  private readonly y: Float32Array;
  private readonly dx: Float32Array;
  readonly nIn: number;

  constructor(
    readonly inShape: Shape,
    readonly nOut: number,
    rng: Rng,
    gain = 2,
  ) {
    this.nIn = size(inShape);
    this.outShape = [nOut, 1, 1];
    this.W = param('W', nOut * this.nIn, rng, Math.sqrt(gain / this.nIn));
    this.b = param('b', nOut, null, 0);
    this.y = new Float32Array(nOut);
    this.dx = new Float32Array(this.nIn);
  }

  forward(x: Float32Array): Float32Array {
    this.x = x;
    const { nIn, nOut } = this;
    const W = this.W.w;
    for (let j = 0; j < nOut; j++) {
      let s = this.b.w[j];
      const o = j * nIn;
      for (let i = 0; i < nIn; i++) s += W[o + i] * x[i];
      this.y[j] = s;
    }
    return this.y;
  }

  backward(dy: Float32Array): Float32Array {
    const { nIn, nOut, x, dx } = this;
    const W = this.W.w;
    const gW = this.W.g;
    dx.fill(0);
    for (let j = 0; j < nOut; j++) {
      const g = dy[j];
      if (g === 0) continue;
      this.b.g[j] += g;
      const o = j * nIn;
      for (let i = 0; i < nIn; i++) {
        gW[o + i] += g * x[i];
        dx[i] += W[o + i] * g;
      }
    }
    return dx;
  }

  params(): Param[] {
    return [this.W, this.b];
  }
}

/**
 * Convoluzione 2D senza bordo (valid) e passo 1.
 * Ogni filtro o ha un nucleo k × k per ciascun canale d'ingresso c:
 * W[((o·C + c)·k + ky)·k + kx]. Scorre sull'immagine e in ogni posizione
 * fa la somma pesata dei pixel sotto di sé: la mappa delle caratteristiche (feature map).
 */
export class Conv2D implements Layer {
  readonly kind = 'conv';
  readonly W: Param;
  readonly b: Param;
  readonly outShape: Shape;
  private x!: Float32Array;
  private readonly y: Float32Array;
  private readonly dx: Float32Array;

  constructor(
    readonly inShape: Shape,
    readonly filters: number,
    readonly k: number,
    rng: Rng,
  ) {
    const [C, H, W] = inShape;
    this.outShape = [filters, H - k + 1, W - k + 1];
    this.W = param('W', filters * C * k * k, rng, Math.sqrt(2 / (C * k * k)));
    this.b = param('b', filters, null, 0);
    this.y = new Float32Array(size(this.outShape));
    this.dx = new Float32Array(size(inShape));
  }

  forward(x: Float32Array): Float32Array {
    this.x = x;
    const [C, H, Wd] = this.inShape;
    const [F, OH, OW] = this.outShape;
    const { k } = this;
    const W = this.W.w;
    for (let o = 0; o < F; o++) {
      const out = o * OH * OW;
      this.y.fill(this.b.w[o], out, out + OH * OW);
      for (let c = 0; c < C; c++) {
        const inC = c * H * Wd;
        for (let ky = 0; ky < k; ky++) {
          for (let kx = 0; kx < k; kx++) {
            const w = W[((o * C + c) * k + ky) * k + kx];
            for (let oy = 0; oy < OH; oy++) {
              const row = inC + (oy + ky) * Wd + kx;
              const orow = out + oy * OW;
              for (let ox = 0; ox < OW; ox++) this.y[orow + ox] += w * x[row + ox];
            }
          }
        }
      }
    }
    return this.y;
  }

  backward(dy: Float32Array): Float32Array {
    const [C, H, Wd] = this.inShape;
    const [F, OH, OW] = this.outShape;
    const { k, x, dx } = this;
    const W = this.W.w;
    const gW = this.W.g;
    dx.fill(0);
    for (let o = 0; o < F; o++) {
      const out = o * OH * OW;
      let gb = 0;
      for (let p = 0; p < OH * OW; p++) gb += dy[out + p];
      this.b.g[o] += gb;
      for (let c = 0; c < C; c++) {
        const inC = c * H * Wd;
        for (let ky = 0; ky < k; ky++) {
          for (let kx = 0; kx < k; kx++) {
            const wi = ((o * C + c) * k + ky) * k + kx;
            const w = W[wi];
            let g = 0;
            for (let oy = 0; oy < OH; oy++) {
              const row = inC + (oy + ky) * Wd + kx;
              const orow = out + oy * OW;
              for (let ox = 0; ox < OW; ox++) {
                const d = dy[orow + ox];
                g += d * x[row + ox];
                dx[row + ox] += d * w;
              }
            }
            gW[wi] += g;
          }
        }
      }
    }
    return dx;
  }

  params(): Param[] {
    return [this.W, this.b];
  }
}

/** Max pooling 2 × 2: di ogni quadratino tiene solo il valore più grande, dimezzando altezza e larghezza. */
export class MaxPool2 implements Layer {
  readonly kind = 'pool';
  readonly outShape: Shape;
  private readonly y: Float32Array;
  private readonly dx: Float32Array;
  /** Per ogni uscita, l'indice dell'ingresso che ha vinto: solo lì passa il gradiente. */
  private readonly argmax: Int32Array;

  constructor(readonly inShape: Shape) {
    const [C, H, W] = inShape;
    this.outShape = [C, Math.floor(H / 2), Math.floor(W / 2)];
    this.y = new Float32Array(size(this.outShape));
    this.argmax = new Int32Array(this.y.length);
    this.dx = new Float32Array(size(inShape));
  }

  forward(x: Float32Array): Float32Array {
    const [, H, W] = this.inShape;
    const [C, OH, OW] = this.outShape;
    let n = 0;
    for (let c = 0; c < C; c++) {
      for (let oy = 0; oy < OH; oy++) {
        for (let ox = 0; ox < OW; ox++, n++) {
          const i0 = c * H * W + 2 * oy * W + 2 * ox;
          let best = i0;
          for (const i of [i0 + 1, i0 + W, i0 + W + 1]) if (x[i] > x[best]) best = i;
          this.y[n] = x[best];
          this.argmax[n] = best;
        }
      }
    }
    return this.y;
  }

  backward(dy: Float32Array): Float32Array {
    this.dx.fill(0);
    for (let n = 0; n < dy.length; n++) this.dx[this.argmax[n]] += dy[n];
    return this.dx;
  }

  params(): Param[] {
    return [];
  }
}

export type ActivationKind = 'relu' | 'tanh' | 'sigmoid';

/** Funzione di attivazione applicata elemento per elemento; non cambia la forma. */
export class Activation implements Layer {
  readonly kind: ActivationKind;
  readonly outShape: Shape;
  private readonly y: Float32Array;
  private readonly dx: Float32Array;

  constructor(
    readonly inShape: Shape,
    kind: ActivationKind,
  ) {
    this.kind = kind;
    this.outShape = inShape;
    this.y = new Float32Array(size(inShape));
    this.dx = new Float32Array(size(inShape));
  }

  forward(x: Float32Array): Float32Array {
    const { y } = this;
    if (this.kind === 'relu') for (let i = 0; i < y.length; i++) y[i] = x[i] > 0 ? x[i] : 0;
    else if (this.kind === 'tanh') for (let i = 0; i < y.length; i++) y[i] = Math.tanh(x[i]);
    else for (let i = 0; i < y.length; i++) y[i] = 1 / (1 + Math.exp(-x[i]));
    return y;
  }

  backward(dy: Float32Array): Float32Array {
    const { y, dx } = this;
    if (this.kind === 'relu') for (let i = 0; i < y.length; i++) dx[i] = y[i] > 0 ? dy[i] : 0;
    else if (this.kind === 'tanh') for (let i = 0; i < y.length; i++) dx[i] = dy[i] * (1 - y[i] * y[i]);
    else for (let i = 0; i < y.length; i++) dx[i] = dy[i] * y[i] * (1 - y[i]);
    return dx;
  }

  params(): Param[] {
    return [];
  }
}

/** Strati in fila. Dopo forward, `outputs[l]` è l'uscita dello strato l (utile per le feature map). */
export class Sequential {
  readonly outputs: Float32Array[] = [];

  constructor(readonly layers: Layer[]) {}

  get inShape(): Shape {
    return this.layers[0].inShape;
  }
  get outShape(): Shape {
    return this.layers[this.layers.length - 1].outShape;
  }

  forward(x: Float32Array): Float32Array {
    let h = x;
    this.layers.forEach((layer, l) => {
      h = layer.forward(h);
      this.outputs[l] = h;
    });
    return h;
  }

  backward(dy: Float32Array): Float32Array {
    let d = dy;
    for (let l = this.layers.length - 1; l >= 0; l--) d = this.layers[l].backward(d);
    return d;
  }

  params(): Param[] {
    return this.layers.flatMap((l) => l.params());
  }
}

/** Costruisce una pila aggiungendo uno strato alla volta, ciascuno con la forma d'uscita del precedente. */
export class StackBuilder {
  readonly layers: Layer[] = [];
  constructor(
    private shape: Shape,
    private readonly rng: Rng,
  ) {}
  conv(filters: number, k: number): this {
    return this.push(new Conv2D(this.shape, filters, k, this.rng));
  }
  pool(): this {
    return this.push(new MaxPool2(this.shape));
  }
  dense(n: number, gain = 2): this {
    return this.push(new Dense(this.shape, n, this.rng, gain));
  }
  act(kind: ActivationKind): this {
    return this.push(new Activation(this.shape, kind));
  }
  build(): Sequential {
    return new Sequential(this.layers);
  }
  private push(layer: Layer): this {
    this.layers.push(layer);
    this.shape = layer.outShape;
    return this;
  }
}
