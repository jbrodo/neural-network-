/**
 * Graph Convolutional Network (Kipf e Welling, 2017) con matrici dense, per grafi piccoli.
 * Ogni strato: H' = σ(Â H W + b), dove Â = D^-1/2 (A + I) D^-1/2 fa la media pesata
 * di ogni nodo con i suoi vicini. Con L strati un nodo "vede" fino a L passi di distanza.
 */
import { Adam, param, type Param } from '../deep/core';
import type { Rng } from '../util/random';

export interface Graph {
  n: number;
  /** Comunità vera di ogni nodo. */
  community: number[];
  edges: [number, number][];
}

/** Stochastic block model: `k` comunità da `size` nodi; arco con probabilità pIn dentro la comunità, pOut fuori. */
export function blockModel(k: number, size: number, pIn: number, pOut: number, rng: Rng): Graph {
  const n = k * size;
  const community = Array.from({ length: n }, (_, i) => Math.floor(i / size));
  const edges: [number, number][] = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (rng() < (community[i] === community[j] ? pIn : pOut)) edges.push([i, j]);
  return { n, community, edges };
}

/** Matrice Â = D^-1/2 (A + I) D^-1/2, densa n × n. Con `useGraph` falso è l'identità (nessun vicino: un MLP). */
export function normalizedAdjacency(g: Graph, useGraph = true): Float32Array {
  const { n } = g;
  const A = new Float32Array(n * n);
  for (let i = 0; i < n; i++) A[i * n + i] = 1;
  if (!useGraph) return A;
  for (const [i, j] of g.edges) A[i * n + j] = A[j * n + i] = 1;
  const d = new Float32Array(n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) d[i] += A[i * n + j];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) A[i * n + j] /= Math.sqrt(d[i] * d[j]);
  return A;
}

/** Distanza (numero di archi) da `src` a tutti i nodi; Infinity se irraggiungibile. */
export function hops(g: Graph, src: number): number[] {
  const adj: number[][] = Array.from({ length: g.n }, () => []);
  for (const [i, j] of g.edges) {
    adj[i].push(j);
    adj[j].push(i);
  }
  const dist = new Array<number>(g.n).fill(Infinity);
  dist[src] = 0;
  const queue = [src];
  while (queue.length) {
    const u = queue.shift()!;
    for (const v of adj[u]) if (dist[v] === Infinity) {
      dist[v] = dist[u] + 1;
      queue.push(v);
    }
  }
  return dist;
}

/** C = A (r×k) · B (k×c). */
function matmul(A: Float32Array, B: Float32Array, r: number, k: number, c: number, out: Float32Array = new Float32Array(r * c)): Float32Array {
  out.fill(0);
  for (let i = 0; i < r; i++)
    for (let t = 0; t < k; t++) {
      const a = A[i * k + t];
      if (a === 0) continue;
      for (let j = 0; j < c; j++) out[i * c + j] += a * B[t * c + j];
    }
  return out;
}

interface Layer {
  W: Param;
  b: Param;
  nIn: number;
  nOut: number;
  Q: Float32Array; // Â H_prev
  S: Float32Array; // Q W + b
  H: Float32Array; // uscita
}

export class Gcn {
  readonly layers: Layer[] = [];
  private readonly opt: Adam;
  readonly classes: number;

  /**
   * @param A Â (n × n), dalla funzione normalizedAdjacency.
   * @param X caratteristiche dei nodi (n × f).
   */
  constructor(
    private readonly A: Float32Array,
    private readonly X: Float32Array,
    readonly n: number,
    f: number,
    sizes: number[],
    rng: Rng,
  ) {
    let nIn = f;
    for (const nOut of sizes) {
      this.layers.push({
        W: param('W', nIn * nOut, rng, Math.sqrt(2 / (nIn + nOut))),
        b: param('b', nOut, null, 0),
        nIn,
        nOut,
        Q: new Float32Array(n * nIn),
        S: new Float32Array(n * nOut),
        H: new Float32Array(n * nOut),
      });
      nIn = nOut;
    }
    this.classes = nIn;
    this.opt = new Adam(this.params());
  }

  params(): Param[] {
    return this.layers.flatMap((l) => [l.W, l.b]);
  }

  /** Restituisce i logit (n × classi). */
  forward(): Float32Array {
    let H = this.X;
    this.layers.forEach((l, k) => {
      matmul(this.A, H, this.n, this.n, l.nIn, l.Q);
      matmul(l.Q, l.W.w, this.n, l.nIn, l.nOut, l.S);
      const last = k === this.layers.length - 1;
      for (let i = 0; i < this.n; i++)
        for (let j = 0; j < l.nOut; j++) {
          const s = (l.S[i * l.nOut + j] += l.b.w[j]);
          l.H[i * l.nOut + j] = last ? s : Math.max(0, s);
        }
      H = l.H;
    });
    return H;
  }

  /** Cross-entropy media sui nodi etichettati; accumula i gradienti. */
  loss(labels: number[], train: number[], probs: Float32Array, withGrad: boolean): number {
    const Z = this.forward();
    const C = this.classes;
    const dZ = new Float32Array(this.n * C);
    for (let i = 0; i < this.n; i++) {
      let max = -Infinity;
      for (let c = 0; c < C; c++) max = Math.max(max, Z[i * C + c]);
      let sum = 0;
      for (let c = 0; c < C; c++) sum += probs[i * C + c] = Math.exp(Z[i * C + c] - max);
      for (let c = 0; c < C; c++) probs[i * C + c] /= sum;
    }
    let L = 0;
    for (const i of train) {
      L -= Math.log(Math.max(probs[i * C + labels[i]], 1e-12));
      for (let c = 0; c < C; c++) dZ[i * C + c] = (probs[i * C + c] - (c === labels[i] ? 1 : 0)) / train.length;
    }
    if (withGrad) this.backward(dZ);
    return L / train.length;
  }

  backward(dOut: Float32Array): void {
    let dS = dOut;
    for (let k = this.layers.length - 1; k >= 0; k--) {
      const l = this.layers[k];
      // dW = Qᵀ dS, db = somma delle righe di dS
      for (let t = 0; t < l.nIn; t++)
        for (let i = 0; i < this.n; i++) {
          const q = l.Q[i * l.nIn + t];
          if (q === 0) continue;
          for (let j = 0; j < l.nOut; j++) l.W.g[t * l.nOut + j] += q * dS[i * l.nOut + j];
        }
      for (let i = 0; i < this.n; i++) for (let j = 0; j < l.nOut; j++) l.b.g[j] += dS[i * l.nOut + j];
      if (k === 0) break;
      // dQ = dS Wᵀ, poi dH_prev = Âᵀ dQ (Â è simmetrica), poi attraverso la ReLU dello strato precedente
      const dQ = new Float32Array(this.n * l.nIn);
      for (let i = 0; i < this.n; i++)
        for (let t = 0; t < l.nIn; t++) {
          let s = 0;
          for (let j = 0; j < l.nOut; j++) s += dS[i * l.nOut + j] * l.W.w[t * l.nOut + j];
          dQ[i * l.nIn + t] = s;
        }
      const dH = matmul(this.A, dQ, this.n, this.n, l.nIn);
      const prev = this.layers[k - 1];
      for (let i = 0; i < dH.length; i++) if (prev.S[i] <= 0) dH[i] = 0;
      dS = dH;
    }
  }

  step(labels: number[], train: number[], probs: Float32Array, lr: number, weightDecay = 0): number {
    const L = this.loss(labels, train, probs, true);
    this.opt.step(lr, 1, Infinity, weightDecay);
    return L;
  }
}

/** Le due direzioni principali (PCA) di una matrice n × d, per disegnare gli embedding in 2D. */
export function pca2(M: Float32Array, n: number, d: number): Float32Array {
  const mean = new Float32Array(d);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mean[j] += M[i * d + j] / n;
  const X = new Float32Array(n * d);
  for (let i = 0; i < n * d; i++) X[i] = M[i] - mean[i % d];
  const cov = new Float32Array(d * d);
  for (let i = 0; i < n; i++) for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) cov[a * d + b] += X[i * d + a] * X[i * d + b];
  const comps: Float32Array[] = [];
  for (let c = 0; c < 2; c++) {
    let v = new Float32Array(d).map((_, j) => Math.sin(j * 1.3 + c * 2.1) + 1.1);
    for (let it = 0; it < 60; it++) {
      const w = new Float32Array(d);
      for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) w[a] += cov[a * d + b] * v[b];
      for (const p of comps) {
        let dot = 0;
        for (let j = 0; j < d; j++) dot += w[j] * p[j];
        for (let j = 0; j < d; j++) w[j] -= dot * p[j];
      }
      const norm = Math.hypot(...w) || 1;
      v = w.map((x) => x / norm);
    }
    comps.push(v);
  }
  const out = new Float32Array(n * 2);
  for (let i = 0; i < n; i++)
    for (let c = 0; c < 2; c++) {
      let s = 0;
      for (let j = 0; j < d; j++) s += X[i * d + j] * comps[c][j];
      out[i * 2 + c] = s;
    }
  return out;
}
