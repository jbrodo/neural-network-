/**
 * Un transformer minuscolo (solo decodificatore, come i GPT) che prevede il carattere successivo.
 *
 * 1. Ogni carattere diventa un vettore (embedding) a cui si somma un vettore di posizione.
 * 2. In ogni blocco l'ATTENZIONE lascia che ogni posizione guardi le precedenti:
 *    la query q della posizione t viene confrontata con le chiavi k di tutte le posizioni u ≤ t;
 *    i punteggi q·k/√d, passati per la softmax, dicono quanto prendere del valore v di ciascuna.
 *    Più "teste" fanno questo in parallelo, ognuna con le sue q, k, v.
 * 3. Poi una piccola rete densa (MLP) elabora ogni posizione da sola.
 *    Entrambi i passaggi sono preceduti da LayerNorm e sommati al flusso principale (connessione residua).
 * 4. Alla fine un livello lineare dà un punteggio per ogni carattere dell'alfabeto.
 */
import type { Rng } from '../util/random';
import { load, param, snapshot, softmax, type Param } from '../deep/core';
import { LayerNormCache, layerNorm, layerNormBack, linear, linearBack } from '../deep/ops';

export interface GptConfig {
  /** Lunghezza del contesto: quanti caratteri vede al massimo. */
  context: number;
  /** Dimensione dei vettori. */
  dim: number;
  heads: number;
  layers: number;
  seed: number;
}

interface Block {
  ln1g: Param;
  ln1b: Param;
  Wqkv: Param;
  bqkv: Param;
  Wo: Param;
  bo: Param;
  ln2g: Param;
  ln2b: Param;
  W1: Param;
  b1: Param;
  W2: Param;
  b2: Param;
}

/** Valori intermedi di un blocco, salvati per il passo all'indietro e per le visualizzazioni. */
interface BlockCache {
  x: Float32Array;
  a: Float32Array;
  ln1: LayerNormCache;
  qkv: Float32Array;
  /** att[h][t·n + u]: quanto la posizione t guarda la posizione u nella testa h. */
  att: Float32Array[];
  o: Float32Array;
  x2: Float32Array;
  b: Float32Array;
  ln2: LayerNormCache;
  m1: Float32Array;
  r: Float32Array;
  x3: Float32Array;
}

export class TinyGPT {
  readonly tok: Param;
  readonly pos: Param;
  readonly blocks: Block[] = [];
  readonly lnfg: Param;
  readonly lnfb: Param;
  readonly Wout: Param;
  readonly bout: Param;
  readonly dh: number;
  readonly hidden: number;

  // Valori dell'ultimo forward
  n = 0;
  idx: number[] = [];
  caches: BlockCache[] = [];
  private f = new Float32Array(0);
  private lnf = new LayerNormCache(0, 0);
  logits = new Float32Array(0);
  probs = new Float32Array(0);

  constructor(
    readonly V: number,
    readonly cfg: GptConfig,
    rng: Rng,
  ) {
    const { dim: d, heads, layers, context } = cfg;
    this.dh = d / heads;
    this.hidden = 4 * d;
    const std = 0.02 * Math.sqrt(64 / d);
    this.tok = param('tok', V * d, rng, 0.1);
    this.pos = param('pos', context * d, rng, 0.1);
    for (let l = 0; l < layers; l++) {
      this.blocks.push({
        ln1g: param('ln1g', d, null, 0, 1),
        ln1b: param('ln1b', d, null, 0),
        Wqkv: param('Wqkv', 3 * d * d, rng, Math.max(std, 1 / Math.sqrt(d))),
        bqkv: param('bqkv', 3 * d, null, 0),
        Wo: param('Wo', d * d, rng, 1 / Math.sqrt(d) / Math.sqrt(2 * layers)),
        bo: param('bo', d, null, 0),
        ln2g: param('ln2g', d, null, 0, 1),
        ln2b: param('ln2b', d, null, 0),
        W1: param('W1', this.hidden * d, rng, Math.sqrt(2 / d)),
        b1: param('b1', this.hidden, null, 0),
        W2: param('W2', d * this.hidden, rng, 1 / Math.sqrt(this.hidden) / Math.sqrt(2 * layers)),
        b2: param('b2', d, null, 0),
      });
    }
    this.lnfg = param('lnfg', d, null, 0, 1);
    this.lnfb = param('lnfb', d, null, 0);
    this.Wout = param('Wout', V * d, rng, 1 / Math.sqrt(d));
    this.bout = param('bout', V, null, 0);
  }

  params(): Param[] {
    return [
      this.tok,
      this.pos,
      ...this.blocks.flatMap((b) => [b.ln1g, b.ln1b, b.Wqkv, b.bqkv, b.Wo, b.bo, b.ln2g, b.ln2b, b.W1, b.b1, b.W2, b.b2]),
      this.lnfg,
      this.lnfb,
      this.Wout,
      this.bout,
    ];
  }
  snapshot(): Float32Array[] {
    return snapshot(this.params());
  }
  load(w: Float32Array[]): void {
    load(this.params(), w);
  }

  /**
   * Elabora la sequenza `idx` (al massimo `context` caratteri). Dopo la chiamata `probs[t·V + k]`
   * è la probabilità che dopo la posizione t venga il carattere k. Con i bersagli restituisce
   * la perdita media per posizione.
   */
  forward(idx: number[], targets?: number[]): number {
    const { V, dh } = this;
    const { dim: d, heads } = this.cfg;
    const n = idx.length;
    if (n > this.cfg.context) throw new Error('sequenza più lunga del contesto');
    this.n = n;
    this.idx = idx;
    let x: Float32Array = new Float32Array(n * d);
    for (let t = 0; t < n; t++) {
      for (let i = 0; i < d; i++) x[t * d + i] = this.tok.w[idx[t] * d + i] + this.pos.w[t * d + i];
    }
    const scale = 1 / Math.sqrt(dh);
    this.caches = this.blocks.map((B) => {
      const c: BlockCache = {
        x,
        a: new Float32Array(n * d),
        ln1: new LayerNormCache(n, d),
        qkv: new Float32Array(n * 3 * d),
        att: [],
        o: new Float32Array(n * d),
        x2: new Float32Array(n * d),
        b: new Float32Array(n * d),
        ln2: new LayerNormCache(n, d),
        m1: new Float32Array(n * this.hidden),
        r: new Float32Array(n * this.hidden),
        x3: new Float32Array(n * d),
      };
      layerNorm(x, n, d, B.ln1g.w, B.ln1b.w, c.a, c.ln1);
      linear(c.a, n, d, B.Wqkv.w, B.bqkv.w, 3 * d, c.qkv);
      // Attenzione causale: la posizione t guarda solo u ≤ t.
      for (let h = 0; h < heads; h++) {
        const att = new Float32Array(n * n);
        const row = new Float32Array(n);
        for (let t = 0; t < n; t++) {
          const q = t * 3 * d + h * dh;
          for (let u = 0; u <= t; u++) {
            const k = u * 3 * d + d + h * dh;
            let s = 0;
            for (let i = 0; i < dh; i++) s += c.qkv[q + i] * c.qkv[k + i];
            row[u] = s * scale;
          }
          softmax(row.subarray(0, t + 1), att.subarray(t * n, t * n + t + 1));
          for (let u = 0; u <= t; u++) {
            const p = att[t * n + u];
            const v = u * 3 * d + 2 * d + h * dh;
            for (let i = 0; i < dh; i++) c.o[t * d + h * dh + i] += p * c.qkv[v + i];
          }
        }
        c.att.push(att);
      }
      linear(c.o, n, d, B.Wo.w, B.bo.w, d, c.x2);
      for (let k = 0; k < n * d; k++) c.x2[k] += x[k];
      layerNorm(c.x2, n, d, B.ln2g.w, B.ln2b.w, c.b, c.ln2);
      linear(c.b, n, d, B.W1.w, B.b1.w, this.hidden, c.m1);
      for (let k = 0; k < c.m1.length; k++) c.r[k] = c.m1[k] > 0 ? c.m1[k] : 0;
      linear(c.r, n, this.hidden, B.W2.w, B.b2.w, d, c.x3);
      for (let k = 0; k < n * d; k++) c.x3[k] += c.x2[k];
      x = c.x3;
      return c;
    });
    this.f = new Float32Array(n * d);
    this.lnf = new LayerNormCache(n, d);
    layerNorm(x, n, d, this.lnfg.w, this.lnfb.w, this.f, this.lnf);
    this.logits = new Float32Array(n * V);
    linear(this.f, n, d, this.Wout.w, this.bout.w, V, this.logits);
    this.probs = new Float32Array(n * V);
    let loss = 0;
    for (let t = 0; t < n; t++) {
      softmax(this.logits.subarray(t * V, (t + 1) * V), this.probs.subarray(t * V, (t + 1) * V));
      if (targets) loss -= Math.log(Math.max(this.probs[t * V + targets[t]], 1e-12));
    }
    return loss / n;
  }

  /** Accumula nei gradienti dei parametri la derivata della perdita media dell'ultimo forward. */
  backward(targets: number[]): void {
    const { V, n, dh } = this;
    const { dim: d, heads } = this.cfg;
    const scale = 1 / Math.sqrt(dh);
    const dlogits = new Float32Array(n * V);
    for (let t = 0; t < n; t++) {
      for (let k = 0; k < V; k++) dlogits[t * V + k] = this.probs[t * V + k] / n;
      dlogits[t * V + targets[t]] -= 1 / n;
    }
    const df = new Float32Array(n * d);
    linearBack(this.f, n, d, this.Wout.w, V, dlogits, df, this.Wout.g, this.bout.g);
    let dx: Float32Array = new Float32Array(n * d);
    layerNormBack(df, n, d, this.lnfg.w, this.lnf, dx, this.lnfg.g, this.lnfb.g);

    for (let l = this.blocks.length - 1; l >= 0; l--) {
      const B = this.blocks[l];
      const c = this.caches[l];
      // MLP: x3 = x2 + W2·relu(W1·LN(x2))
      const dr = new Float32Array(n * this.hidden);
      linearBack(c.r, n, this.hidden, B.W2.w, d, dx, dr, B.W2.g, B.b2.g);
      for (let k = 0; k < dr.length; k++) if (c.m1[k] <= 0) dr[k] = 0;
      const db = new Float32Array(n * d);
      linearBack(c.b, n, d, B.W1.w, this.hidden, dr, db, B.W1.g, B.b1.g);
      const dx2 = dx.slice(); // dalla connessione residua
      layerNormBack(db, n, d, B.ln2g.w, c.ln2, dx2, B.ln2g.g, B.ln2b.g);
      // Proiezione dell'attenzione: x2 = x + Wo·o
      const dO = new Float32Array(n * d);
      linearBack(c.o, n, d, B.Wo.w, d, dx2, dO, B.Wo.g, B.bo.g);
      // Attenzione
      const dqkv = new Float32Array(n * 3 * d);
      const datt = new Float32Array(n);
      for (let h = 0; h < heads; h++) {
        const att = c.att[h];
        for (let t = 0; t < n; t++) {
          const dOt = t * d + h * dh;
          let dot = 0;
          for (let u = 0; u <= t; u++) {
            const v = u * 3 * d + 2 * d + h * dh;
            const p = att[t * n + u];
            let s = 0;
            for (let i = 0; i < dh; i++) {
              s += dO[dOt + i] * c.qkv[v + i];
              dqkv[v + i] += p * dO[dOt + i];
            }
            datt[u] = s;
            dot += p * s;
          }
          const q = t * 3 * d + h * dh;
          for (let u = 0; u <= t; u++) {
            const ds = att[t * n + u] * (datt[u] - dot) * scale;
            if (ds === 0) continue;
            const k = u * 3 * d + d + h * dh;
            for (let i = 0; i < dh; i++) {
              dqkv[q + i] += ds * c.qkv[k + i];
              dqkv[k + i] += ds * c.qkv[q + i];
            }
          }
        }
      }
      const da = new Float32Array(n * d);
      linearBack(c.a, n, d, B.Wqkv.w, 3 * d, dqkv, da, B.Wqkv.g, B.bqkv.g);
      layerNormBack(da, n, d, B.ln1g.w, c.ln1, dx2, B.ln1g.g, B.ln1b.g);
      dx = dx2;
    }
    for (let t = 0; t < n; t++) {
      for (let i = 0; i < d; i++) {
        this.tok.g[this.idx[t] * d + i] += dx[t * d + i];
        this.pos.g[t * d + i] += dx[t * d + i];
      }
    }
  }
}
