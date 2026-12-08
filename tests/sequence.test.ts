import { describe, expect, it } from 'vitest';
import { Adam } from '../src/deep/core';
import { CharRNN } from '../src/rnn/model';
import { TinyGPT } from '../src/transformer/model';
import { createRng } from '../src/util/random';
import { gradCheck } from './deep.test';

describe('RNN', () => {
  it('BPTT coincide con il gradiente numerico', () => {
    const rnn = new CharRNN(5, 6, createRng(2));
    const xs = [0, 3, 1, 4, 2, 2];
    const ys = [3, 1, 4, 2, 2, 0];
    const h0 = Float32Array.from({ length: 6 }, (_, i) => 0.1 * i - 0.2);
    gradCheck(
      rnn.params(),
      () => rnn.forward(xs, h0, ys),
      () => {
        rnn.forward(xs, h0, ys);
        rnn.backward();
      },
    );
  });

  it('il gradiente dell\'ultimo errore si attenua andando indietro nel tempo', () => {
    const rnn = new CharRNN(4, 16, createRng(5));
    for (const p of [rnn.Whh]) for (let k = 0; k < p.w.length; k++) p.w[k] *= 0.5;
    const xs = Array.from({ length: 30 }, (_, t) => t % 4);
    rnn.forward(xs, new Float32Array(16), xs);
    const norms = rnn.backward(true);
    expect(norms[0]).toBeLessThan(norms[29] * 0.01);
  });

  it('impara a ripetere una sequenza', () => {
    const rnn = new CharRNN(4, 16, createRng(1));
    const opt = new Adam(rnn.params());
    const seq = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0];
    let loss = 0;
    for (let s = 0; s < 300; s++) {
      loss = rnn.forward(seq.slice(0, -1), new Float32Array(16), seq.slice(1)) / 12;
      rnn.backward();
      opt.step(0.01, 1, 5);
    }
    expect(loss).toBeLessThan(0.05);
  });
});

describe('Transformer', () => {
  // Passi piccoli: LayerNorm è molto curva e le ReLU hanno uno spigolo in 0.
  for (const [layers, heads, eps] of [
    [1, 2, 2e-3],
    [2, 1, 4e-4],
  ]) {
    it(`coincide con il gradiente numerico (${layers} blocchi, ${heads} teste)`, () => {
      const gpt = new TinyGPT(6, { context: 5, dim: 8, heads, layers, seed: 0 }, createRng(4));
      const idx = [1, 4, 0, 5, 2];
      const tg = [4, 0, 5, 2, 3];
      gradCheck(
        gpt.params(),
        () => gpt.forward(idx, tg),
        () => {
          gpt.forward(idx, tg);
          gpt.backward(tg);
        },
        24,
        eps,
      );
    });
  }

  it("l'attenzione è causale e ogni riga somma a 1", () => {
    const gpt = new TinyGPT(6, { context: 6, dim: 8, heads: 2, layers: 1, seed: 0 }, createRng(4));
    gpt.forward([1, 2, 3, 4, 5, 0]);
    const att = gpt.caches[0].att[1];
    for (let t = 0; t < 6; t++) {
      let sum = 0;
      for (let u = 0; u < 6; u++) {
        if (u > t) expect(att[t * 6 + u]).toBe(0);
        sum += att[t * 6 + u];
      }
      expect(sum).toBeCloseTo(1, 5);
    }
  });

  it('impara a copiare il carattere visto due posizioni prima', () => {
    // Serve l'attenzione: il carattere da prevedere dipende dalla posizione t−1.
    const rng = createRng(3);
    const gpt = new TinyGPT(5, { context: 8, dim: 16, heads: 2, layers: 1, seed: 0 }, rng);
    const opt = new Adam(gpt.params());
    const make = () => {
      const a = Array.from({ length: 9 }, () => Math.floor(rng() * 5));
      for (let t = 2; t < 9; t++) a[t] = a[t - 2];
      return a;
    };
    let loss = 0;
    for (let s = 0; s < 400; s++) {
      loss = 0;
      for (let b = 0; b < 4; b++) {
        const a = make();
        const tg = a.slice(1);
        loss += gpt.forward(a.slice(0, 8), tg) / 4;
        gpt.backward(tg);
      }
      opt.step(0.01, 4);
    }
    // Le prime due posizioni sono imprevedibili (log 5 ≈ 1.6 ciascuna su 8): il resto deve essere quasi esatto.
    expect(loss).toBeLessThan(0.5);
  });
});
