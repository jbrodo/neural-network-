import { describe, expect, it } from 'vitest';
import { createRng } from '../src/util/random';
import { generate } from '../src/data/datasets';
import { EarlyStopper, foldOf, foldSplit, meanStd, subset } from '../src/validation/experiments';
import { fitTemperature, nll, reliability } from '../src/calibration/calib';
import { Gcn, blockModel, hops, normalizedAdjacency, pca2 } from '../src/gnn/gcn';
import { gradCheck } from './gradcheck';

describe('validazione', () => {
  it('k-fold: ogni esempio fa da validazione una volta sola', () => {
    const fold = foldOf(23, 5, createRng(1));
    const seen = new Array(23).fill(0);
    for (let f = 0; f < 5; f++) {
      const { train, val } = foldSplit(fold, f);
      expect(train.length + val.length).toBe(23);
      expect(val.length).toBeGreaterThanOrEqual(4);
      for (const i of val) seen[i]++;
      for (const i of val) expect(train).not.toContain(i);
    }
    expect(seen.every((c) => c === 1)).toBe(true);
  });

  it('subset copia gli esempi giusti', () => {
    const d = generate('moons', 10, 0.1, createRng(2));
    const s = subset(d, [3, 7]);
    expect(s.n).toBe(2);
    expect([s.x[0], s.x[1], s.y[0]]).toEqual([d.x[6], d.x[7], d.y[3]]);
    expect([s.x[2], s.x[3], s.y[1]]).toEqual([d.x[14], d.x[15], d.y[7]]);
  });

  it('early stopping ricorda il minimo e rispetta la pazienza', () => {
    const es = new EarlyStopper(2);
    [1, 0.8, 0.6, 0.7, 0.65].forEach((v, k) => es.update(k * 10, v));
    expect(es.bestStep).toBe(20);
    expect(es.best).toBeCloseTo(0.6);
    expect(es.shouldStop).toBe(true);
    expect(meanStd([1, 2, 3]).mean).toBe(2);
    expect(meanStd([1, 2, 3]).std).toBeCloseTo(1);
  });
});

describe('calibrazione', () => {
  // Logit di una rete "troppo sicura": giusta al 70% ma con fiducia ~99%.
  const n = 2000;
  const C = 3;
  const rng = createRng(4);
  const logits = new Float32Array(n * C);
  const labels = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    labels[i] = Math.floor(rng() * C);
    const guess = rng() < 0.7 ? labels[i] : (labels[i] + 1) % C;
    logits[i * C + guess] = 5;
  }

  it('ECE grande per una rete troppo sicura, piccolo dopo il temperature scaling', () => {
    const before = reliability(logits, labels, C, 1);
    expect(before.accuracy).toBeGreaterThan(0.65);
    expect(before.ece).toBeGreaterThan(0.2);
    const T = fitTemperature(logits, labels, C);
    expect(T).toBeGreaterThan(1.5);
    const after = reliability(logits, labels, C, T);
    expect(after.ece).toBeLessThan(0.05);
    expect(after.accuracy).toBe(before.accuracy);
    expect(nll(logits, labels, C, T)).toBeLessThan(nll(logits, labels, C, 1));
  });
});

describe('GCN', () => {
  it('gradienti corretti', () => {
    const g = blockModel(2, 5, 0.6, 0.1, createRng(5));
    const A = normalizedAdjacency(g);
    const X = new Float32Array(10 * 3).map((_, i) => Math.sin(i * 0.7));
    const net = new Gcn(A, X, 10, 3, [6, 2], createRng(6));
    net.layers.forEach((l) => l.b.w.fill(0.1));
    const probs = new Float32Array(20);
    const train = [0, 2, 5, 8];
    gradCheck(net.params(), () => net.loss(g.community, train, probs, false), () => net.loss(g.community, train, probs, true), 40, 1e-3);
  });

  it('con pochi nodi etichettati la GCN batte un MLP che non vede gli archi', () => {
    const g = blockModel(3, 20, 0.3, 0.02, createRng(7));
    const n = g.n;
    const X = new Float32Array(n * n);
    for (let i = 0; i < n; i++) X[i * n + i] = 1;
    const train = [0, 1, 20, 21, 40, 41];
    const acc = (useGraph: boolean) => {
      const net = new Gcn(normalizedAdjacency(g, useGraph), X, n, n, [16, 3], createRng(8));
      const probs = new Float32Array(n * 3);
      for (let s = 0; s < 200; s++) net.step(g.community, train, probs, 0.01);
      net.loss(g.community, train, probs, false);
      let ok = 0;
      for (let i = 0; i < n; i++) {
        const p = probs.subarray(i * 3, i * 3 + 3);
        if (p.indexOf(Math.max(...p)) === g.community[i]) ok++;
      }
      return ok / n;
    };
    expect(acc(true)).toBeGreaterThan(0.85);
    expect(acc(false)).toBeLessThan(0.6);
  });

  it('hops e PCA', () => {
    const g = { n: 4, community: [0, 0, 0, 0], edges: [[0, 1], [1, 2]] as [number, number][] };
    expect(hops(g, 0)).toEqual([0, 1, 2, Infinity]);
    const M = new Float32Array([0, 0, 0, 2, 0, 0, 4, 0, 0, 6, 0, 0]);
    const p = pca2(M, 4, 3);
    expect(Math.abs(p[6] - p[0])).toBeCloseTo(6, 4);
  });
});

import { Bpe, SPACE, encode, pretokenize } from '../src/bpe/bpe';
describe('BPE', () => {
  it('pretokenize separa parole, punteggiatura e spazi', () => {
    expect(pretokenize("chi va piano, l'aspetti.\nnuovo")).toEqual([`${SPACE}chi`, `${SPACE}va`, `${SPACE}piano`, ',', `${SPACE}l'aspetti`, '.', '\n', `${SPACE}nuovo`]);
  });

  it('fonde la coppia più frequente e riduce i token', () => {
    const bpe = new Bpe('aaab aaab aaab ab');
    const before = bpe.tokenCount();
    const m = bpe.step()!;
    expect(m.a + m.b).toBe('aa');
    expect(bpe.tokenCount()).toBeLessThan(before);
    while (bpe.step());
    // alla fine ogni parola ripetuta è un token solo
    expect(encode('aaab', bpe.merges)).toEqual([`${SPACE}aaab`]);
    expect(bpe.vocab.has(`${SPACE}aaab`)).toBe(true);
  });

  it('encode su testo nuovo usa solo le fusioni imparate', () => {
    const bpe = new Bpe('chi va piano va sano e va lontano');
    for (let k = 0; k < 10; k++) bpe.step();
    const toks = encode('chi va lontano', bpe.merges);
    expect(toks.join('')).toBe(`${SPACE}chi${SPACE}va${SPACE}lontano`);
    expect(toks.length).toBeLessThan('chi va lontano'.length);
  });
});

import { buildCnn } from '../src/cnn/model';
import { activationMax, integratedGradients, makeBaseline, topActivating } from '../src/interp/methods';
describe('interpretabilità', () => {
  const net = buildCnn({ filters1: 4, kernel1: 5, filters2: 6, seed: 1 }, createRng(1));
  const rng = createRng(2);
  const x = new Float32Array(784).map(() => (rng() < 0.2 ? rng() : 0));

  it('Integrated Gradients rispetta la completezza', () => {
    const r = integratedGradients(net, x, makeBaseline('nero', x, rng), 3, 64);
    expect(Math.abs(r.sum - r.delta)).toBeLessThan(0.05 * Math.abs(r.delta) + 0.02);
    expect(r.path.length).toBe(21);
  });

  it('la massimizzazione fa crescere la classe scelta', () => {
    const start = new Float32Array(784).fill(0.1);
    const before = net.forward(start)[7];
    const img = activationMax(net, { kind: 'class', index: 7 }, createRng(3), 60);
    expect(net.forward(img)[7]).toBeGreaterThan(before);
    expect(Math.min(...img)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...img)).toBeLessThanOrEqual(1);
  });

  it('topActivating ordina per attivazione', () => {
    const imgs = new Uint8Array(784 * 12).map(() => Math.floor(rng() * 256));
    const top = topActivating(net, imgs, 12, 4, 3);
    expect(top.length).toBe(6);
    for (const list of top) {
      expect(list.length).toBe(3);
      expect(list[0].value).toBeGreaterThanOrEqual(list[2].value);
    }
  });
});
