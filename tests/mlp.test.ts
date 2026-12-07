import { describe, expect, it } from 'vitest';
import { MLP, binaryCrossEntropy } from '../src/nn/mlp';
import { Trainer, evaluate } from '../src/nn/trainer';
import { generate, split } from '../src/data/datasets';
import type { ActivationName } from '../src/nn/activations';
import { createRng } from '../src/util/random';

/**
 * Gradient check: confronta i gradienti della backpropagation con quelli
 * numerici (L(w + ε) − L(w − ε)) / 2ε. Se coincidono, la matematica è giusta.
 */
describe('backpropagation', () => {
  const activations: ActivationName[] = ['tanh', 'sigmoid', 'linear', 'relu'];
  for (const act of activations) {
    it(`coincide con il gradiente numerico (${act})`, () => {
      const rng = createRng(42);
      const net = new MLP([2, 3, 2, 1], act, rng);
      const x = [0.3, -0.7];
      const y = 1;
      const loss = () => binaryCrossEntropy(net.predict(x), y);

      const grads = net.createGradients();
      net.backward(net.forward(x), y, grads, net.createDeltas());

      const eps = 1e-2;
      net.layers.forEach((layer, l) => {
        for (const [params, analytic] of [
          [layer.W, grads.W[l]],
          [layer.b, grads.b[l]],
        ] as const) {
          for (let k = 0; k < params.length; k++) {
            const orig = params[k];
            params[k] = orig + eps;
            const up = loss();
            params[k] = orig - eps;
            const down = loss();
            params[k] = orig;
            const numeric = (up - down) / (2 * eps);
            expect(Math.abs(analytic[k] - numeric)).toBeLessThan(2e-3 + 2e-2 * Math.abs(numeric));
          }
        }
      });
    });
  }
});

describe('allenamento', () => {
  it('impara lo XOR', () => {
    const rng = createRng(7);
    const { train, test } = split(generate('xor', 400, 0, rng), 0.5);
    const net = new MLP([2, 4, 4, 1], 'tanh', rng);
    const trainer = new Trainer(net, train, { learningRate: 0.03, batchSize: 10, optimizer: 'adam', l2: 0 }, rng);
    const before = evaluate(net, test).loss;
    for (let e = 0; e < 150; e++) trainer.runEpoch();
    const after = evaluate(net, test);
    expect(after.loss).toBeLessThan(before);
    expect(after.accuracy).toBeGreaterThan(0.9);
  });

  it('con SGD separa due nuvole anche senza strati nascosti', () => {
    const rng = createRng(3);
    const { train, test } = split(generate('gauss', 200, 0, rng), 0.5);
    const net = new MLP([2, 1], 'tanh', rng);
    const trainer = new Trainer(net, train, { learningRate: 0.1, batchSize: 10, optimizer: 'sgd', l2: 0 }, rng);
    for (let e = 0; e < 30; e++) trainer.runEpoch();
    expect(evaluate(net, test).accuracy).toBeGreaterThan(0.95);
  });
});

describe('dataset', () => {
  it('genera classi bilanciate e divide train/test', () => {
    for (const name of ['circle', 'xor', 'gauss', 'spiral', 'moons'] as const) {
      const d = generate(name, 300, 0.1, createRng(1));
      expect(d.n).toBe(300);
      expect(d.x.length).toBe(600);
      const ones = d.y.reduce((s, v) => s + v, 0);
      expect(ones).toBeGreaterThan(100);
      expect(ones).toBeLessThan(200);
      const { train, test } = split(d, 0.7);
      expect(train.n + test.n).toBe(300);
      expect(train.n).toBe(210);
    }
  });

  it('a parità di seme produce gli stessi dati', () => {
    const a = generate('spiral', 100, 0.2, createRng(5));
    const b = generate('spiral', 100, 0.2, createRng(5));
    expect(Array.from(a.x)).toEqual(Array.from(b.x));
  });
});

describe('passo per passo', async () => {
  const { StepThrough } = await import('../src/nn/stepper');
  it('ha le fasi nell\'ordine giusto e aggiorna come SGD con batch 1', () => {
    const rng = createRng(11);
    const net = new MLP([2, 3, 2, 1], 'tanh', rng);
    const weights = net.layers.map((l) => ({ W: l.W.slice(), b: l.b.slice() }));
    const st = new StepThrough([2, 3, 2, 1], 'tanh', weights, [0.4, -0.2], 1, 0.5);
    expect(st.phases.map((p) => p.kind + ('layer' in p ? p.layer : ''))).toEqual([
      'forward1', 'forward2', 'forward3', 'loss', 'backward3', 'backward2', 'backward1', 'update',
    ]);
    expect(st.prediction).toBeCloseTo(net.predict([0.4, -0.2]), 6);
    // Stesso aggiornamento del Trainer con un solo esempio e SGD
    const data = { n: 1, dim: 2, x: new Float32Array([0.4, -0.2]), y: new Float32Array([1]) };
    const tr = new Trainer(net, data, { learningRate: 0.5, batchSize: 1, optimizer: 'sgd', l2: 0 }, rng);
    tr.step();
    net.layers.forEach((l, i) => {
      Array.from(l.W).forEach((w, k) => expect(st.updated[i].W[k]).toBeCloseTo(w, 5));
      Array.from(l.b).forEach((b, k) => expect(st.updated[i].b[k]).toBeCloseTo(b, 5));
    });
    expect(binaryCrossEntropy(net.predict([0.4, -0.2]), 1)).toBeLessThan(st.loss);
  });
});

describe('softmax a più classi', () => {
  it('backpropagation coincide con il gradiente numerico', () => {
    const rng = createRng(5);
    const net = new MLP([3, 4, 3], 'relu', rng);
    const x = [0.5, -0.3, 0.8];
    const y = 2;
    const loss = () => net.lossOf(net.output(x), y);
    const grads = net.createGradients();
    net.backward(net.forward(x), y, grads, net.createDeltas());
    const eps = 1e-2;
    net.layers.forEach((layer, l) => {
      for (let k = 0; k < layer.W.length; k++) {
        const orig = layer.W[k];
        layer.W[k] = orig + eps;
        const up = loss();
        layer.W[k] = orig - eps;
        const down = loss();
        layer.W[k] = orig;
        const numeric = (up - down) / (2 * eps);
        expect(Math.abs(grads.W[l][k] - numeric)).toBeLessThan(2e-3 + 2e-2 * Math.abs(numeric));
      }
    });
    const out = net.output(x);
    expect(out.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 5);
  });

  it('impara tre nuvole', () => {
    const rng = createRng(9);
    const n = 300;
    const x = new Float32Array(n * 2);
    const yv = new Float32Array(n);
    const centers = [[0.6, 0], [-0.4, 0.5], [-0.4, -0.5]];
    for (let i = 0; i < n; i++) {
      const c = i % 3;
      yv[i] = c;
      x[2 * i] = centers[c][0] + (rng() - 0.5) * 0.4;
      x[2 * i + 1] = centers[c][1] + (rng() - 0.5) * 0.4;
    }
    const data = { n, dim: 2, x, y: yv };
    const net = new MLP([2, 8, 3], 'tanh', rng);
    const tr = new Trainer(net, data, { learningRate: 0.01, batchSize: 16, optimizer: 'adam', l2: 0 }, rng);
    for (let e = 0; e < 40; e++) tr.runEpoch();
    expect(evaluate(net, data).accuracy).toBeGreaterThan(0.95);
  });
});

describe('regressione', () => {
  it('backpropagation coincide con il gradiente numerico', () => {
    const rng = createRng(21);
    const net = new MLP([1, 6, 4, 1], 'tanh', rng, { regression: true });
    const x = [0.37];
    const y = -0.8;
    const loss = () => net.lossOf(net.output(x), y);
    const grads = net.createGradients();
    net.backward(net.forward(x), y, grads, net.createDeltas());
    const eps = 1e-2;
    net.layers.forEach((layer, l) => {
      for (let k = 0; k < layer.W.length; k++) {
        const orig = layer.W[k];
        layer.W[k] = orig + eps;
        const up = loss();
        layer.W[k] = orig - eps;
        const down = loss();
        layer.W[k] = orig;
        const numeric = (up - down) / (2 * eps);
        expect(Math.abs(grads.W[l][k] - numeric)).toBeLessThan(2e-3 + 2e-2 * Math.abs(numeric));
      }
    });
  });

  it('impara una sinusoide', () => {
    const rng = createRng(4);
    const n = 100;
    const x = Float32Array.from({ length: n }, (_, i) => -1 + (2 * i) / (n - 1));
    const y = x.map((v) => Math.sin(Math.PI * v));
    const data = { n, dim: 1, x, y };
    const net = new MLP([1, 16, 16, 1], 'tanh', rng, { regression: true });
    const tr = new Trainer(net, data, { learningRate: 0.01, batchSize: 16, optimizer: 'adam', l2: 0 }, rng);
    for (let e = 0; e < 300; e++) tr.runEpoch();
    expect(evaluate(net, data).loss).toBeLessThan(0.005);
  });
});

describe('iris', async () => {
  const { IRIS } = await import('../src/iris/data');
  it('ha 150 fiori, 50 per specie', () => {
    expect(IRIS.length).toBe(150);
    for (let s = 0; s < 3; s++) expect(IRIS.filter((r) => r[4] === s).length).toBe(50);
  });
});
