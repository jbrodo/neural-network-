import { describe, expect, it } from 'vitest';
import { Adam, sigmoidBCE, softmaxCrossEntropy, zeroGrad, type Param } from '../src/deep/core';
import { StackBuilder, type Sequential } from '../src/deep/layers';
import { buildCnn } from '../src/cnn/model';
import { Autoencoder } from '../src/autoencoder/model';
import { createRng } from '../src/util/random';

/** Confronta i gradienti analitici di `params` con quelli numerici di `loss`. */
export function gradCheck(params: Param[], loss: () => number, backward: () => void, maxPerParam = 40, eps = 1e-2): void {
  for (const p of params) p.g.fill(0);
  backward();
  for (const p of params) {
    const n = Math.min(p.w.length, maxPerParam);
    for (let s = 0; s < n; s++) {
      const k = Math.floor((s * p.w.length) / n);
      const orig = p.w[k];
      p.w[k] = orig + eps;
      const up = loss();
      p.w[k] = orig - eps;
      const down = loss();
      p.w[k] = orig;
      const numeric = (up - down) / (2 * eps);
      expect(Math.abs(p.g[k] - numeric), `${p.name}[${k}]`).toBeLessThan(3e-3 + 3e-2 * Math.abs(numeric));
    }
  }
}

function randomInput(n: number, seed: number): Float32Array {
  const rng = createRng(seed);
  return Float32Array.from({ length: n }, () => rng());
}

describe('strati profondi: gradient check', () => {
  it('conv → tanh → pool → conv → sigmoide → denso con softmax', () => {
    const rng = createRng(3);
    const net = new StackBuilder([2, 9, 9], rng).conv(3, 3).act('tanh').pool().conv(2, 2).act('sigmoid').dense(4, 1).build();
    const x = randomInput(2 * 81, 5);
    const probs = new Float32Array(4);
    const d = new Float32Array(4);
    gradCheck(
      net.params(),
      () => softmaxCrossEntropy(net.forward(x), 2, probs, null),
      () => {
        softmaxCrossEntropy(net.forward(x), 2, probs, d);
        net.backward(d);
      },
    );
  });

  it('autoencoder con entropia binaria', () => {
    const ae = new Autoencoder({ hidden1: 6, hidden2: 4, activation: 'tanh', seed: 0 }, createRng(1));
    const x = randomInput(784, 9);
    const probs = new Float32Array(784);
    const d = new Float32Array(784);
    const loss = () => sigmoidBCE(ae.decoder.forward(ae.encoder.forward(x)), x, probs, null) * 784;
    gradCheck(ae.params(), loss, () => {
      sigmoidBCE(ae.decoder.forward(ae.encoder.forward(x)), x, probs, d);
      ae.encoder.backward(ae.decoder.backward(d));
    });
  });

  it('la CNN per MNIST ha le forme attese', () => {
    const net = buildCnn({ filters1: 6, kernel1: 5, filters2: 12, seed: 0 }, createRng(0));
    expect(net.layers.map((l) => l.outShape.join('×'))).toEqual(['6×24×24', '6×24×24', '6×12×12', '12×10×10', '12×10×10', '12×5×5', '10×1×1']);
  });
});

describe('allenamento di una piccola CNN', () => {
  it('distingue sbarre orizzontali da verticali', () => {
    const rng = createRng(11);
    const net: Sequential = new StackBuilder([1, 8, 8], rng).conv(4, 3).act('relu').pool().dense(2, 1).build();
    const opt = new Adam(net.params());
    const make = (label: number) => {
      const img = new Float32Array(64);
      const at = 1 + Math.floor(rng() * 6);
      for (let t = 0; t < 8; t++) img[label === 0 ? at * 8 + t : t * 8 + at] = 1;
      for (let k = 0; k < 64; k++) img[k] += 0.2 * rng();
      return img;
    };
    const probs = new Float32Array(2);
    const d = new Float32Array(2);
    zeroGrad(net.params());
    for (let step = 0; step < 150; step++) {
      for (let b = 0; b < 8; b++) {
        const y = b % 2;
        softmaxCrossEntropy(net.forward(make(y)), y, probs, d);
        net.backward(d);
      }
      opt.step(0.01, 8);
    }
    let correct = 0;
    for (let n = 0; n < 100; n++) {
      const y = n % 2;
      softmaxCrossEntropy(net.forward(make(y)), y, probs, null);
      if ((probs[1] > probs[0] ? 1 : 0) === y) correct++;
    }
    expect(correct).toBeGreaterThan(95);
  });
});
