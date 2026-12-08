import { describe, expect, it } from 'vitest';
import { Adam, sigmoidBCE, softmaxCrossEntropy, zeroGrad } from '../src/deep/core';
import { StackBuilder, type Sequential } from '../src/deep/layers';
import { buildCnn } from '../src/cnn/model';
import { Autoencoder } from '../src/autoencoder/model';
import { createRng } from '../src/util/random';
import { gradCheck } from './gradcheck';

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

describe('rete a batch con regolarizzazione', () => {
  for (const batchNorm of [false, true]) {
    it(`gradient check${batchNorm ? ' con batch norm' : ''}`, async () => {
      const { BatchMLP } = await import('../src/deep/batch');
      const net = new BatchMLP([2, 5, 4, 1], { dropout: 0, batchNorm }, createRng(8));
      // Bias a zero e un esempio con tutti i neuroni spenti darebbero z = 0 esatto, proprio sullo spigolo della ReLU.
      for (const p of net.params()) if (p.name === 'b') p.w.fill(0.1);
      const n = 6;
      const X = randomInput(n * 2, 3).map((v) => v * 2 - 1);
      const y = [0, 1, 1, 0, 1, 0];
      const lossOf = () => {
        const out = net.forward(X, n, true);
        let l = 0;
        for (let t = 0; t < n; t++) l += Math.log1p(Math.exp(-Math.abs(out[t]))) + Math.max(out[t], 0) - out[t] * y[t];
        return l;
      };
      gradCheck(net.params(), lossOf, () => {
        const out = net.forward(X, n, true);
        net.backward(out.map((z, t) => 1 / (1 + Math.exp(-z)) - y[t]));
      }, 40, 2e-3);
    });
  }
});
