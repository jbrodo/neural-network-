/**
 * Attacchi avversari su una rete che classifica immagini 28 × 28 con pixel in [0, 1].
 * L'idea: invece di cambiare i pesi per ridurre l'errore, si cambiano i pixel per aumentarlo,
 * usando lo stesso gradiente della backpropagation, ma rispetto all'ingresso.
 */
import { softmax, softmaxCrossEntropy, zeroGrad } from '../deep/core';
import type { Sequential } from '../deep/layers';
import type { Rng } from '../util/random';

export interface AttackOptions {
  /** Massima variazione di ogni pixel (norma L∞). */
  eps: number;
  /** Classe che si vuole far dire alla rete; -1 = basta che sbagli. */
  target: number;
  /** Solo PGD: numero di passi. */
  steps: number;
}

/** Gradiente della cross-entropy rispetto ai pixel, per la classe `cls`. Restituisce anche le probabilità. */
export function lossGradient(net: Sequential, x: Float32Array, cls: number): { grad: Float32Array; probs: Float32Array; loss: number } {
  const logits = net.forward(x);
  const probs = new Float32Array(logits.length);
  const dlogits = new Float32Array(logits.length);
  const loss = softmaxCrossEntropy(logits, cls, probs, dlogits, 1);
  const grad = net.backward(dlogits).slice();
  zeroGrad(net.params());
  return { grad, probs, loss };
}

export function predict(net: Sequential, x: Float32Array): Float32Array {
  const probs = new Float32Array(10);
  softmax(net.forward(x), probs);
  return probs;
}

export const argmax = (v: ArrayLike<number>): number => {
  let b = 0;
  for (let k = 1; k < v.length; k++) if (v[k] > v[b]) b = k;
  return b;
};

/** Riporta `adv` dentro la palla di raggio eps attorno a x e dentro [0, 1]. */
function project(adv: Float32Array, x: Float32Array, eps: number): void {
  for (let k = 0; k < x.length; k++) adv[k] = Math.min(1, Math.max(0, Math.min(x[k] + eps, Math.max(x[k] - eps, adv[k]))));
}

/**
 * Un passo di ampiezza `alpha` nella direzione del segno del gradiente:
 * in salita sulla perdita della classe vera (attacco semplice) o in discesa su quella del bersaglio.
 */
function signStep(net: Sequential, adv: Float32Array, label: number, target: number, alpha: number): void {
  const targeted = target >= 0;
  const { grad } = lossGradient(net, adv, targeted ? target : label);
  const dir = targeted ? -1 : 1;
  for (let k = 0; k < adv.length; k++) adv[k] += dir * alpha * Math.sign(grad[k]);
}

/** Fast Gradient Sign Method (Goodfellow et al., 2015): un solo passo lungo quanto ε. */
export function fgsm(net: Sequential, x: Float32Array, label: number, o: AttackOptions): Float32Array {
  const adv = x.slice();
  signStep(net, adv, label, o.target, o.eps);
  project(adv, x, o.eps);
  return adv;
}

/** Projected Gradient Descent (Madry et al., 2018): tanti passi piccoli, riproiettando ogni volta. */
export function pgd(net: Sequential, x: Float32Array, label: number, o: AttackOptions): Float32Array {
  const adv = x.slice();
  const alpha = (2.5 * o.eps) / o.steps;
  for (let s = 0; s < o.steps; s++) {
    signStep(net, adv, label, o.target, alpha);
    project(adv, x, o.eps);
  }
  return adv;
}

/** Termine di paragone: rumore casuale ±ε della stessa ampiezza, ma in direzioni a caso. */
export function randomNoise(x: Float32Array, eps: number, rng: Rng): Float32Array {
  const adv = x.slice();
  for (let k = 0; k < adv.length; k++) adv[k] += rng() < 0.5 ? -eps : eps;
  project(adv, x, eps);
  return adv;
}

export type AttackName = 'fgsm' | 'pgd' | 'noise';
