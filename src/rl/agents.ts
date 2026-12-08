/**
 * Due agenti che imparano Q(s, a): quanto vale, da ora in poi, fare l'azione a nello stato s.
 * Entrambi usano la stessa idea (Q-learning): dopo ogni passo confrontano la stima Q(s, a) con
 * r + γ · max Q(s', ·), cioè la ricompensa appena presa più il valore del posto in cui si è arrivati.
 */
import { Adam, zeroGrad } from '../deep/core';
import { StackBuilder, type Sequential } from '../deep/layers';
import type { Rng } from '../util/random';

export interface Agent {
  q(s: number): Float32Array;
  /** Impara da una transizione (s, a, r, s', fine). */
  learn(s: number, a: number, r: number, next: number, done: boolean): void;
}

export interface QParams {
  gamma: number;
  alpha: number;
  learningRate: number;
}

/** Una tabella con un numero per ogni coppia (stato, azione). */
export class TableAgent implements Agent {
  readonly Q: Float32Array;
  constructor(
    readonly nStates: number,
    private readonly p: QParams,
  ) {
    this.Q = new Float32Array(nStates * 4);
  }
  q(s: number): Float32Array {
    return this.Q.subarray(s * 4, s * 4 + 4);
  }
  learn(s: number, a: number, r: number, next: number, done: boolean): void {
    const target = done ? r : r + this.p.gamma * Math.max(...this.q(next));
    this.Q[s * 4 + a] += this.p.alpha * (target - this.Q[s * 4 + a]);
  }
}

/**
 * Una rete neurale al posto della tabella (l'idea del Deep Q-Network): riceve la posizione e restituisce
 * i 4 valori Q. Impara da un archivio di esperienze passate scelte a caso (experience replay) e usa una
 * copia «congelata» di sé per calcolare i bersagli, aggiornata ogni tanto, per non inseguire la propria coda.
 */
export class NetAgent implements Agent {
  readonly net: Sequential;
  private readonly target: Sequential;
  private readonly opt: Adam;
  private readonly memory: [number, number, number, number, boolean][] = [];
  private readonly x: Float32Array;
  private updates = 0;
  private readonly d = new Float32Array(4);

  constructor(
    readonly nStates: number,
    private readonly p: QParams,
    private readonly rng: Rng,
  ) {
    const make = () => new StackBuilder([nStates, 1, 1], rng).dense(32).act('relu').dense(4, 1).build();
    this.net = make();
    this.target = make();
    this.sync();
    this.opt = new Adam(this.net.params());
    this.x = new Float32Array(nStates);
  }

  private sync(): void {
    const src = this.net.params();
    this.target.params().forEach((p, i) => p.w.set(src[i].w));
  }

  private input(s: number): Float32Array {
    this.x.fill(0);
    this.x[s] = 1;
    return this.x;
  }

  q(s: number): Float32Array {
    return this.net.forward(this.input(s)).slice();
  }

  learn(s: number, a: number, r: number, next: number, done: boolean): void {
    this.memory.push([s, a, r, next, done]);
    if (this.memory.length > 5000) this.memory.shift();
    if (this.memory.length < 64) return;
    const B = 16;
    for (let b = 0; b < B; b++) {
      const [s0, a0, r0, n0, d0] = this.memory[Math.floor(this.rng() * this.memory.length)];
      const t = d0 ? r0 : r0 + this.p.gamma * Math.max(...this.target.forward(this.input(n0)));
      const out = this.net.forward(this.input(s0));
      this.d.fill(0);
      this.d[a0] = out[a0] - t;
      this.net.backward(this.d);
    }
    this.opt.step(this.p.learningRate, B);
    zeroGrad(this.target.params());
    if (++this.updates % 200 === 0) this.sync();
  }
}

/** Sceglie l'azione: a caso con probabilità ε (esplorazione), altrimenti la migliore secondo Q. */
export function chooseAction(q: ArrayLike<number>, epsilon: number, rng: Rng): number {
  if (rng() < epsilon) return Math.floor(rng() * 4);
  let best = 0;
  for (let a = 1; a < 4; a++) if (q[a] > q[best] || (q[a] === q[best] && rng() < 0.5)) best = a;
  return best;
}
