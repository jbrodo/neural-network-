/**
 * Un mondo a griglia: l'agente parte dalla casella S e deve raggiungere il traguardo (+1)
 * evitando le trappole (−1). Ogni passo costa un poco, così conviene la strada più corta.
 */
import type { Rng } from '../util/random';

export type Cell = 'empty' | 'wall' | 'trap' | 'goal' | 'start';
export const ACTIONS: [number, number][] = [
  [0, -1], // su
  [1, 0], // destra
  [0, 1], // giù
  [-1, 0], // sinistra
];
export const ACTION_NAMES = ['su', 'destra', 'giù', 'sinistra'];

const LAYOUT = [
  'S.......',
  '.##.##..',
  '....T.#.',
  '##.#..#.',
  '...#.#..',
  'T.......G',
].map((r) => r.slice(0, 8));

export class GridWorld {
  readonly W = 8;
  readonly H = 6;
  cells: Cell[];
  /** Probabilità che il vento sposti l'agente in una direzione a caso. */
  wind = 0;
  stepCost = 0.02;

  constructor() {
    const map: Record<string, Cell> = { '.': 'empty', '#': 'wall', T: 'trap', G: 'goal', S: 'start' };
    this.cells = LAYOUT.join('').split('').map((c) => map[c]);
    // la riga 6 del disegno ha 9 caratteri: il traguardo è nell'ultima colonna
    this.cells[this.W * this.H - 1] = 'goal';
  }

  get nStates(): number {
    return this.W * this.H;
  }
  get start(): number {
    const s = this.cells.indexOf('start');
    return s >= 0 ? s : 0;
  }
  isTerminal(s: number): boolean {
    return this.cells[s] === 'trap' || this.cells[s] === 'goal';
  }

  /** Esegue l'azione a dallo stato s: nuovo stato, ricompensa e se l'episodio è finito. */
  step(s: number, a: number, rng: Rng): { s: number; r: number; done: boolean } {
    if (this.wind > 0 && rng() < this.wind) a = Math.floor(rng() * 4);
    const x = s % this.W;
    const y = Math.floor(s / this.W);
    const [dx, dy] = ACTIONS[a];
    const nx = x + dx;
    const ny = y + dy;
    let next = s;
    if (nx >= 0 && nx < this.W && ny >= 0 && ny < this.H && this.cells[ny * this.W + nx] !== 'wall') next = ny * this.W + nx;
    const c = this.cells[next];
    if (c === 'goal') return { s: next, r: 1, done: true };
    if (c === 'trap') return { s: next, r: -1, done: true };
    return { s: next, r: -this.stepCost, done: false };
  }
}
