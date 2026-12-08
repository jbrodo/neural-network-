/** Superfici di perdita in due dimensioni (due pesi), con il loro gradiente. */
export interface Surface {
  label: string;
  text: string;
  f(x: number, y: number): number;
  grad(x: number, y: number): [number, number];
  view: [number, number, number, number];
  start: [number, number];
  /** Learning rate consigliati per SGD, per Momentum e per RMSProp/Adam. */
  lr: [number, number, number];
}

export const SURFACES: Record<string, Surface> = {
  valle: {
    label: 'Valle stretta',
    text: "Una valle lunga e stretta: ripida di traverso, quasi piatta per il lungo. SGD rimbalza tra le pareti e avanza piano; il momentum accumula velocità lungo la valle; Adam e RMSProp adattano il passo a ogni direzione.",
    f: (x, y) => 0.02 * x * x + 2 * y * y,
    grad: (x, y) => [0.04 * x, 4 * y],
    view: [-3.2, 3.2, -2, 2],
    start: [-3, 1.2],
    lr: [0.45, 0.1, 0.08],
  },
  rosenbrock: {
    label: 'Banana (Rosenbrock)',
    text: 'Il fondo è una valle curva a forma di banana: trovarla è facile, percorrerla fino al minimo in (1, 1) è difficile. Un classico banco di prova per gli ottimizzatori.',
    f: (x, y) => (1 - x) ** 2 + 5 * (y - x * x) ** 2,
    grad: (x, y) => [-2 * (1 - x) - 20 * x * (y - x * x), 10 * (y - x * x)],
    view: [-2, 2, -1, 3],
    start: [-1.6, 2.6],
    lr: [0.02, 0.005, 0.05],
  },
  duevalli: {
    label: 'Due valli',
    text: "Due minimi: uno a destra, più alto (minimo locale), e uno a sinistra, più basso (minimo globale). Chi scende piano si ferma nel primo che trova; con il momentum la velocità accumulata può far scavalcare la collina. Prova a cambiare il punto di partenza.",
    f: (x, y) => (x * x - 1) ** 2 + 0.5 * y * y + 0.3 * x,
    grad: (x, y) => [4 * x * (x * x - 1) + 0.3, y],
    view: [-2.2, 2.2, -2, 2],
    start: [2, 1.6],
    lr: [0.01, 0.01, 0.05],
  },
  sella: {
    label: 'Punto di sella',
    text: "Al centro c'è una sella: in una direzione sale, nell'altra scende. Partendo quasi sulla cresta il gradiente è minuscolo e SGD resta fermo a lungo; i metodi adattivi ingrandiscono i passi piccoli e scappano prima.",
    f: (x, y) => x * x - y * y + (y * y * y * y) / 4,
    grad: (x, y) => [2 * x, -2 * y + y * y * y],
    view: [-2.5, 2.5, -2.5, 2.5],
    start: [2.2, 0.002],
    lr: [0.05, 0.01, 0.05],
  },
};

export type OptName = 'sgd' | 'momentum' | 'rmsprop' | 'adam';

export const OPTIMIZERS: { name: OptName; label: string; color: string; rule: string }[] = [
  { name: 'sgd', label: 'SGD', color: '#e15759', rule: 'w ← w − η·g' },
  { name: 'momentum', label: 'Momentum', color: '#f28e2c', rule: 'v ← 0.9·v + g;  w ← w − η·v' },
  { name: 'rmsprop', label: 'RMSProp', color: '#59a14f', rule: 's ← 0.9·s + 0.1·g²;  w ← w − η·g/√s' },
  { name: 'adam', label: 'Adam', color: '#4e79a7', rule: 'm, s medie di g e g²;  w ← w − η·m/√s' },
];

/** Un ottimizzatore che muove un punto (x, y) sulla superficie. */
export class Walker {
  x: number;
  y: number;
  path: number[] = [];
  private v = [0, 0];
  private s = [0, 0];
  private t = 0;

  constructor(
    readonly opt: OptName,
    start: [number, number],
  ) {
    [this.x, this.y] = start;
    this.path.push(this.x, this.y);
  }

  step(g: [number, number], lr: number): void {
    this.t++;
    const p = [this.x, this.y];
    for (let i = 0; i < 2; i++) {
      switch (this.opt) {
        case 'sgd':
          p[i] -= lr * g[i];
          break;
        case 'momentum':
          this.v[i] = 0.9 * this.v[i] + g[i];
          p[i] -= lr * this.v[i];
          break;
        case 'rmsprop':
          this.s[i] = 0.9 * this.s[i] + 0.1 * g[i] * g[i];
          p[i] -= (lr * g[i]) / (Math.sqrt(this.s[i]) + 1e-8);
          break;
        case 'adam': {
          this.v[i] = 0.9 * this.v[i] + 0.1 * g[i];
          this.s[i] = 0.999 * this.s[i] + 0.001 * g[i] * g[i];
          const m = this.v[i] / (1 - 0.9 ** this.t);
          const s = this.s[i] / (1 - 0.999 ** this.t);
          p[i] -= (lr * m) / (Math.sqrt(s) + 1e-8);
          break;
        }
      }
      // Se diverge lo fermiamo al bordo, per non riempire il disegno di infiniti.
      if (!Number.isFinite(p[i]) || Math.abs(p[i]) > 1e3) p[i] = Math.sign(p[i] || 1) * 1e3;
    }
    [this.x, this.y] = p;
    this.path.push(this.x, this.y);
  }
}
