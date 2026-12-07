import { gaussian, shuffle, type Rng } from '../util/random';

/** Dataset di classificazione binaria: n esempi da `dim` coordinate, etichette 0 o 1. */
export interface Dataset {
  n: number;
  dim: number;
  /** Coordinate in fila: x[i * dim + d]. */
  x: Float32Array;
  y: Float32Array;
}

export type DatasetName = 'circle' | 'xor' | 'gauss' | 'spiral' | 'moons';

export const DATASET_LABELS: Record<DatasetName, string> = {
  circle: 'Cerchio',
  xor: 'XOR',
  gauss: 'Due nuvole',
  spiral: 'Spirale',
  moons: 'Due lune',
};

/** Tutti i punti stanno circa in [-1, 1] × [-1, 1]. */
export const DOMAIN = 1.4;

type Point = [number, number, number];

/** Genera `n` punti del dataset scelto; `noise` va da 0 (pulito) a circa 0.5. */
export function generate(name: DatasetName, n: number, noise: number, rng: Rng): Dataset {
  const pts: Point[] = GENERATORS[name](n, noise, rng);
  shuffle(pts, rng);
  return fromPoints(pts);
}

/** Divide il dataset in addestramento e test, mantenendo l'ordine già mescolato. */
export function split(data: Dataset, trainRatio: number): { train: Dataset; test: Dataset } {
  const nTrain = Math.round(data.n * trainRatio);
  const slice = (from: number, to: number): Dataset => ({
    n: to - from,
    dim: data.dim,
    x: data.x.slice(from * data.dim, to * data.dim),
    y: data.y.slice(from, to),
  });
  return { train: slice(0, nTrain), test: slice(nTrain, data.n) };
}

function fromPoints(pts: Point[]): Dataset {
  const x = new Float32Array(pts.length * 2);
  const y = new Float32Array(pts.length);
  pts.forEach(([px, py, label], i) => {
    x[2 * i] = px;
    x[2 * i + 1] = py;
    y[i] = label;
  });
  return { n: pts.length, dim: 2, x, y };
}

const GENERATORS: Record<DatasetName, (n: number, noise: number, rng: Rng) => Point[]> = {
  /** Classe 1 al centro, classe 0 su un anello attorno. */
  circle(n, noise, rng) {
    const pts: Point[] = [];
    for (let i = 0; i < n; i++) {
      const inner = i < n / 2;
      const r = inner ? rng() * 0.45 : 0.65 + rng() * 0.3;
      const t = rng() * 2 * Math.PI;
      pts.push([
        r * Math.cos(t) + gaussian(rng) * noise * 0.5,
        r * Math.sin(t) + gaussian(rng) * noise * 0.5,
        inner ? 1 : 0,
      ]);
    }
    return pts;
  },

  /** Classe 1 nei quadranti dove x e y hanno lo stesso segno. */
  xor(n, noise, rng) {
    const pts: Point[] = [];
    const pad = 0.05;
    for (let i = 0; i < n; i++) {
      let px = rng() * 2 - 1;
      let py = rng() * 2 - 1;
      px += px > 0 ? pad : -pad;
      py += py > 0 ? pad : -pad;
      const label = px * py > 0 ? 1 : 0;
      pts.push([px + gaussian(rng) * noise * 0.5, py + gaussian(rng) * noise * 0.5, label]);
    }
    return pts;
  },

  /** Due nuvole gaussiane separate: il caso più facile, basta una retta. */
  gauss(n, noise, rng) {
    const pts: Point[] = [];
    const std = 0.15 + noise * 0.5;
    for (let i = 0; i < n; i++) {
      const label = i < n / 2 ? 1 : 0;
      const c = label ? 0.5 : -0.5;
      pts.push([c + gaussian(rng) * std, c + gaussian(rng) * std, label]);
    }
    return pts;
  },

  /** Due bracci intrecciati: il caso più difficile, serve una rete più profonda. */
  spiral(n, noise, rng) {
    const pts: Point[] = [];
    const half = Math.floor(n / 2);
    for (let arm = 0; arm < 2; arm++) {
      const count = arm === 0 ? half : n - half;
      for (let i = 0; i < count; i++) {
        const r = (i / count) * 0.95 + 0.05;
        const t = 1.75 * (i / count) * 2 * Math.PI + arm * Math.PI;
        pts.push([
          r * Math.sin(t) + gaussian(rng) * noise * 0.15,
          r * Math.cos(t) + gaussian(rng) * noise * 0.15,
          arm === 0 ? 1 : 0,
        ]);
      }
    }
    return pts;
  },

  /** Due mezzelune incastrate. */
  moons(n, noise, rng) {
    const pts: Point[] = [];
    for (let i = 0; i < n; i++) {
      const upper = i < n / 2;
      const t = rng() * Math.PI;
      // Mezzelune classiche in [-1, 2] × [-0.5, 1], poi riportate in [-1, 1].
      const mx = upper ? Math.cos(t) : 1 - Math.cos(t);
      const my = upper ? Math.sin(t) : 0.5 - Math.sin(t);
      pts.push([
        (mx - 0.5) / 1.5 + gaussian(rng) * noise * 0.3,
        (my - 0.25) / 1.0 + gaussian(rng) * noise * 0.3,
        upper ? 1 : 0,
      ]);
    }
    return pts;
  },
};
