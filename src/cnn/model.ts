import type { Rng } from '../util/random';
import { StackBuilder, type Sequential } from '../deep/layers';

export interface CnnConfig {
  /** Filtri del primo e del secondo strato convoluzionale. */
  filters1: number;
  filters2: number;
  /** Lato del nucleo del primo strato (il secondo usa sempre 3 × 3). */
  kernel1: number;
  seed: number;
}

/**
 * Immagine 1 × 28 × 28 → conv → ReLU → pool → conv → ReLU → pool → denso → 10 punteggi.
 * Con 6 filtri 5 × 5 e 12 filtri 3 × 3: 1×28×28 → 6×24×24 → 6×12×12 → 12×10×10 → 12×5×5 → 10.
 */
export function buildCnn(cfg: CnnConfig, rng: Rng): Sequential {
  return new StackBuilder([1, 28, 28], rng)
    .conv(cfg.filters1, cfg.kernel1)
    .act('relu')
    .pool()
    .conv(cfg.filters2, 3)
    .act('relu')
    .pool()
    .dense(10, 1)
    .build();
}
