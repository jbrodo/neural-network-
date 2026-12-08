import type { AugmentOptions } from './simclr';

export interface ContrastiveSettings extends AugmentOptions {
  /** Temperatura τ della InfoNCE. */
  tau: number;
  learningRate: number;
  seed: number;
}

export type ToContrastiveWorker =
  | { type: 'init'; baseUrl: string }
  | { type: 'reset'; settings: ContrastiveSettings }
  | { type: 'settings'; settings: ContrastiveSettings }
  | { type: 'play' }
  | { type: 'pause' };

export type FromContrastiveWorker =
  | { type: 'ready'; trainImages: Uint8Array; testImages: Uint8Array; testLabels: Uint8Array; pixelKnn: number }
  | { type: 'error'; message: string }
  | { type: 'progress'; playing: boolean; steps: number; loss: number; top1: number }
  /** Rappresentazioni (normalizzate) delle immagini di test e accuratezza k-NN con poche etichette. */
  | { type: 'eval'; steps: number; knn: number; embeddings: Float32Array; dim: number };
