import type { AeConfig } from './model';

export interface AeParams {
  learningRate: number;
  batchSize: number;
  /** Frazione di pixel spenti a caso nell'ingresso (autoencoder "denoising"): 0 = nessuno. */
  noise: number;
}

export type ToAeWorker =
  | { type: 'init'; baseUrl: string }
  | { type: 'reset'; config: AeConfig; params: AeParams }
  | { type: 'params'; params: AeParams }
  | { type: 'play' }
  | { type: 'pause' };

export type FromAeWorker =
  | { type: 'ready'; trainCount: number; testImages: Uint8Array; testLabels: Uint8Array }
  | { type: 'error'; message: string }
  | { type: 'model'; config: AeConfig }
  | { type: 'progress'; playing: boolean; steps: number; epoch: number; trainLoss: number; samplesPerSec: number; weights: Float32Array[] }
  /** Perdita sul test e codici latenti (z₁, z₂ alternati) delle prime `count` immagini di test. */
  | { type: 'test'; epoch: number; loss: number; count: number; codes: Float32Array };
