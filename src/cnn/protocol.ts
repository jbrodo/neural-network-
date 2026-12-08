import type { CnnConfig } from './model';

export interface CnnParams {
  learningRate: number;
  batchSize: number;
}

export type ToCnnWorker =
  | { type: 'init'; baseUrl: string }
  | { type: 'reset'; config: CnnConfig; params: CnnParams }
  | { type: 'params'; params: CnnParams }
  | { type: 'play' }
  | { type: 'pause' };

export type FromCnnWorker =
  | { type: 'ready'; trainCount: number; testImages: Uint8Array; testLabels: Uint8Array }
  | { type: 'error'; message: string }
  | { type: 'model'; config: CnnConfig }
  | {
      type: 'progress';
      playing: boolean;
      steps: number;
      epoch: number;
      trainLoss: number;
      trainAcc: number;
      samplesPerSec: number;
      /** Tutti i parametri della rete, nell'ordine di Sequential.params(). */
      weights: Float32Array[];
    }
  | { type: 'test'; epoch: number; loss: number; accuracy: number; count: number; confusion: Uint32Array; predictions: Uint8Array };
