import type { GptConfig } from './model';

export interface GptParams {
  learningRate: number;
  batchSize: number;
}

export type ToGptWorker =
  | { type: 'reset'; config: GptConfig; params: GptParams; text: string }
  | { type: 'params'; params: GptParams }
  | { type: 'play' }
  | { type: 'pause' };

export type FromGptWorker =
  | { type: 'model'; config: GptConfig; vocab: string[]; trainChars: number; valChars: number }
  | {
      type: 'progress';
      playing: boolean;
      steps: number;
      epoch: number;
      trainLoss: number;
      /** Caratteri previsti al secondo (ogni sequenza ne prevede `context`). */
      charsPerSec: number;
      weights: Float32Array[];
    }
  | { type: 'val'; epoch: number; loss: number };
