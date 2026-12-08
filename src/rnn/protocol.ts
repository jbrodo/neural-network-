import type { RnnConfig } from './model';

export interface RnnParams {
  learningRate: number;
  /** Lunghezza dei pezzi di testo su cui si fa la backpropagation nel tempo. */
  seqLength: number;
  /** Quanti pezzi di testo per passo (letti in parallelo da punti diversi). */
  batchSize: number;
  /** Norma massima del gradiente (0 = nessun taglio). */
  clip: number;
}

export type ToRnnWorker =
  | { type: 'reset'; config: RnnConfig; params: RnnParams; text: string }
  | { type: 'params'; params: RnnParams }
  | { type: 'play' }
  | { type: 'pause' };

export type FromRnnWorker =
  | { type: 'model'; config: RnnConfig; vocab: string[]; trainChars: number; valChars: number }
  | {
      type: 'progress';
      playing: boolean;
      steps: number;
      epoch: number;
      /** Perdita media per carattere (media mobile). */
      trainLoss: number;
      /** Norma del gradiente prima del taglio (media mobile). */
      gradNorm: number;
      charsPerSec: number;
      weights: Float32Array[];
    }
  | { type: 'val'; epoch: number; loss: number };
