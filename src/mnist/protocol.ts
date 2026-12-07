import type { ActivationName } from '../nn/activations';
import type { OptimizerName } from '../nn/optimizer';

export interface MnistConfig {
  hidden: number[];
  activation: ActivationName;
  seed: number;
}

export interface MnistParams {
  learningRate: number;
  batchSize: number;
  optimizer: OptimizerName;
  l2: number;
}

export type ToMnistWorker =
  | { type: 'init'; baseUrl: string }
  | { type: 'reset'; config: MnistConfig; params: MnistParams }
  | { type: 'params'; params: MnistParams }
  | { type: 'play' }
  | { type: 'pause' }
  | { type: 'engine'; engine: Engine };

/** Dove gira l'allenamento. */
export type Engine = 'cpu' | 'gpu';

export interface Weights {
  W: Float32Array;
  b: Float32Array;
}

export type FromMnistWorker =
  /** Dati caricati: le immagini di test servono alla pagina per mostrare gli errori. */
  | { type: 'ready'; trainCount: number; testImages: Uint8Array; testLabels: Uint8Array }
  | { type: 'error'; message: string }
  | { type: 'model'; sizes: number[]; activation: ActivationName }
  /** Esito della richiesta di una GPU all'avvio. */
  | { type: 'gpu'; available: boolean; info: string }
  /** Verifica: un passo SGD sulla GPU e lo stesso passo sulla CPU, differenza massima tra i pesi ottenuti. */
  | { type: 'gpuCheck'; maxDiff: number }
  | { type: 'engine'; engine: Engine }
  /** Inviato alcune volte al secondo durante l'allenamento. */
  | {
      type: 'progress';
      playing: boolean;
      steps: number;
      epoch: number;
      /** Media mobile su gli ultimi batch. */
      trainLoss: number;
      trainAcc: number;
      /** Esempi elaborati al secondo dall'ultimo aggiornamento. */
      samplesPerSec: number;
      engine: Engine;
      weights: Weights[];
    }
  /** Valutazione sull'intero set di test, ogni qualche secondo. */
  | {
      type: 'test';
      epoch: number;
      loss: number;
      accuracy: number;
      /** confusion[vero * 10 + previsto] = conteggio. */
      confusion: Uint32Array;
      predictions: Uint8Array;
    };
