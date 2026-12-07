import type { ActivationName } from '../nn/activations';
import type { Metrics, TrainParams } from '../nn/trainer';
import type { Dataset, DatasetName } from '../data/datasets';

/** Scelte che cambiano dati o architettura: richiedono di ripartire da zero. */
export interface ModelConfig {
  dataset: DatasetName;
  noise: number;
  nPoints: number;
  trainRatio: number;
  hidden: number[];
  activation: ActivationName;
  seed: number;
}

/** Scelte modificabili durante l'allenamento. */
export interface LiveParams extends TrainParams {
  /** Passi di discesa del gradiente per ogni fotogramma inviato. */
  stepsPerFrame: number;
}

export type ToWorker =
  | { type: 'reset'; config: ModelConfig; params: LiveParams }
  | { type: 'params'; params: LiveParams }
  | { type: 'play' }
  | { type: 'pause' }
  | { type: 'step' }
  | { type: 'setWeights'; weights: { W: Float32Array; b: Float32Array }[] };

export interface DataMessage {
  type: 'data';
  train: Dataset;
  test: Dataset;
  /** Neuroni per strato, ingresso compreso: es. [2, 4, 4, 1]. */
  sizes: number[];
  activation: ActivationName;
}

export interface SnapshotMessage {
  type: 'snapshot';
  playing: boolean;
  epoch: number;
  steps: number;
  train: Metrics;
  test: Metrics;
  weights: { W: Float32Array; b: Float32Array }[];
  gridSize: number;
  /**
   * Uscita di ogni neurone (strati nascosti e uscita, in ordine) su una griglia
   * gridSize × gridSize del piano: grid[k * G * G + riga * G + colonna],
   * con la riga 0 in alto (y massima).
   */
  grid: Float32Array;
}

export type FromWorker = DataMessage | SnapshotMessage;

export const GRID_SIZE = 48;
