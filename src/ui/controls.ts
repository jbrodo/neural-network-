import GUI from 'lil-gui';
import { DATASET_LABELS, type DatasetName } from '../data/datasets';
import type { ActivationName } from '../nn/activations';
import type { OptimizerName } from '../nn/optimizer';
import type { LiveParams, ModelConfig } from '../train/protocol';

export interface ControlState {
  dataset: DatasetName;
  noise: number;
  nPoints: number;
  trainRatio: number;
  hidden: string;
  activation: ActivationName;
  learningRate: number;
  batchSize: number;
  optimizer: OptimizerName;
  l2: number;
  stepsPerFrame: number;
  showTest: boolean;
  seed: number;
}

export const DEFAULT_STATE: ControlState = {
  dataset: 'circle',
  noise: 0.1,
  nPoints: 400,
  trainRatio: 0.5,
  hidden: '4, 2',
  activation: 'tanh',
  learningRate: 0.3,
  batchSize: 10,
  optimizer: 'sgd',
  l2: 0,
  stepsPerFrame: 5,
  showTest: false,
  seed: 1,
};

/** "4, 2" → [4, 2]. Al massimo 4 strati nascosti da 1 a 8 neuroni; vuoto = nessuno strato nascosto. */
export function parseHidden(text: string): number[] | null {
  const trimmed = text.trim();
  if (trimmed === '') return [];
  const parts = trimmed.split(/[,\s]+/).filter(Boolean).map(Number);
  if (parts.length > 4 || parts.some((n) => !Number.isInteger(n) || n < 1 || n > 8)) return null;
  return parts;
}

export function toConfig(s: ControlState): ModelConfig {
  return {
    dataset: s.dataset,
    noise: s.noise,
    nPoints: s.nPoints,
    trainRatio: s.trainRatio,
    hidden: parseHidden(s.hidden) ?? [],
    activation: s.activation,
    seed: s.seed,
  };
}

export function toLive(s: ControlState): LiveParams {
  return {
    learningRate: s.learningRate,
    batchSize: s.batchSize,
    optimizer: s.optimizer,
    l2: s.l2,
    stepsPerFrame: s.stepsPerFrame,
  };
}

/** Pannello dei parametri. `onReset` riparte da zero, `onLive` cambia i parametri al volo. */
export function buildControls(
  container: HTMLElement,
  state: ControlState,
  handlers: { onReset: () => void; onLive: () => void; onView: () => void },
): GUI {
  const gui = new GUI({ container, title: 'Parametri', width: 260 });

  const data = gui.addFolder('Dati');
  const datasetOptions = Object.fromEntries(Object.entries(DATASET_LABELS).map(([k, v]) => [v, k]));
  data.add(state, 'dataset', datasetOptions).name('Dataset').onChange(handlers.onReset);
  data.add(state, 'noise', 0, 0.5, 0.05).name('Rumore').onFinishChange(handlers.onReset);
  data.add(state, 'nPoints', 100, 1000, 50).name('Punti').onFinishChange(handlers.onReset);
  data.add(state, 'trainRatio', 0.1, 0.9, 0.1).name('Quota train').onFinishChange(handlers.onReset);
  data.add(state, 'showTest').name('Mostra test').onChange(handlers.onView);
  data
    .add({ nuovi: () => { state.seed = Math.floor(Math.random() * 1e9); handlers.onReset(); } }, 'nuovi')
    .name('Genera nuovi dati');

  const net = gui.addFolder('Rete');
  const hidden = net.add(state, 'hidden').name('Strati nascosti');
  hidden.onFinishChange((v: string) => {
    hidden.domElement.classList.toggle('invalid', parseHidden(v) === null);
    if (parseHidden(v) !== null) handlers.onReset();
  });
  net
    .add(state, 'activation', { tanh: 'tanh', ReLU: 'relu', sigmoide: 'sigmoid', lineare: 'linear' })
    .name('Attivazione')
    .onChange(handlers.onReset);

  const train = gui.addFolder('Allenamento');
  train
    .add(state, 'learningRate', [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3])
    .name('Learning rate')
    .onChange(handlers.onLive);
  train.add(state, 'batchSize', 1, 50, 1).name('Batch').onChange(handlers.onLive);
  train.add(state, 'optimizer', { SGD: 'sgd', Adam: 'adam' }).name('Ottimizzatore').onChange(handlers.onLive);
  train.add(state, 'l2', [0, 0.0001, 0.001, 0.01, 0.1]).name('Regolarizz. L2').onChange(handlers.onLive);
  train.add(state, 'stepsPerFrame', { lenta: 1, normale: 5, veloce: 20, 'molto veloce': 100 }).name('Velocità').onChange(handlers.onLive);

  return gui;
}
