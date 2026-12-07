import './style.css';
import { normalizer } from './viz/colors';
import { BoundaryView } from './viz/boundary';
import { LossChart } from './viz/lossChart';
import { NetworkView, type NeuronRef } from './viz/network';
import { DEFAULT_STATE, buildControls, toConfig, toLive } from './ui/controls';
import { GRID_SIZE, type FromWorker, type SnapshotMessage, type ToWorker } from './train/protocol';
import { StepThrough } from './nn/stepper';
import { describePhase } from './ui/stepPanel';
import type { Dataset } from './data/datasets';
import type { ActivationName } from './nn/activations';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;

const state = { ...DEFAULT_STATE };
const worker = new Worker(new URL('./train/worker.ts', import.meta.url), { type: 'module' });
const send = (msg: ToWorker) => worker.postMessage(msg);

const network = new NetworkView($('#network'), 560);
const boundary = new BoundaryView($<HTMLCanvasElement>('#boundary'), 360);
const chart = new LossChart($('#loss'), 360);

const playBtn = $<HTMLButtonElement>('#play');
const stepBtn = $<HTMLButtonElement>('#step');
const resetBtn = $<HTMLButtonElement>('#reset');
const caption = $('#boundary-caption');

/** Mappe fisse dei due ingressi: x₁ cresce verso destra, x₂ verso l'alto. */
const inputGrids = [0, 1].map((d) => {
  const G = GRID_SIZE;
  const g = new Float32Array(G * G);
  for (let r = 0; r < G; r++)
    for (let c = 0; c < G; c++) g[r * G + c] = d === 0 ? (2 * (c + 0.5)) / G - 1 : 1 - (2 * (r + 0.5)) / G;
  return g;
});

let latest: SnapshotMessage | null = null;
let chartPending = false;
let dirty = false;
let playing = false;
let trainSet: Dataset | null = null;
let sizes: number[] = [];
let activation: ActivationName = 'tanh';

worker.onmessage = (e: MessageEvent<FromWorker>) => {
  const msg = e.data;
  if (msg.type === 'data') {
    network.setStructure(msg.sizes, msg.activation);
    boundary.setData(msg.train, msg.test);
    chart.reset();
    trainSet = msg.train;
    sizes = msg.sizes;
    activation = msg.activation;
    exitStep();
  } else {
    latest = msg;
    if (awaitingWeights) {
      awaitingWeights = false;
      startStep();
    }
    chartPending = true;
    dirty = true;
    setPlaying(msg.playing);
  }
};

function setPlaying(p: boolean): void {
  playing = p;
  playBtn.textContent = p ? '⏸ Pausa' : '▶ Avvia';
}

function reset(): void {
  send({ type: 'reset', config: toConfig(state), params: toLive(state) });
  if (playing) send({ type: 'play' });
}

buildControls($('#controls'), state, {
  onReset: reset,
  onLive: () => send({ type: 'params', params: toLive(state) }),
  onView: () => {
    boundary.showTest = state.showTest;
    dirty = true;
  },
});

playBtn.onclick = () => {
  if (!playing) exitStep();
  setPlaying(!playing);
  send({ type: playing ? 'play' : 'pause' });
};
stepBtn.onclick = () => {
  exitStep();
  setPlaying(false);
  send({ type: 'step' });
};
resetBtn.onclick = reset;

// ---- Passo per passo: un solo esempio attraverso forward, perdita, backprop e aggiornamento ----
const stepBody = $('#step-body');
const stepTitle = $('#step-title');
const stepText = $('#step-text');
const stepProgress = $('#step-progress');
const stepPrev = $<HTMLButtonElement>('#step-prev');
const stepNext = $<HTMLButtonElement>('#step-next');
let stepper: StepThrough | null = null;
let phaseIdx = 0;

function startStep(): void {
  if (!latest || !trainSet || trainSet.n === 0) return;
  if (playing) {
    setPlaying(false);
    send({ type: 'pause' });
  }
  const i = Math.floor(Math.random() * trainSet.n);
  stepper = new StepThrough(
    sizes,
    activation,
    latest.weights,
    [trainSet.x[2 * i], trainSet.x[2 * i + 1]],
    trainSet.y[i],
    state.learningRate,
  );
  phaseIdx = 0;
  stepBody.hidden = false;
  showPhase();
}

function showPhase(): void {
  if (!stepper) return;
  const phase = stepper.phases[phaseIdx];
  const view = describePhase(stepper, phase);
  stepTitle.textContent = view.title;
  stepText.innerHTML = view.html;
  stepProgress.textContent = `${phaseIdx + 1} / ${stepper.phases.length}`;
  stepPrev.disabled = phaseIdx === 0;
  stepNext.textContent = phase.kind === 'update' ? '✓ Applica' : 'Avanti ▶';
  network.setOverlay(view.overlay);
  boundary.highlight = stepper.x;
  dirty = true;
}

function exitStep(): void {
  stepper = null;
  stepBody.hidden = true;
  network.setOverlay(null);
  boundary.highlight = null;
  dirty = true;
}

$<HTMLButtonElement>('#step-start').onclick = startStep;
$<HTMLButtonElement>('#step-exit').onclick = exitStep;
stepPrev.onclick = () => {
  if (stepper && phaseIdx > 0) {
    phaseIdx--;
    showPhase();
  }
};
stepNext.onclick = () => {
  if (!stepper) return;
  if (phaseIdx < stepper.phases.length - 1) {
    phaseIdx++;
    showPhase();
  } else {
    // Applica l'aggiornamento e passa a un nuovo esempio con i pesi appena aggiornati.
    send({ type: 'setWeights', weights: stepper.updated });
    awaitingWeights = true;
  }
};
let awaitingWeights = false;
network.onHover = () => (dirty = true);

function describe(n: NeuronRef | null, L: number): string {
  if (!n || n.layer === L - 1) return 'Uscita della rete: blu = classe 1, arancio = classe 0. La linea dove i colori si incontrano è il confine di decisione.';
  if (n.layer === 0) return `Ingresso ${n.j === 0 ? 'x₁ (orizzontale)' : 'x₂ (verticale)'}: il valore grezzo della coordinata.`;
  return `Neurone ${n.j + 1} dello strato nascosto ${n.layer}: cosa ha imparato a riconoscere in ogni punto del piano.`;
}

function render(): void {
  requestAnimationFrame(render);
  if (!dirty || !latest) return;
  dirty = false;
  const snap = latest;
  const G = snap.gridSize;
  const cells = G * G;

  network.update(snap, inputGrids);

  // Il piano grande mostra l'uscita della rete, o il neurone sotto il mouse.
  const sizes = snap.weights.map((w) => w.b.length);
  const L = sizes.length + 1;
  const hov = network.hovered;
  if (hov && hov.layer === 0) {
    boundary.draw(inputGrids[hov.j], G, (v) => v);
  } else {
    const layer = hov ? hov.layer : L - 1;
    const j = hov ? hov.j : 0;
    let k = 0;
    for (let l = 1; l < layer; l++) k += sizes[l - 1];
    k += j;
    const values = snap.grid.subarray(k * cells, (k + 1) * cells);
    const act = layer === L - 1 ? 'sigmoid' : network.activationName;
    boundary.draw(values, G, normalizer(act, values));
  }
  caption.textContent = describe(hov, L);

  if (chartPending) {
    chartPending = false;
    chart.push(snap.epoch, snap.train.loss, snap.test.loss);
    $('#epoch').textContent = snap.epoch.toFixed(1);
    $('#train-loss').textContent = snap.train.loss.toFixed(3);
    $('#test-loss').textContent = snap.test.loss.toFixed(3);
    $('#train-acc').textContent = `${(snap.train.accuracy * 100).toFixed(1)}%`;
    $('#test-acc').textContent = `${(snap.test.accuracy * 100).toFixed(1)}%`;
  }
}

reset();
requestAnimationFrame(render);
