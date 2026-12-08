/// <reference lib="webworker" />
/**
 * Allenamento della RNN sul testo. Il testo è letto da `batchSize` "lettori" che partono
 * da punti diversi; ognuno conserva il suo stato nascosto da un pezzo al successivo
 * (la memoria continua), ma il gradiente si ferma all'inizio del pezzo: è la
 * backpropagation nel tempo troncata.
 */
import { Adam } from '../deep/core';
import { Ema, Throughput, TrainLoop } from '../deep/loop';
import { createRng, type Rng } from '../util/random';
import { prepareText, type TextData } from '../text/data';
import { CharRNN } from './model';
import type { FromRnnWorker, RnnParams, ToRnnWorker } from './protocol';

declare const self: DedicatedWorkerGlobalScope;

const PROGRESS_MS = 300;
const VAL_MS = 2500;

let data: TextData | null = null;
let rnn: CharRNN | null = null;
let opt: Adam | null = null;
let params: RnnParams = { learningRate: 0.005, seqLength: 25, batchSize: 8, clip: 5 };
let rng: Rng = createRng(1);
let readers: { pos: number; h: Float32Array }[] = [];
let seen = 0;
let steps = 0;
let lastProgress = 0;
let lastVal = 0;
const emaLoss = new Ema(0.02);
const emaGrad = new Ema(0.05);
const speed = new Throughput();

const post = (msg: FromRnnWorker, transfer: Transferable[] = []) => self.postMessage(msg, transfer);

const loop = new TrainLoop(step, () => {
  const now = performance.now();
  if (now - lastProgress > PROGRESS_MS) sendProgress();
  if (now - lastVal > VAL_MS) runVal();
});

self.onmessage = (e: MessageEvent<ToRnnWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'reset':
      data = prepareText(msg.text);
      rng = createRng(msg.config.seed);
      params = msg.params;
      rnn = new CharRNN(data.vocab.length, msg.config.hidden, rng);
      opt = new Adam(rnn.params());
      resetReaders();
      seen = steps = 0;
      emaLoss.reset();
      emaGrad.reset();
      post({ type: 'model', config: msg.config, vocab: data.vocab, trainChars: data.train.length, valChars: data.val.length });
      sendProgress();
      runVal();
      break;
    case 'params':
      params = msg.params;
      if (readers.length !== params.batchSize) resetReaders();
      break;
    case 'play':
      loop.play();
      break;
    case 'pause':
      loop.pause();
      sendProgress();
      runVal();
      break;
  }
};

function resetReaders(): void {
  if (!data || !rnn) return;
  const n = data.train.length;
  readers = Array.from({ length: params.batchSize }, (_, b) => ({
    pos: Math.floor((b * n) / params.batchSize),
    h: new Float32Array(rnn!.H),
  }));
}

function step(): void {
  if (!rnn || !opt || !data) return;
  const T = params.seqLength;
  const text = data.train;
  let loss = 0;
  let count = 0;
  for (const r of readers) {
    if (r.pos + T + 1 > text.length) {
      // Fine del testo: si ricomincia da capo con la memoria vuota.
      r.pos = Math.floor(rng() * Math.min(T, text.length - T - 1));
      r.h = new Float32Array(rnn.H);
    }
    const xs = Array.from(text.subarray(r.pos, r.pos + T));
    const ys = Array.from(text.subarray(r.pos + 1, r.pos + T + 1));
    loss += rnn.forward(xs, r.h, ys);
    rnn.backward();
    r.h = rnn.lastHidden;
    r.pos += T;
    count += T;
  }
  emaGrad.push(opt.step(params.learningRate, count, params.clip > 0 ? params.clip : Infinity));
  emaLoss.push(loss / count);
  seen += count;
  steps++;
}

function sendProgress(): void {
  if (!rnn || !data) return;
  lastProgress = performance.now();
  const weights = rnn.snapshot();
  post(
    {
      type: 'progress',
      playing: loop.playing,
      steps,
      epoch: seen / data.train.length,
      trainLoss: emaLoss.value,
      gradNorm: emaGrad.value,
      charsPerSec: loop.playing ? speed.rate(seen) : (speed.rate(seen), 0),
      weights,
    },
    weights.map((w) => w.buffer),
  );
}

/** Perdita sul testo di validazione, letto tutto di fila conservando la memoria. */
function runVal(): void {
  if (!rnn || !data) return;
  lastVal = performance.now();
  const text = data.val;
  let h: Float32Array = new Float32Array(rnn.H);
  let loss = 0;
  const CHUNK = 100;
  for (let p = 0; p + 1 < text.length; p += CHUNK) {
    const end = Math.min(p + CHUNK, text.length - 1);
    loss += rnn.forward(Array.from(text.subarray(p, end)), h, Array.from(text.subarray(p + 1, end + 1)));
    h = rnn.lastHidden;
  }
  post({ type: 'val', epoch: seen / data.train.length, loss: loss / Math.max(1, text.length - 1) });
}
