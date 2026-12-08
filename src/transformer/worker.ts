/// <reference lib="webworker" />
/**
 * Allenamento del piccolo transformer: a ogni passo prende `batchSize` finestre di testo a caso,
 * lunghe quanto il contesto, e in ogni posizione impara a prevedere il carattere successivo.
 * A differenza della RNN tutte le posizioni si calcolano insieme: non c'è uno stato che scorre.
 */
import { Adam } from '../deep/core';
import { Ema, Throughput, TrainLoop } from '../deep/loop';
import { createRng, type Rng } from '../util/random';
import { prepareText, type TextData } from '../text/data';
import { TinyGPT } from './model';
import type { FromGptWorker, GptParams, ToGptWorker } from './protocol';

declare const self: DedicatedWorkerGlobalScope;

const PROGRESS_MS = 400;
const VAL_MS = 3000;

let data: TextData | null = null;
let gpt: TinyGPT | null = null;
let opt: Adam | null = null;
let params: GptParams = { learningRate: 0.003, batchSize: 8 };
let rng: Rng = createRng(1);
let seen = 0;
let steps = 0;
let lastProgress = 0;
let lastVal = 0;
const emaLoss = new Ema(0.03);
const speed = new Throughput();

const post = (msg: FromGptWorker, transfer: Transferable[] = []) => self.postMessage(msg, transfer);

const loop = new TrainLoop(step, () => {
  const now = performance.now();
  if (now - lastProgress > PROGRESS_MS) sendProgress();
  if (now - lastVal > VAL_MS) runVal();
});

self.onmessage = (e: MessageEvent<ToGptWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case 'reset':
      data = prepareText(msg.text);
      rng = createRng(msg.config.seed);
      params = msg.params;
      gpt = new TinyGPT(data.vocab.length, msg.config, rng);
      opt = new Adam(gpt.params());
      seen = steps = 0;
      emaLoss.reset();
      post({ type: 'model', config: msg.config, vocab: data.vocab, trainChars: data.train.length, valChars: data.val.length });
      sendProgress();
      runVal();
      break;
    case 'params':
      params = msg.params;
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

function step(): void {
  if (!gpt || !opt || !data) return;
  const T = gpt.cfg.context;
  const text = data.train;
  let loss = 0;
  for (let b = 0; b < params.batchSize; b++) {
    const start = Math.floor(rng() * (text.length - T - 1));
    const xs = Array.from(text.subarray(start, start + T));
    const ys = Array.from(text.subarray(start + 1, start + T + 1));
    loss += gpt.forward(xs, ys);
    gpt.backward(ys);
  }
  opt.step(params.learningRate, params.batchSize, 1);
  emaLoss.push(loss / params.batchSize);
  seen += params.batchSize * T;
  steps++;
}

function sendProgress(): void {
  if (!gpt || !data) return;
  lastProgress = performance.now();
  const weights = gpt.snapshot();
  post(
    {
      type: 'progress',
      playing: loop.playing,
      steps,
      epoch: seen / data.train.length,
      trainLoss: emaLoss.value,
      charsPerSec: loop.playing ? speed.rate(seen) : (speed.rate(seen), 0),
      weights,
    },
    weights.map((w) => w.buffer),
  );
}

/** Perdita sul testo di validazione, a finestre consecutive. */
function runVal(): void {
  if (!gpt || !data) return;
  lastVal = performance.now();
  const T = gpt.cfg.context;
  const text = data.val;
  let loss = 0;
  let count = 0;
  for (let p = 0; p + 1 < text.length; p += T) {
    const end = Math.min(p + T, text.length - 1);
    loss += gpt.forward(Array.from(text.subarray(p, end)), Array.from(text.subarray(p + 1, end + 1))) * (end - p);
    count += end - p;
  }
  post({ type: 'val', epoch: seen / data.train.length, loss: loss / Math.max(1, count) });
}
