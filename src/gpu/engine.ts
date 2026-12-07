/**
 * Motore di allenamento su GPU con WebGPU. Tiene pesi, attivazioni e dati
 * direttamente nella memoria della GPU e lancia gli shader di kernels.ts.
 * La CPU si limita a dire "fai un passo" e, ogni tanto, a rileggere pesi e statistiche.
 */
import type { MLP } from '../nn/mlp';
import type { ActivationName } from '../nn/activations';
import type { Dataset } from '../data/datasets';
import { shuffle, type Rng } from '../util/random';
import { BACKPROP, FORWARD, GATHER, GRAD, SOFTMAX, UPDATE } from './kernels';

/** Righe massime elaborate in un colpo (batch di allenamento o blocco di valutazione). */
export const MAX_ROWS = 512;
const WG = 64;
const ACT_CODE: Record<ActivationName, number> = { linear: 0, tanh: 1, relu: 2, sigmoid: 3 };

export interface GpuStepParams {
  learningRate: number;
  l2: number;
  optimizer: 'sgd' | 'adam';
  batchSize: number;
}

/** Chiede al browser una GPU. Restituisce null (con il motivo) se WebGPU non c'è. */
export async function requestGpu(): Promise<{ device: GPUDevice; name: string } | { device: null; reason: string }> {
  if (!('gpu' in navigator)) return { device: null, reason: 'Questo browser non supporta WebGPU.' };
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return { device: null, reason: 'Nessuna GPU disponibile per WebGPU.' };
  const want = 1024 * 1024 * 1024;
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, want),
      maxBufferSize: Math.min(adapter.limits.maxBufferSize, want),
    },
  });
  const info = adapter.info;
  const name = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' ') || 'GPU';
  return { device, name };
}

export class GpuTrainer {
  private readonly L: number;
  private readonly W: GPUBuffer[] = [];
  private readonly b: GPUBuffer[] = [];
  private readonly gW: GPUBuffer[] = [];
  private readonly gb: GPUBuffer[] = [];
  private readonly mW: GPUBuffer[] = [];
  private readonly vW: GPUBuffer[] = [];
  private readonly mb: GPUBuffer[] = [];
  private readonly vb: GPUBuffer[] = [];
  /** A[l]: uscite dello strato l per ogni riga del batch (A[0] = ingresso). */
  private readonly A: GPUBuffer[] = [];
  private readonly Z: GPUBuffer[] = [];
  private readonly D: GPUBuffer[] = [];
  private readonly layerU: GPUBuffer[] = [];
  private readonly stepU: GPUBuffer;
  private readonly Y: GPUBuffer;
  private readonly stats: GPUBuffer;
  private readonly statsRead: GPUBuffer;
  private readonly weightsRead: GPUBuffer;
  private readonly evalRead: GPUBuffer;
  private readonly orderTrain: GPUBuffer;
  private readonly allBuffers: GPUBuffer[] = [];

  private readonly pipes: Record<'gather' | 'forward' | 'softmax' | 'grad' | 'backprop' | 'update', GPUComputePipeline>;
  private readonly bg: {
    gatherTrain: GPUBindGroup;
    gatherTest: GPUBindGroup;
    forward: GPUBindGroup[];
    softmax: GPUBindGroup;
    grad: GPUBindGroup[];
    backprop: GPUBindGroup[];
    updW: GPUBindGroup[];
    updB: GPUBindGroup[];
  };

  private order: Uint32Array;
  private cursor = 0;
  private t = 0;
  private lastRows = 0;
  steps = 0;
  samplesSeen = 0;

  constructor(
    private readonly device: GPUDevice,
    private readonly sizes: number[],
    activation: ActivationName,
    private readonly train: Dataset,
    private readonly test: Dataset,
    private readonly rng: Rng,
  ) {
    const d = device;
    this.L = sizes.length - 1;
    const S = GPUBufferUsage.STORAGE;
    const CD = GPUBufferUsage.COPY_DST;
    const CS = GPUBufferUsage.COPY_SRC;
    const U = GPUBufferUsage.UNIFORM;
    const mk = (bytes: number, usage: number) => {
      const buf = d.createBuffer({ size: Math.max(16, Math.ceil(bytes / 4) * 4), usage });
      this.allBuffers.push(buf);
      return buf;
    };
    const upload = (data: ArrayBufferView & { byteLength: number }, usage: number) => {
      const buf = mk(data.byteLength, usage | CD);
      d.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
      return buf;
    };

    // Parametri e stato dell'ottimizzatore, per ogni strato
    for (let l = 0; l < this.L; l++) {
      const nW = sizes[l] * sizes[l + 1];
      const nB = sizes[l + 1];
      this.W.push(mk(nW * 4, S | CD | CS));
      this.b.push(mk(nB * 4, S | CD | CS));
      this.gW.push(mk(nW * 4, S));
      this.gb.push(mk(nB * 4, S));
      this.mW.push(mk(nW * 4, S | CD));
      this.vW.push(mk(nW * 4, S | CD));
      this.mb.push(mk(nB * 4, S | CD));
      this.vb.push(mk(nB * 4, S | CD));
      const isOut = l === this.L - 1;
      this.layerU.push(upload(new Uint32Array([sizes[l], sizes[l + 1], isOut ? 0 : ACT_CODE[activation], 0]), U));
    }
    // Attivazioni per il batch
    for (let l = 0; l <= this.L; l++) {
      this.A.push(mk(MAX_ROWS * sizes[l] * 4, S));
      this.Z.push(mk(MAX_ROWS * sizes[l] * 4, S));
      this.D.push(mk(MAX_ROWS * sizes[l] * 4, S));
    }
    this.stepU = mk(32, U | CD);
    this.Y = mk(MAX_ROWS * 4, S);
    this.stats = mk(MAX_ROWS * 3 * 4, S | CS);
    this.statsRead = mk(MAX_ROWS * 3 * 4, GPUBufferUsage.MAP_READ | CD);
    const totalParams = this.W.reduce((s, w) => s + w.size, 0) + this.b.reduce((s, x) => s + x.size, 0);
    this.weightsRead = mk(totalParams, GPUBufferUsage.MAP_READ | CD);
    this.evalRead = mk(test.n * 3 * 4, GPUBufferUsage.MAP_READ | CD);

    // Dati: interi dataset caricati una volta sola nella memoria della GPU
    const xTrain = upload(train.x, S);
    const yTrain = upload(Uint32Array.from(train.y), S);
    const xTest = upload(test.x, S);
    const yTest = upload(Uint32Array.from(test.y), S);
    this.order = new Uint32Array(train.n);
    for (let i = 0; i < train.n; i++) this.order[i] = i;
    shuffle(this.order, rng);
    this.orderTrain = mk(train.n * 4, S | CD);
    d.queue.writeBuffer(this.orderTrain, 0, this.order);
    const identity = new Uint32Array(test.n + MAX_ROWS);
    for (let i = 0; i < test.n; i++) identity[i] = i;
    const orderTest = upload(identity, S);

    const pipe = (code: string, constants?: Record<string, number>) =>
      d.createComputePipeline({ layout: 'auto', compute: { module: d.createShaderModule({ code }), entryPoint: 'main', constants } });
    this.pipes = {
      gather: pipe(GATHER, { DIM: sizes[0] }),
      forward: pipe(FORWARD),
      softmax: pipe(SOFTMAX),
      grad: pipe(GRAD),
      backprop: pipe(BACKPROP),
      update: pipe(UPDATE),
    };
    const group = (p: GPUComputePipeline, bufs: GPUBuffer[]) =>
      d.createBindGroup({ layout: p.getBindGroupLayout(0), entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const P = this.pipes;
    const L = this.L;
    const info = (count: number, useL2: number) => upload(new Uint32Array([count, useL2, 0, 0]), U);
    this.bg = {
      gatherTrain: group(P.gather, [this.stepU, xTrain, yTrain, this.orderTrain, this.A[0], this.Y]),
      gatherTest: group(P.gather, [this.stepU, xTest, yTest, orderTest, this.A[0], this.Y]),
      forward: Array.from({ length: L }, (_, l) =>
        group(P.forward, [this.stepU, this.layerU[l], this.W[l], this.b[l], this.A[l], this.Z[l + 1], this.A[l + 1]]),
      ),
      softmax: group(P.softmax, [this.stepU, this.layerU[L - 1], this.Z[L], this.Y, this.A[L], this.D[L], this.stats]),
      grad: Array.from({ length: L }, (_, l) => group(P.grad, [this.stepU, this.layerU[l], this.D[l + 1], this.A[l], this.gW[l], this.gb[l]])),
      backprop: Array.from({ length: L }, (_, l) =>
        l === 0
          ? (null as unknown as GPUBindGroup)
          : group(P.backprop, [this.stepU, this.layerU[l], this.layerU[l - 1], this.W[l], this.D[l + 1], this.Z[l], this.A[l], this.D[l]]),
      ),
      updW: Array.from({ length: L }, (_, l) =>
        group(P.update, [this.stepU, info(sizes[l] * sizes[l + 1], 1), this.W[l], this.gW[l], this.mW[l], this.vW[l]]),
      ),
      updB: Array.from({ length: L }, (_, l) => group(P.update, [this.stepU, info(sizes[l + 1], 0), this.b[l], this.gb[l], this.mb[l], this.vb[l]])),
    };
  }

  get epoch(): number {
    return this.samplesSeen / this.train.n;
  }

  /** Copia nella GPU i pesi del modello CPU e azzera lo stato di Adam. */
  setWeights(model: MLP): void {
    const q = this.device.queue;
    model.layers.forEach((layer, l) => {
      q.writeBuffer(this.W[l], 0, layer.W);
      q.writeBuffer(this.b[l], 0, layer.b);
      q.writeBuffer(this.mW[l], 0, new Float32Array(layer.W.length));
      q.writeBuffer(this.vW[l], 0, new Float32Array(layer.W.length));
      q.writeBuffer(this.mb[l], 0, new Float32Array(layer.b.length));
      q.writeBuffer(this.vb[l], 0, new Float32Array(layer.b.length));
    });
    this.t = 0;
  }

  private writeStep(rows: number, offset: number, p?: GpuStepParams): void {
    const buf = new ArrayBuffer(32);
    const u = new Uint32Array(buf);
    const f = new Float32Array(buf);
    u[0] = rows;
    u[1] = offset;
    u[2] = p?.optimizer === 'adam' ? 1 : 0;
    f[4] = p?.learningRate ?? 0;
    f[5] = p?.l2 ?? 0;
    f[6] = 1 - Math.pow(0.9, this.t);
    f[7] = 1 - Math.pow(0.999, this.t);
    this.device.queue.writeBuffer(this.stepU, 0, buf);
  }

  private rowsFor(batchSize: number): number {
    return Math.max(1, Math.min(batchSize, MAX_ROWS, this.train.n));
  }

  /** Indici degli esempi che il prossimo passo userà (rimescola a fine epoca). */
  nextBatch(batchSize: number): Uint32Array {
    const rows = this.rowsFor(batchSize);
    if (this.cursor + rows > this.train.n) {
      shuffle(this.order, this.rng);
      this.device.queue.writeBuffer(this.orderTrain, 0, this.order);
      this.cursor = 0;
    }
    return this.order.slice(this.cursor, this.cursor + rows);
  }

  private dispatch(pass: GPUComputePassEncoder, pipe: GPUComputePipeline, bg: GPUBindGroup, threads: number): void {
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(threads / WG));
  }

  private encodeForward(pass: GPUComputePassEncoder, rows: number, gather: GPUBindGroup): void {
    const { sizes, L, pipes: P, bg } = this;
    this.dispatch(pass, P.gather, gather, rows * sizes[0]);
    for (let l = 0; l < L; l++) this.dispatch(pass, P.forward, bg.forward[l], rows * sizes[l + 1]);
    this.dispatch(pass, P.softmax, bg.softmax, rows);
  }

  /** Accoda un passo di allenamento completo sulla GPU (non aspetta che finisca). */
  step(p: GpuStepParams, captureStats = false): void {
    this.nextBatch(p.batchSize);
    const rows = this.rowsFor(p.batchSize);
    this.t++;
    this.writeStep(rows, this.cursor, p);

    const { sizes, L, pipes: P, bg } = this;
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    this.encodeForward(pass, rows, bg.gatherTrain);
    for (let l = L - 1; l >= 0; l--) {
      this.dispatch(pass, P.grad, bg.grad[l], sizes[l] * sizes[l + 1] + sizes[l + 1]);
      if (l > 0) this.dispatch(pass, P.backprop, bg.backprop[l], rows * sizes[l]);
    }
    for (let l = 0; l < L; l++) {
      this.dispatch(pass, P.update, bg.updW[l], sizes[l] * sizes[l + 1]);
      this.dispatch(pass, P.update, bg.updB[l], sizes[l + 1]);
    }
    pass.end();
    if (captureStats) enc.copyBufferToBuffer(this.stats, 0, this.statsRead, 0, rows * 12);
    this.device.queue.submit([enc.finish()]);

    this.cursor += rows;
    this.samplesSeen += rows;
    this.steps++;
    this.lastRows = rows;
  }

  /** Perdita e accuratezza dell'ultimo batch catturato con step(…, true). */
  async readStats(): Promise<{ loss: number; accuracy: number }> {
    const rows = this.lastRows;
    await this.statsRead.mapAsync(GPUMapMode.READ, 0, rows * 12);
    const s = new Float32Array(this.statsRead.getMappedRange(0, rows * 12));
    let loss = 0;
    let acc = 0;
    for (let r = 0; r < rows; r++) {
      loss += s[3 * r];
      acc += s[3 * r + 1];
    }
    this.statsRead.unmap();
    return { loss: loss / rows, accuracy: acc / rows };
  }

  /** Rilegge i pesi dalla GPU. */
  async readWeights(): Promise<{ W: Float32Array; b: Float32Array }[]> {
    const enc = this.device.createCommandEncoder();
    let off = 0;
    const offsets: [number, number][] = [];
    for (let l = 0; l < this.L; l++) {
      enc.copyBufferToBuffer(this.W[l], 0, this.weightsRead, off, this.W[l].size);
      const wOff = off;
      off += this.W[l].size;
      enc.copyBufferToBuffer(this.b[l], 0, this.weightsRead, off, this.b[l].size);
      offsets.push([wOff, off]);
      off += this.b[l].size;
    }
    this.device.queue.submit([enc.finish()]);
    await this.weightsRead.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(this.weightsRead.getMappedRange()).slice();
    this.weightsRead.unmap();
    return offsets.map(([wOff, bOff], l) => ({
      W: all.slice(wOff / 4, wOff / 4 + this.sizes[l] * this.sizes[l + 1]),
      b: all.slice(bOff / 4, bOff / 4 + this.sizes[l + 1]),
    }));
  }

  /** Valuta tutto il set di test sulla GPU, a blocchi di MAX_ROWS esempi. */
  async evaluate(): Promise<{ loss: number; accuracy: number; confusion: Uint32Array; predictions: Uint8Array }> {
    const n = this.test.n;
    for (let start = 0; start < n; start += MAX_ROWS) {
      const rows = Math.min(MAX_ROWS, n - start);
      this.writeStep(rows, start);
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      this.encodeForward(pass, rows, this.bg.gatherTest);
      pass.end();
      enc.copyBufferToBuffer(this.stats, 0, this.evalRead, start * 12, rows * 12);
      this.device.queue.submit([enc.finish()]);
    }
    await this.evalRead.mapAsync(GPUMapMode.READ);
    const s = new Float32Array(this.evalRead.getMappedRange()).slice();
    this.evalRead.unmap();
    const confusion = new Uint32Array(100);
    const predictions = new Uint8Array(n);
    let loss = 0;
    let correct = 0;
    for (let k = 0; k < n; k++) {
      const pred = s[3 * k + 2];
      const y = this.test.y[k];
      loss += s[3 * k];
      correct += s[3 * k + 1];
      predictions[k] = pred;
      confusion[y * 10 + pred]++;
    }
    return { loss: loss / n, accuracy: correct / n, confusion, predictions };
  }

  async idle(): Promise<void> {
    await this.device.queue.onSubmittedWorkDone();
  }

  destroy(): void {
    for (const b of this.allBuffers) b.destroy();
  }
}
