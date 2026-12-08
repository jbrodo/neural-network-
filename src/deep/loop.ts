/**
 * Ciclo di allenamento per i worker: esegue passi per ~30 ms, poi lascia spazio ai messaggi
 * (pausa, nuovi parametri…) e riparte. `tick` viene chiamato dopo ogni giro.
 */
export class TrainLoop {
  private id = 0;
  playing = false;

  constructor(
    private readonly step: () => void,
    private readonly tick: () => void,
    private readonly budgetMs = 30,
  ) {}

  play(): void {
    if (this.playing) return;
    this.playing = true;
    this.run(++this.id);
  }

  pause(): void {
    this.playing = false;
    this.id++;
  }

  private run(id: number): void {
    if (id !== this.id || !this.playing) return;
    const t0 = performance.now();
    while (performance.now() - t0 < this.budgetMs) this.step();
    this.tick();
    setTimeout(() => this.run(id), 0);
  }
}

/** Media mobile esponenziale, per curve meno rumorose. */
export class Ema {
  value = NaN;
  constructor(private readonly k = 0.05) {}
  push(v: number): number {
    this.value = Number.isNaN(this.value) ? v : (1 - this.k) * this.value + this.k * v;
    return this.value;
  }
  reset(): void {
    this.value = NaN;
  }
}

/** Misura gli esempi al secondo tra una chiamata e l'altra. */
export class Throughput {
  private last = performance.now();
  private lastCount = 0;
  rate(count: number): number {
    const now = performance.now();
    const r = now > this.last ? ((count - this.lastCount) * 1000) / (now - this.last) : 0;
    this.last = now;
    this.lastCount = count;
    return r;
  }
}
