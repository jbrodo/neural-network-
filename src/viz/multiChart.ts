import { setupCanvas } from './heatmap';

export interface Series {
  label: string;
  color: string;
  dash?: boolean;
}

/** Piccolo grafico a linee con più serie, asse y lineare o logaritmico. */
export class MultiChart {
  private readonly ctx: CanvasRenderingContext2D;
  private data: number[][] = [];
  private xs: number[] = [];
  private readonly legend: HTMLDivElement;

  constructor(
    container: HTMLElement,
    private readonly series: Series[],
    private readonly opts: {
      width: number;
      height: number;
      log?: boolean;
      xLabel?: string;
      maxPoints?: number;
      /** Intervalli fissi degli assi (altrimenti si adattano ai dati). */
      xRange?: [number, number];
      yRange?: [number, number];
      emptyText?: string;
    },
  ) {
    const canvas = document.createElement('canvas');
    canvas.className = 'multi-chart';
    container.appendChild(canvas);
    this.ctx = setupCanvas(canvas, opts.width, opts.height);
    this.legend = document.createElement('div');
    this.legend.className = 'legend';
    container.appendChild(this.legend);
    this.setVisible(series.map(() => true));
    this.reset();
  }

  private visible: boolean[] = [];
  /** Linea verticale tratteggiata (per esempio il passo migliore), con etichetta. */
  marker: { x: number; label: string } | null = null;
  setVisible(v: boolean[]): void {
    this.visible = v;
    this.legend.replaceChildren();
    this.series.forEach((s, i) => {
      if (!v[i] || !s.label) return;
      const span = document.createElement('span');
      const mark = document.createElement('i');
      mark.style.background = s.dash ? `repeating-linear-gradient(90deg, ${s.color} 0 4px, transparent 4px 7px)` : s.color;
      mark.style.borderRadius = '0';
      mark.style.height = '3px';
      mark.style.width = '16px';
      mark.style.verticalAlign = 'middle';
      span.append(mark, s.label);
      this.legend.appendChild(span);
    });
    this.draw();
  }

  reset(): void {
    this.xs = [];
    this.data = this.series.map(() => []);
    this.draw();
  }

  push(x: number, values: number[]): void {
    this.xs.push(x);
    values.forEach((v, i) => this.data[i].push(v));
    const max = this.opts.maxPoints ?? 600;
    if (this.xs.length > max) {
      // dimezza i punti tenendone uno ogni due
      this.xs = this.xs.filter((_, k) => k % 2 === 0);
      this.data = this.data.map((d) => d.filter((_, k) => k % 2 === 0));
    }
  }

  draw(): void {
    const { ctx } = this;
    const { width: W, height: H, log } = this.opts;
    const dpr = ctx.canvas.width / W;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const L = 44;
    const B = 22;
    const T = 6;
    const R = 8;
    const tf = (v: number) => (log ? Math.log10(Math.max(v, 1e-6)) : v);
    let lo = Infinity;
    let hi = -Infinity;
    this.data.forEach((d, i) => {
      if (!this.visible[i]) return;
      for (const v of d) if (Number.isFinite(v)) {
        lo = Math.min(lo, tf(v));
        hi = Math.max(hi, tf(v));
      }
    });
    ctx.font = '11px system-ui';
    ctx.fillStyle = '#888';
    ctx.strokeStyle = 'rgba(0,0,0,0.08)';
    if (!Number.isFinite(lo)) {
      ctx.textAlign = 'center';
      ctx.fillText(this.opts.emptyText ?? 'Premi Avvia', W / 2, H / 2);
      return;
    }
    if (log) {
      lo = Math.floor(lo);
      hi = Math.ceil(hi);
    } else {
      lo = Math.min(lo, 0);
    }
    if (this.opts.yRange) [lo, hi] = this.opts.yRange;
    if (hi - lo < 1e-9) hi = lo + 1;
    const [x0, x1] = this.opts.xRange ?? [this.xs[0] ?? 0, Math.max(this.xs[this.xs.length - 1] ?? 1, (this.xs[0] ?? 0) + 1)];
    const fmtX = (v: number) => (x1 - x0 < 10 ? String(+v.toFixed(2)) : String(Math.round(v)));
    const px = (x: number) => L + ((x - x0) / (x1 - x0)) * (W - L - R);
    const py = (v: number) => T + (1 - (tf(v) - lo) / (hi - lo)) * (H - T - B);
    // griglia e tacche
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const ticks = log ? Array.from({ length: hi - lo + 1 }, (_, k) => lo + k) : [0, 0.25, 0.5, 0.75, 1].map((f) => lo + f * (hi - lo));
    for (const t of ticks) {
      const y = T + (1 - (t - lo) / (hi - lo)) * (H - T - B);
      ctx.beginPath();
      ctx.moveTo(L, y);
      ctx.lineTo(W - R, y);
      ctx.stroke();
      ctx.fillText(log ? (t >= 0 ? String(10 ** t) : `1e${t}`) : t.toFixed(2), L - 5, y);
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText(fmtX(x0), L, H - 6);
    ctx.fillText(fmtX(x1), W - R - 10, H - 6);
    if (this.opts.xLabel) ctx.fillText(this.opts.xLabel, (L + W) / 2, H - 6);
    this.data.forEach((d, i) => {
      if (!this.visible[i]) return;
      const s = this.series[i];
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.dash ? 1.3 : 2;
      ctx.setLineDash(s.dash ? [4, 3] : []);
      ctx.beginPath();
      let started = false;
      d.forEach((v, k) => {
        if (!Number.isFinite(v)) return;
        const x = px(this.xs[k]);
        const y = py(v);
        if (started) ctx.lineTo(x, y);
        else ctx.moveTo(x, y);
        started = true;
      });
      ctx.stroke();
    });
    ctx.setLineDash([]);
    if (this.marker && this.marker.x >= x0 && this.marker.x <= x1) {
      const x = px(this.marker.x);
      ctx.strokeStyle = '#222';
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(x, T);
      ctx.lineTo(x, H - B);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#222';
      ctx.textAlign = x > W - 90 ? 'right' : 'left';
      ctx.fillText(this.marker.label, x + (x > W - 90 ? -4 : 4), T + 10);
    }
  }
}
