import type { Dataset } from '../data/datasets';
import { DOMAIN } from '../data/datasets';
import { NEG_CSS, POS_CSS } from './colors';
import { paintGrid, setupCanvas } from './heatmap';

/**
 * Vista principale: il piano dei dati colorato secondo l'uscita della rete
 * (o del neurone sotto il mouse) con sopra i punti di addestramento e di test.
 */
export class BoundaryView {
  private readonly ctx: CanvasRenderingContext2D;
  private train: Dataset | null = null;
  private test: Dataset | null = null;
  showTest = false;
  /** Tavolozza dello sfondo (di default arancio–blu). */
  color: ((t: number, out: Uint8ClampedArray, offset: number) => void) | undefined = undefined;
  /** Punto evidenziato dall'animazione passo per passo. */
  highlight: [number, number] | null = null;

  constructor(private readonly canvas: HTMLCanvasElement, private readonly size: number) {
    this.ctx = setupCanvas(canvas, size, size);
  }

  setData(train: Dataset, test: Dataset): void {
    this.train = train;
    this.test = test;
  }

  draw(values: ArrayLike<number>, G: number, norm: (v: number) => number): void {
    const { ctx, canvas } = this;
    paintGrid(ctx, values, G, norm, true, this.color);
    const s = canvas.width / (2 * DOMAIN);
    const dpr = canvas.width / this.size;
    const toPx = (v: number) => (v + DOMAIN) * s;
    const toPy = (v: number) => (DOMAIN - v) * s;

    // Assi x = 0 e y = 0
    ctx.strokeStyle = 'rgba(0,0,0,0.12)';
    ctx.lineWidth = dpr;
    ctx.beginPath();
    ctx.moveTo(toPx(0), 0);
    ctx.lineTo(toPx(0), canvas.height);
    ctx.moveTo(0, toPy(0));
    ctx.lineTo(canvas.width, toPy(0));
    ctx.stroke();

    const drawSet = (d: Dataset | null, isTest: boolean) => {
      if (!d) return;
      for (let i = 0; i < d.n; i++) {
        ctx.beginPath();
        ctx.arc(toPx(d.x[2 * i]), toPy(d.x[2 * i + 1]), 3.2 * dpr, 0, 2 * Math.PI);
        ctx.fillStyle = d.y[i] === 1 ? POS_CSS : NEG_CSS;
        ctx.fill();
        ctx.lineWidth = (isTest ? 1.6 : 1) * dpr;
        ctx.strokeStyle = isTest ? '#222' : '#fff';
        ctx.stroke();
      }
    };
    drawSet(this.train, false);
    if (this.showTest) drawSet(this.test, true);

    if (this.highlight) {
      const [hx, hy] = this.highlight;
      ctx.beginPath();
      ctx.arc(toPx(hx), toPy(hy), 9 * dpr, 0, 2 * Math.PI);
      ctx.lineWidth = 2.5 * dpr;
      ctx.strokeStyle = '#111';
      ctx.stroke();
    }
  }
}
