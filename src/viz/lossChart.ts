import uPlot from 'uplot';
import 'uplot/dist/uPlot.min.css';

const MAX_POINTS = 1500;

/** Curve della perdita su addestramento e test in funzione dell'epoca. */
export class LossChart {
  private readonly plot: uPlot;
  private data: [number[], (number | null)[], (number | null)[]] = [[], [], []];

  constructor(
    container: HTMLElement,
    width: number,
    opts: { labels?: [string, string]; height?: number; digits?: number } = {},
  ) {
    const [la, lb] = opts.labels ?? ['perdita train', 'perdita test'];
    const digits = opts.digits ?? 3;
    this.plot = new uPlot(
      {
        width,
        height: opts.height ?? 170,
        legend: { show: true, live: false },
        cursor: { drag: { x: false, y: false } },
        scales: { x: { time: false } },
        axes: [
          { label: 'epoca', size: 34, labelSize: 14, font: '11px system-ui', labelFont: '11px system-ui' },
          { size: 40, font: '11px system-ui' },
        ],
        series: [
          { label: 'epoca', value: (_u, v) => (v == null ? '–' : v.toFixed(1)) },
          { label: la, stroke: '#2b7bb9', width: 2, spanGaps: true, value: (_u, v) => (v == null ? '–' : v.toFixed(digits)) },
          { label: lb, stroke: '#e07a3f', width: 2, dash: [5, 4], spanGaps: true, value: (_u, v) => (v == null ? '–' : v.toFixed(digits)) },
        ],
      },
      this.data as uPlot.AlignedData,
      container,
    );
  }

  reset(): void {
    this.data = [[], [], []];
    this.plot.setData(this.data as uPlot.AlignedData);
  }

  push(epoch: number, trainLoss: number | null, testLoss: number | null): void {
    const [xs, a, b] = this.data;
    const last = xs.length - 1;
    if (last >= 0 && epoch <= xs[last]) {
      // Stessa epoca: completa la riga esistente invece di aggiungerne una.
      if (epoch === xs[last]) {
        if (trainLoss !== null) a[last] = trainLoss;
        if (testLoss !== null) b[last] = testLoss;
        this.plot.setData(this.data as uPlot.AlignedData);
      }
      return;
    }
    xs.push(epoch);
    a.push(trainLoss);
    b.push(testLoss);
    if (xs.length > MAX_POINTS) {
      // Dimezza la risoluzione della parte vecchia per restare veloce.
      this.data = this.data.map((arr) => arr.filter((_, i) => i % 2 === 0 || i === arr.length - 1)) as typeof this.data;
    }
    this.plot.setData(this.data as uPlot.AlignedData);
  }
}
