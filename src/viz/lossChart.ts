import uPlot from 'uplot';
import 'uplot/dist/uPlot.min.css';

const MAX_POINTS = 1500;

/** Curve della perdita su addestramento e test in funzione dell'epoca. */
export class LossChart {
  private readonly plot: uPlot;
  private data: [number[], number[], number[]] = [[], [], []];

  constructor(container: HTMLElement, width: number) {
    this.plot = new uPlot(
      {
        width,
        height: 170,
        legend: { show: true, live: false },
        cursor: { drag: { x: false, y: false } },
        scales: { x: { time: false } },
        axes: [
          { label: 'epoca', size: 34, labelSize: 14, font: '11px system-ui', labelFont: '11px system-ui' },
          { size: 40, font: '11px system-ui' },
        ],
        series: [
          { label: 'epoca', value: (_u, v) => (v == null ? '–' : v.toFixed(1)) },
          { label: 'perdita train', stroke: '#2b7bb9', width: 2, value: (_u, v) => (v == null ? '–' : v.toFixed(3)) },
          { label: 'perdita test', stroke: '#e07a3f', width: 2, dash: [5, 4], value: (_u, v) => (v == null ? '–' : v.toFixed(3)) },
        ],
      },
      this.data,
      container,
    );
  }

  reset(): void {
    this.data = [[], [], []];
    this.plot.setData(this.data);
  }

  push(epoch: number, trainLoss: number, testLoss: number): void {
    const [xs, a, b] = this.data;
    if (xs.length && epoch <= xs[xs.length - 1]) return;
    xs.push(epoch);
    a.push(trainLoss);
    b.push(testLoss);
    if (xs.length > MAX_POINTS) {
      // Dimezza la risoluzione della parte vecchia per restare veloce.
      this.data = this.data.map((arr) => arr.filter((_, i) => i % 2 === 0 || i === arr.length - 1)) as typeof this.data;
    }
    this.plot.setData(this.data);
  }
}
