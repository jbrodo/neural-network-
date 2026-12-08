import * as d3 from 'd3';
import type { ActivationName } from '../nn/activations';
import type { SnapshotMessage } from '../train/protocol';
import { NEG_CSS, POS_CSS, normalizer } from './colors';
import { paintGrid, setupCanvas } from './heatmap';

/** Un neurone: layer 0 è lo strato d'ingresso. */
export interface NeuronRef {
  layer: number;
  j: number;
}

interface Edge {
  l: number;
  i: number;
  j: number;
}

/** Sovrapposizione per l'animazione passo per passo. */
export interface StepOverlay {
  /** Testo sotto ogni neurone, per strato; null = nessuna etichetta. */
  labels: (string | null)[][];
  /** Classe CSS dell'etichetta per strato: 'value' (uscita a) o 'delta' (errore δ). */
  labelKinds: ('value' | 'delta' | null)[];
  /** Indici degli strati di pesi evidenziati (l = pesi tra strato l e l + 1). */
  activeWeights: number[];
  /** Se presenti, spessore e colore dei collegamenti seguono questi valori (es. gradienti). */
  edgeValues?: (Float32Array | null)[];
  edgeLabel?: string;
}

const NODE = 40;
const ROW = 58;
const TOP = 34;

/**
 * Grafo della rete: ogni neurone è un quadratino che mostra la sua uscita sul piano,
 * ogni collegamento ha spessore proporzionale a |peso| e colore dato dal segno.
 */
export class NetworkView {
  private readonly svg: d3.Selection<SVGSVGElement, unknown, null, undefined>;
  private readonly nodes: HTMLDivElement;
  private ctxs: CanvasRenderingContext2D[][] = [];
  private nodeEls: HTMLCanvasElement[][] = [];
  private sizes: number[] = [];
  private activation: ActivationName = 'tanh';
  private selected: NeuronRef | null = null;
  private labelEls: HTMLSpanElement[][] = [];
  private overlay: StepOverlay | null = null;
  private outputActivation: ActivationName = 'sigmoid';
  onHover: (n: NeuronRef | null) => void = () => {};

  constructor(private readonly container: HTMLElement, private readonly width: number) {
    container.classList.add('network');
    container.style.width = `${width}px`;
    this.svg = d3.select(container).append('svg').attr('class', 'links');
    this.nodes = document.createElement('div');
    this.nodes.className = 'nodes';
    container.appendChild(this.nodes);
  }

  get activationName(): ActivationName {
    return this.activation;
  }

  private pos(layer: number, j: number): [number, number] {
    const L = this.sizes.length;
    const x = NODE / 2 + 30 + (layer * (this.width - NODE - 60)) / (L - 1);
    const height = this.height();
    const n = this.sizes[layer];
    const y = TOP + (height - TOP - n * ROW) / 2 + j * ROW + ROW / 2;
    return [x, y];
  }

  private height(): number {
    return TOP + Math.max(...this.sizes, 3) * ROW + 6;
  }

  setStructure(
    sizes: number[],
    activation: ActivationName,
    opts: {
      inputLabels?: string[];
      inputTitles?: string[];
      outputLabel?: string;
      inputUnit?: string;
      /** Attivazione d'uscita, per scegliere come colorare i neuroni d'uscita. */
      outputActivation?: ActivationName;
    } = {},
  ): void {
    this.sizes = sizes;
    this.outputActivation = opts.outputActivation ?? 'sigmoid';
    this.activation = activation;
    const height = this.height();
    this.container.style.height = `${height}px`;
    this.svg.attr('width', this.width).attr('height', height);
    this.svg.selectAll('*').remove();
    this.nodes.replaceChildren();

    // Etichette degli strati
    const L = sizes.length;
    sizes.forEach((n, l) => {
      const [x] = this.pos(l, 0);
      const name = l === 0 ? 'Ingresso' : l === L - 1 ? 'Uscita' : `Nascosto ${l}`;
      const act = l === 0 ? '' : l === L - 1 ? (opts.outputLabel ?? 'sigmoide') : activation;
      this.svg
        .append('text')
        .attr('class', 'layer-label')
        .attr('x', x)
        .attr('y', 13)
        .text(name);
      this.svg
        .append('text')
        .attr('class', 'layer-sub')
        .attr('x', x)
        .attr('y', 26)
        .text(act ? `${n} neuroni · ${act}` : `${n} ${opts.inputUnit ?? 'coordinate'}`);
    });

    // Collegamenti
    const edges: Edge[] = [];
    for (let l = 0; l < L - 1; l++)
      for (let j = 0; j < sizes[l + 1]; j++) for (let i = 0; i < sizes[l]; i++) edges.push({ l, i, j });
    this.svg
      .append('g')
      .selectAll('path')
      .data(edges)
      .join('path')
      .attr('class', 'link')
      .attr('d', (e) => {
        const [x1, y1] = this.pos(e.l, e.i);
        const [x2, y2] = this.pos(e.l + 1, e.j);
        const a = x1 + NODE / 2;
        const b = x2 - NODE / 2;
        const m = (a + b) / 2;
        return `M${a},${y1} C${m},${y1} ${m},${y2} ${b},${y2}`;
      })
      .append('title');

    // Neuroni
    this.ctxs = [];
    this.nodeEls = [];
    this.labelEls = [];
    this.overlay = null;
    sizes.forEach((n, l) => {
      const row: CanvasRenderingContext2D[] = [];
      const els: HTMLCanvasElement[] = [];
      const labels: HTMLSpanElement[] = [];
      for (let j = 0; j < n; j++) {
        const [x, y] = this.pos(l, j);
        const c = document.createElement('canvas');
        c.className = 'node';
        c.style.left = `${x - NODE / 2}px`;
        c.style.top = `${y - NODE / 2}px`;
        const ctx = setupCanvas(c, NODE, NODE);
        c.addEventListener('mouseenter', () => this.setSelected({ layer: l, j }));
        c.addEventListener('mouseleave', () => this.setSelected(null));
        this.nodes.appendChild(c);
        if (l === 0) {
          const label = document.createElement('span');
          label.className = 'input-label';
          label.textContent = opts.inputLabels?.[j] ?? (j === 0 ? 'x₁' : 'x₂');
          label.style.left = `${x - NODE / 2 - 22}px`;
          label.style.top = `${y - 8}px`;
          this.nodes.appendChild(label);
          c.title = opts.inputTitles?.[j] ?? (j === 0 ? 'x₁: coordinata orizzontale' : 'x₂: coordinata verticale');
        }
        const v = document.createElement('span');
        v.className = 'node-value';
        v.style.left = `${x - 30}px`;
        v.style.top = `${y + NODE / 2 + 1}px`;
        this.nodes.appendChild(v);
        labels.push(v);
        row.push(ctx);
        els.push(c);
      }
      this.ctxs.push(row);
      this.nodeEls.push(els);
      this.labelEls.push(labels);
    });
  }

  private setSelected(n: NeuronRef | null): void {
    this.selected = n;
    this.nodeEls.flat().forEach((el) => el.classList.remove('selected'));
    if (n) this.nodeEls[n.layer][n.j].classList.add('selected');
    this.svg
      .selectAll<SVGPathElement, Edge>('path.link')
      .classed('dim', (e) => n !== null && !(e.l + 1 === n.layer && e.j === n.j) && !(e.l === n.layer && e.i === n.j));
    this.onHover(n);
  }

  setOverlay(o: StepOverlay | null): void {
    this.overlay = o;
  }

  get hovered(): NeuronRef | null {
    return this.selected;
  }

  /** Aggiorna pesi e mappe dei neuroni con l'ultima istantanea. */
  update(snap: SnapshotMessage, inputGrids: Float32Array[]): void {
    const { weights, gridSize: G, grid } = snap;
    const cells = G * G;

    const ov = this.overlay;
    // Con i gradienti in sovrapposizione, li scaliamo sul più grande per renderli visibili.
    let gMax = 0;
    ov?.edgeValues?.forEach((g) => g?.forEach((v) => (gMax = Math.max(gMax, Math.abs(v)))));
    this.svg
      .selectAll<SVGPathElement, Edge>('path.link')
      .each(function (e) {
        const lw = weights[e.l];
        const nIn = lw.W.length / lw.b.length;
        const k = e.j * nIn + e.i;
        const override = ov?.edgeValues?.[e.l];
        const el = d3.select(this);
        if (override) {
          const g = override[k];
          const rel = gMax > 0 ? Math.abs(g) / gMax : 0;
          el.attr('stroke', g >= 0 ? POS_CSS : NEG_CSS)
            .attr('stroke-width', 0.6 + rel * 7)
            .attr('stroke-opacity', 0.25 + rel * 0.7);
          el.select('title').text(`${ov?.edgeLabel ?? 'valore'} = ${g.toFixed(4)} · peso = ${lw.W[k].toFixed(3)}`);
        } else {
          const w = lw.W[k];
          const abs = Math.abs(w);
          el.attr('stroke', w >= 0 ? POS_CSS : NEG_CSS)
            .attr('stroke-width', Math.min(9, 0.4 + abs * 2.2))
            .attr('stroke-opacity', Math.min(0.95, 0.2 + abs * 0.6));
          el.select('title').text(`peso = ${w.toFixed(3)}`);
        }
        el.classed('faded', ov !== null && !ov.activeWeights.includes(e.l));
      });

    this.labelEls.forEach((row, l) =>
      row.forEach((el, j) => {
        const text = ov?.labels[l]?.[j] ?? null;
        el.textContent = text ?? '';
        el.className = `node-value ${ov?.labelKinds[l] ?? ''}`;
      }),
    );

    this.ctxs[0].forEach((ctx, j) => paintGrid(ctx, inputGrids[j], G, (v) => v));

    let k = 0;
    const L = this.sizes.length;
    for (let l = 1; l < L; l++) {
      const act = l === L - 1 ? this.outputActivation : this.activation;
      for (let j = 0; j < this.sizes[l]; j++, k++) {
        const values = grid.subarray(k * cells, (k + 1) * cells);
        paintGrid(this.ctxs[l][j], values, G, normalizer(act, values));
        this.nodeEls[l][j].title = `bias = ${weights[l - 1].b[j].toFixed(3)}`;
      }
    }
  }
}
