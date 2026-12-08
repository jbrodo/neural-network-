import '../style.css';
import GUI from 'lil-gui';
import { forceCenter, forceLink, forceManyBody, forceSimulation, forceX, forceY, type SimulationNodeDatum } from 'd3';
import { createRng } from '../util/random';
import { setupCanvas } from '../viz/heatmap';
import { MultiChart } from '../viz/multiChart';
import { Gcn, blockModel, hops, normalizedAdjacency, pca2, type Graph } from './gcn';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
const COLORS = [
  [78, 121, 167],
  [242, 142, 44],
  [89, 161, 79],
];
const css = (c: number[], a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const K = 3;
const MAX_STEPS = 300;

const s = { size: 20, pIn: 0.25, pOut: 0.02, labeled: 2, layers: 2, hidden: 16, lr: 0.004, show: 'gcn', seed: 1 };
const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
const gf = gui.addFolder('Grafo');
gf.add(s, 'size', [10, 20, 30]).name('Nodi per comunità').onChange(newGraph);
gf.add(s, 'pIn', 0.05, 0.6, 0.01).name('Archi dentro la comunità').onFinishChange(newGraph);
gf.add(s, 'pOut', 0, 0.15, 0.005).name('Archi tra comunità').onFinishChange(newGraph);
gf.add(s, 'labeled', [1, 2, 5]).name('Etichette note per comunità').onChange(newGraph);
const nf = gui.addFolder('Rete');
nf.add(s, 'layers', [1, 2, 3]).name('Strati GCN').onChange(reset);
nf.add(s, 'hidden', [4, 16, 32]).name('Neuroni nascosti').onChange(reset);
nf.add(s, 'show', { GCN: 'gcn', 'MLP senza archi': 'mlp' }).name('Colora secondo').onChange(() => draw());
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent =
  'Con 1 strato ogni nodo sente solo i vicini diretti: i nodi lontani dalle etichette restano incerti. Con 2 o 3 strati l’informazione viaggia più lontano. Le probabilità di archi si applicano al rilascio del cursore.';
$('#controls').appendChild(tip);

let graph: Graph;
let labeledNodes: number[] = [];
let gcn: Gcn;
let mlp: Gcn;
let probsG: Float32Array;
let probsM: Float32Array;
let step = 0;
let playing = false;
let hover = -1;
let hopDist: number[] = [];

interface Node extends SimulationNodeDatum {
  id: number;
}
let nodes: Node[] = [];
const W = 440;
const H = 400;
const canvas = $<HTMLCanvasElement>('#graph-canvas');
const ctx = setupCanvas(canvas, W, H);
const EW = 300;
const EH = 220;
const eCanvas = $<HTMLCanvasElement>('#embed');
const eCtx = setupCanvas(eCanvas, EW, EH);
let sim = forceSimulation<Node>([]);

const chart = new MultiChart(
  $('#chart'),
  [
    { label: 'GCN: accuratezza', color: '#4e79a7' },
    { label: 'MLP: accuratezza', color: '#7f7f7f' },
  ],
  { width: 420, height: 170, xLabel: 'passo', yRange: [0, 1], xRange: [0, MAX_STEPS] },
);

function features(n: number): Float32Array {
  const X = new Float32Array(n * n);
  for (let i = 0; i < n; i++) X[i * n + i] = 1;
  return X;
}

function newGraph(): void {
  const rng = createRng(s.seed);
  graph = blockModel(K, s.size, s.pIn, s.pOut, rng);
  labeledNodes = [];
  for (let c = 0; c < K; c++) for (let k = 0; k < s.labeled; k++) labeledNodes.push(c * s.size + k);
  const old = new Map(nodes.map((d) => [d.id, d]));
  nodes = Array.from({ length: graph.n }, (_, id) => {
    const o = old.get(id);
    const a = (2 * Math.PI * graph.community[id]) / K;
    return { id, x: o?.x ?? W / 2 + 110 * Math.cos(a) + rng() * 40 - 20, y: o?.y ?? H / 2 + 110 * Math.sin(a) + rng() * 40 - 20 };
  });
  sim.stop();
  sim = forceSimulation(nodes)
    .force('link', forceLink<Node, { source: number; target: number }>(graph.edges.map(([a, b]) => ({ source: a, target: b }))).distance(42).strength(0.35))
    .force('charge', forceManyBody().strength(-70))
    .force('center', forceCenter(W / 2, H / 2))
    .force('x', forceX(W / 2).strength(0.03))
    .force('y', forceY(H / 2).strength(0.04))
    .stop();
  for (let k = 0; k < 200; k++) sim.tick();
  // tiene i nodi dentro il riquadro
  for (const d of nodes) {
    d.x = Math.min(W - 14, Math.max(14, d.x!));
    d.y = Math.min(H - 14, Math.max(14, d.y!));
  }
  hover = -1;
  reset();
}

function reset(): void {
  const n = graph.n;
  const sizes = [...Array(s.layers - 1).fill(s.hidden), K];
  if (s.layers === 1) sizes.splice(0, sizes.length, K);
  gcn = new Gcn(normalizedAdjacency(graph, true), features(n), n, n, sizes, createRng(s.seed + 7));
  mlp = new Gcn(normalizedAdjacency(graph, false), features(n), n, n, sizes, createRng(s.seed + 7));
  probsG = new Float32Array(n * K);
  probsM = new Float32Array(n * K);
  gcn.loss(graph.community, labeledNodes, probsG, false);
  mlp.loss(graph.community, labeledNodes, probsM, false);
  step = 0;
  chart.reset();
  record();
  draw();
}

const argmax = (p: Float32Array, i: number) => {
  let b = 0;
  for (let c = 1; c < K; c++) if (p[i * K + c] > p[i * K + b]) b = c;
  return b;
};
/** Accuratezza sui nodi senza etichetta (quelli da indovinare). */
function accuracy(p: Float32Array): number {
  let ok = 0;
  let tot = 0;
  for (let i = 0; i < graph.n; i++) {
    if (labeledNodes.includes(i)) continue;
    tot++;
    if (argmax(p, i) === graph.community[i]) ok++;
  }
  return ok / tot;
}

function record(): void {
  const a = accuracy(probsG);
  const b = accuracy(probsM);
  chart.push(step, [a, b]);
  $('#acc-gcn').textContent = `${(a * 100).toFixed(0)}%`;
  $('#acc-mlp').textContent = `${(b * 100).toFixed(0)}%`;
  $('#step').textContent = String(step);
}

function draw(): void {
  const dpr = canvas.width / W;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const probs = s.show === 'gcn' ? probsG : probsM;
  const visible = (i: number) => hover < 0 || hopDist[i] <= s.layers;
  ctx.lineWidth = 1;
  for (const [a, b] of graph.edges) {
    const na = nodes[a];
    const nb = nodes[b];
    const inField = hover >= 0 && visible(a) && visible(b);
    ctx.strokeStyle = inField ? 'rgba(0,0,0,0.45)' : hover >= 0 ? 'rgba(0,0,0,0.05)' : 'rgba(0,0,0,0.15)';
    ctx.beginPath();
    ctx.moveTo(na.x!, na.y!);
    ctx.lineTo(nb.x!, nb.y!);
    ctx.stroke();
  }
  nodes.forEach((d, i) => {
    const c = argmax(probs, i);
    const conf = probs[i * K + c];
    const alpha = (0.25 + 0.75 * Math.max(0, (conf - 1 / K) / (1 - 1 / K))) * (visible(i) ? 1 : 0.15);
    const r = labeledNodes.includes(i) ? 8 : 6.5;
    ctx.beginPath();
    ctx.arc(d.x!, d.y!, r, 0, Math.PI * 2);
    ctx.fillStyle = css(COLORS[c], alpha);
    ctx.fill();
    ctx.lineWidth = labeledNodes.includes(i) ? 2.6 : 1;
    ctx.strokeStyle = labeledNodes.includes(i) ? '#111' : visible(i) ? '#fff' : 'rgba(255,255,255,0.3)';
    ctx.stroke();
    if (c !== graph.community[i] && visible(i)) {
      ctx.strokeStyle = '#c0392b';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(d.x! + 4, d.y! - 9);
      ctx.lineTo(d.x! + 10, d.y! - 3);
      ctx.moveTo(d.x! + 10, d.y! - 9);
      ctx.lineTo(d.x! + 4, d.y! - 3);
      ctx.stroke();
    }
    if (i === hover) {
      ctx.strokeStyle = '#111';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(d.x!, d.y!, 12, 0, Math.PI * 2);
      ctx.stroke();
    }
  });
  drawEmbedding();
}

function drawEmbedding(): void {
  const dpr = eCanvas.width / EW;
  eCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  eCtx.clearRect(0, 0, EW, EH);
  const l = gcn.layers[0];
  const P = pca2(l.H, graph.n, l.nOut);
  let max = 1e-6;
  for (const v of P) max = Math.max(max, Math.abs(v));
  for (let i = 0; i < graph.n; i++) {
    const x = EW / 2 + (P[2 * i] / max) * (EW / 2 - 12);
    const y = EH / 2 - (P[2 * i + 1] / max) * (EH / 2 - 12);
    eCtx.beginPath();
    eCtx.arc(x, y, labeledNodes.includes(i) ? 6 : 4.5, 0, Math.PI * 2);
    eCtx.fillStyle = css(COLORS[graph.community[i]], 0.85);
    eCtx.fill();
    eCtx.lineWidth = labeledNodes.includes(i) ? 2.2 : 1;
    eCtx.strokeStyle = labeledNodes.includes(i) ? '#111' : '#fff';
    eCtx.stroke();
  }
}

function pick(e: PointerEvent): void {
  const r = canvas.getBoundingClientRect();
  const x = ((e.clientX - r.left) / r.width) * W;
  const y = ((e.clientY - r.top) / r.height) * H;
  let best = -1;
  let bd = 16 ** 2;
  nodes.forEach((d, i) => {
    const dd = (d.x! - x) ** 2 + (d.y! - y) ** 2;
    if (dd < bd) [best, bd] = [i, dd];
  });
  hover = best;
  if (best >= 0) {
    hopDist = hops(graph, best);
    const inField = hopDist.filter((h) => h <= s.layers).length - 1;
    const known = labeledNodes.filter((i) => hopDist[i] <= s.layers).length;
    const p = probsG.subarray(best * K, best * K + K);
    $('#hover-info').innerHTML =
      `Nodo ${best + 1}, comunità vera <b style="color:${css(COLORS[graph.community[best]])}">${graph.community[best] + 1}</b>. ` +
      `Con ${s.layers} ${s.layers === 1 ? 'strato' : 'strati'} riceve messaggi da <b>${inField}</b> nodi, di cui <b>${known}</b> con etichetta nota. ` +
      `GCN: ${Array.from(p, (v, c) => `${c + 1}: ${(v * 100).toFixed(0)}%`).join(' · ')}`;
  } else $('#hover-info').textContent = '';
  draw();
}
canvas.addEventListener('pointermove', pick);
canvas.addEventListener('pointerdown', pick);
canvas.addEventListener('pointerleave', () => {
  hover = -1;
  draw();
});

function setPlaying(p: boolean): void {
  playing = p;
  $('#play').textContent = p ? '⏸ Pausa' : '▶ Avvia';
}
$<HTMLButtonElement>('#play').onclick = () => {
  if (step >= MAX_STEPS) reset();
  setPlaying(!playing);
};
$<HTMLButtonElement>('#reset').onclick = reset;
$<HTMLButtonElement>('#graph').onclick = () => {
  s.seed++;
  newGraph();
};

function loop(): void {
  requestAnimationFrame(loop);
  if (!playing) return;
  for (let k = 0; k < 1 && step < MAX_STEPS; k++) {
    gcn.step(graph.community, labeledNodes, probsG, s.lr);
    mlp.step(graph.community, labeledNodes, probsM, s.lr);
    step++;
  }
  gcn.loss(graph.community, labeledNodes, probsG, false);
  mlp.loss(graph.community, labeledNodes, probsM, false);
  record();
  chart.draw();
  draw();
  if (step >= MAX_STEPS) setPlaying(false);
}

newGraph();
requestAnimationFrame(loop);
