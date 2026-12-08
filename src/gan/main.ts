import '../style.css';
import GUI from 'lil-gui';
import { createRng, gaussian } from '../util/random';
import { setupCanvas } from '../viz/heatmap';
import { diverging } from '../viz/colors';
import { MultiChart } from '../viz/multiChart';
import { Gan, TARGETS, type GanParams, type TargetName } from './model';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;

const state = { target: 'otto' as TargetName, hidden: 64, lrG: 0.001, lrD: 0.001, batch: 32, dSteps: 1, arrows: true, seed: 1 };
const params = (): GanParams => ({ lrG: state.lrG, lrD: state.lrD, batch: state.batch, dSteps: state.dSteps });

const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
gui.add(state, 'target', Object.fromEntries(Object.entries(TARGETS).map(([k, v]) => [v.label, k]))).name('Dati veri').onChange(reset);
gui.add(state, 'hidden', [16, 32, 64, 128]).name('Neuroni per strato').onChange(reset);
gui.add(state, 'lrG', [0.0003, 0.001, 0.003, 0.01]).name('Learning rate G');
gui.add(state, 'lrD', [0.0003, 0.001, 0.003, 0.01]).name('Learning rate D');
gui.add(state, 'batch', [8, 16, 32, 64]).name('Batch');
gui.add(state, 'dSteps', [1, 2, 5]).name('Passi di D per passo di G');
gui.add(state, 'arrows').name('Frecce del gradiente').onChange(() => draw());
gui.add({ f: () => { state.seed++; reset(); } }, 'f').name('Nuovo seme');
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent =
  'Se il discriminatore è troppo forte (più passi, learning rate più alto) il suo giudizio diventa netto e il generatore riceve gradienti poco utili; se è troppo debole, il generatore non ha una guida. Trovare l’equilibrio è la parte difficile delle GAN.';
$('#controls').appendChild(tip);

let gan: Gan;
let playing = false;
const SIZE = 440;
const DOMAIN = 2.4;
const fieldCanvas = $<HTMLCanvasElement>('#field');
const fieldCtx = setupCanvas(fieldCanvas, SIZE, SIZE);
const noiseCanvas = $<HTMLCanvasElement>('#noise');
const NOISE_W = 420;
const noiseCtx = setupCanvas(noiseCanvas, NOISE_W, 200);
const chart = new MultiChart(
  $('#chart'),
  [
    { label: 'D sui veri', color: '#2b7bb9' },
    { label: 'D sui falsi', color: '#d62728' },
    { label: 'perdita D', color: '#7f7f7f', dash: true },
  ],
  { width: 420, height: 200, xLabel: 'passo' },
);

// Campioni fissi: gli stessi z a ogni disegno, così i punti si muovono con continuità.
const viz = createRng(99);
const real: [number, number][] = [];
const zs: [number, number][] = Array.from({ length: 500 }, () => [gaussian(viz), gaussian(viz)]);
const GRID_Z = 15;
const gridZ: [number, number][] = [];
for (let i = 0; i < GRID_Z; i++) for (let j = 0; j < GRID_Z; j++) gridZ.push([-2 + (4 * j) / (GRID_Z - 1), 2 - (4 * i) / (GRID_Z - 1)]);

function reset(): void {
  gan = new Gan(state.target, state.hidden, state.seed);
  const rng = createRng(7);
  real.length = 0;
  for (let k = 0; k < 600; k++) real.push(TARGETS[state.target].sample(rng));
  chart.reset();
  draw();
  stats();
}

const px = (v: number) => ((v + DOMAIN) / (2 * DOMAIN)) * SIZE;
const py = (v: number) => ((DOMAIN - v) / (2 * DOMAIN)) * SIZE;
const bg = document.createElement('canvas');
const G = 64;
bg.width = bg.height = G;
const bgCtx = bg.getContext('2d')!;
const bgImg = bgCtx.createImageData(G, G);

function draw(): void {
  const ctx = fieldCtx;
  const dpr = fieldCanvas.width / SIZE;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  for (let r = 0; r < G; r++) {
    for (let c = 0; c < G; c++) {
      const x = -DOMAIN + (2 * DOMAIN * (c + 0.5)) / G;
      const y = DOMAIN - (2 * DOMAIN * (r + 0.5)) / G;
      diverging((2 * gan.judge(x, y) - 1) * 0.75, bgImg.data, (r * G + c) * 4);
    }
  }
  bgCtx.putImageData(bgImg, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(bg, 0, 0, SIZE, SIZE);
  ctx.fillStyle = 'rgba(60,60,60,0.55)';
  for (const [x, y] of real) ctx.fillRect(px(x) - 1.2, py(y) - 1.2, 2.4, 2.4);
  const fakes = zs.map((z) => Array.from(gan.generate(z)) as [number, number]);
  ctx.fillStyle = 'rgba(214,39,40,0.8)';
  for (const [x, y] of fakes) {
    ctx.beginPath();
    ctx.arc(px(x), py(y), 2, 0, Math.PI * 2);
    ctx.fill();
  }
  if (state.arrows) {
    ctx.strokeStyle = 'rgba(20,20,20,0.7)';
    ctx.lineWidth = 1;
    for (let k = 0; k < 80; k++) {
      const p = Float32Array.from(fakes[k]);
      const [dx, dy] = gan.push(p);
      const len = Math.hypot(dx, dy);
      if (len < 1e-6) continue;
      const L = Math.min(22, 6 + len * 40);
      const [x0, y0] = [px(p[0]), py(p[1])];
      const [x1, y1] = [x0 + (dx / len) * L, y0 - (dy / len) * L];
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      const a = Math.atan2(y1 - y0, x1 - x0);
      ctx.lineTo(x1 - 4 * Math.cos(a - 0.5), y1 - 4 * Math.sin(a - 0.5));
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - 4 * Math.cos(a + 0.5), y1 - 4 * Math.sin(a + 0.5));
      ctx.stroke();
    }
  }
  drawNoise();
}

/** Griglia dello spazio del rumore e la sua immagine attraverso il generatore. */
function drawNoise(): void {
  const ctx = noiseCtx;
  const dpr = noiseCanvas.width / NOISE_W;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, NOISE_W, 200);
  const color = (i: number, j: number) => `hsl(${(j / GRID_Z) * 300}, 65%, ${35 + (i / GRID_Z) * 35}%)`;
  const panel = (ox: number, w: number, range: number, pts: [number, number][]) => {
    ctx.strokeStyle = '#ddd';
    ctx.strokeRect(ox + 0.5, 0.5, w - 1, 199);
    const qx = (v: number) => ox + ((v + range) / (2 * range)) * w;
    const qy = (v: number) => ((range - v) / (2 * range)) * 200;
    // linee della griglia deformata
    ctx.lineWidth = 0.7;
    for (let i = 0; i < GRID_Z; i++) {
      for (let j = 0; j < GRID_Z; j++) {
        const p = pts[i * GRID_Z + j];
        ctx.strokeStyle = color(i, j);
        if (j + 1 < GRID_Z) {
          const q = pts[i * GRID_Z + j + 1];
          ctx.beginPath();
          ctx.moveTo(qx(p[0]), qy(p[1]));
          ctx.lineTo(qx(q[0]), qy(q[1]));
          ctx.stroke();
        }
        if (i + 1 < GRID_Z) {
          const q = pts[(i + 1) * GRID_Z + j];
          ctx.beginPath();
          ctx.moveTo(qx(p[0]), qy(p[1]));
          ctx.lineTo(qx(q[0]), qy(q[1]));
          ctx.stroke();
        }
      }
    }
  };
  panel(0, 200, 2.4, gridZ);
  panel(220, 200, DOMAIN, gridZ.map((z) => Array.from(gan.generate(z)) as [number, number]));
  ctx.fillStyle = '#666';
  ctx.font = '11px system-ui';
  ctx.fillText('rumore z', 6, 14);
  ctx.fillText('G(z)', 226, 14);
}

function stats(): void {
  $('#steps').textContent = gan.steps.toLocaleString('it');
  const f = (v: number) => (Number.isNaN(v) ? '–' : v.toFixed(3));
  $('#loss-d').textContent = f(gan.lossD);
  $('#loss-g').textContent = f(gan.lossG);
  $('#d-real').textContent = f(gan.dReal);
  $('#d-fake').textContent = f(gan.dFake);
}

const playBtn = $<HTMLButtonElement>('#play');
playBtn.onclick = () => {
  playing = !playing;
  playBtn.textContent = playing ? '⏸ Pausa' : '▶ Avvia';
};
$<HTMLButtonElement>('#reset').onclick = reset;

let frame = 0;
function loop(): void {
  requestAnimationFrame(loop);
  if (!playing) return;
  frame++;
  const t0 = performance.now();
  while (performance.now() - t0 < 14) gan.step(params());
  chart.push(gan.steps, [gan.dReal, gan.dFake, gan.lossD]);
  if (frame % 2 === 0) {
    draw();
    chart.draw();
    stats();
  }
}

reset();
requestAnimationFrame(loop);
