import '../style.css';
import GUI from 'lil-gui';
import { createRng, gaussian } from '../util/random';
import { setupCanvas } from '../viz/heatmap';
import { MultiChart } from '../viz/multiChart';
import { Ema } from '../deep/loop';
import { TARGETS, type TargetName } from '../gan/model';
import { Diffusion, makeSchedule, noisy, type Schedule } from './ddpm';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
const state = { target: 'anello' as TargetName, T: 50, hidden: 64, lr: 0.003, batch: 128, speed: 'normale', seed: 1 };
const N_POINTS = 600;
const N_TRAILS = 12;
const SIZE = 400;
const VIEW = 2.6;
const toPx = (v: number) => ((v + VIEW) / (2 * VIEW)) * SIZE;
const toPy = (v: number) => ((VIEW - v) / (2 * VIEW)) * SIZE;

const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
gui.add(state, 'target', Object.fromEntries(Object.entries(TARGETS).map(([k, v]) => [v.label, k]))).name('Dati veri').onChange(reset);
gui.add(state, 'T', [10, 20, 50, 100]).name('Passi di rumore T').onChange(reset);
gui.add(state, 'hidden', [32, 64, 128]).name('Neuroni per strato').onChange(reset);
gui.add(state, 'lr', [0.001, 0.003, 0.01]).name('Learning rate');
gui.add(state, 'speed', ['lenta', 'normale', 'veloce']).name('Velocità di generazione');
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent =
  'Premi Genera subito, con la rete non allenata: i punti restano una nuvola. Poi allena una decina di secondi e genera di nuovo. Con T piccolo ogni passo deve togliere tanto rumore insieme, e il risultato è più impreciso.';
$('#controls').appendChild(tip);

let sched: Schedule;
let model: Diffusion;
let rng = createRng(1);
let real: [number, number][] = [];
let fixedEps: [number, number][] = [];
let playing = false;
const ema = new Ema(0.02);

const fwdCanvas = $<HTMLCanvasElement>('#forward');
const fwdCtx = setupCanvas(fwdCanvas, SIZE, SIZE);
const revCanvas = $<HTMLCanvasElement>('#reverse');
const revCtx = setupCanvas(revCanvas, SIZE, SIZE);
const slider = $<HTMLInputElement>('#t-slider');
const chart = new MultiChart($('#chart'), [{ label: 'errore sul rumore (media mobile)', color: '#6a3d9a' }], {
  width: 420,
  height: 150,
  xLabel: 'passo',
  emptyText: 'Premi Allena',
});

function reset(): void {
  rng = createRng(state.seed);
  sched = makeSchedule(state.T);
  model = new Diffusion(sched, state.hidden, createRng(state.seed + 1));
  real = Array.from({ length: N_POINTS }, () => TARGETS[state.target].sample(rng));
  fixedEps = real.map(() => [gaussian(rng), gaussian(rng)]);
  slider.max = String(state.T);
  slider.value = String(Math.min(+slider.value, state.T));
  gen = null;
  ema.reset();
  chart.reset();
  drawForward();
  drawReverse();
  updateStats();
}

function background(ctx: CanvasRenderingContext2D): void {
  const dpr = ctx.canvas.width / SIZE;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#fbfbf9';
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.strokeStyle = 'rgba(0,0,0,0.08)';
  ctx.beginPath();
  ctx.moveTo(toPx(0), 0);
  ctx.lineTo(toPx(0), SIZE);
  ctx.moveTo(0, toPy(0));
  ctx.lineTo(SIZE, toPy(0));
  ctx.stroke();
}

function dots(ctx: CanvasRenderingContext2D, pts: ArrayLike<number>, n: number, color: string, r = 2.2): void {
  ctx.fillStyle = color;
  for (let i = 0; i < n; i++) {
    ctx.beginPath();
    ctx.arc(toPx(pts[2 * i]), toPy(pts[2 * i + 1]), r, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawForward(): void {
  const t = +slider.value;
  background(fwdCtx);
  const pts = new Float32Array(N_POINTS * 2);
  real.forEach((x0, i) => {
    const p = noisy(x0, fixedEps[i], sched, t);
    pts[2 * i] = p[0];
    pts[2 * i + 1] = p[1];
  });
  // Cerchio del rumore puro (raggio 2 deviazioni standard), per riferimento
  fwdCtx.strokeStyle = 'rgba(106,61,154,0.35)';
  fwdCtx.setLineDash([4, 4]);
  fwdCtx.beginPath();
  fwdCtx.arc(toPx(0), toPy(0), (2 / (2 * VIEW)) * SIZE, 0, Math.PI * 2);
  fwdCtx.stroke();
  fwdCtx.setLineDash([]);
  dots(fwdCtx, pts, N_POINTS, t === 0 ? '#555' : `rgba(${85 + (t / state.T) * 21},${85 - (t / state.T) * 24},${85 + (t / state.T) * 69},0.8)`);
  const ab = sched.alphaBar[t];
  $('#t-value').textContent = String(t);
  $('#t-info').innerHTML = `ᾱ<sub>t</sub> = ${ab.toFixed(3)}: il punto è ${(Math.sqrt(ab) * 100).toFixed(0)}% dato e ${(Math.sqrt(1 - ab) * 100).toFixed(0)}% rumore (in ampiezza). Il cerchio tratteggiato contiene circa l'86% del rumore puro.`;
}
slider.oninput = drawForward;

// ---- Generazione animata ----
let gen: { P: Float32Array; t: number; trails: number[][]; rng: ReturnType<typeof createRng>; wait: number } | null = null;
let lastGen: Float32Array | null = null;
$<HTMLButtonElement>('#generate').onclick = () => {
  const r = createRng(Math.floor(Math.random() * 1e9));
  const P = new Float32Array(N_POINTS * 2).map(() => gaussian(r));
  gen = { P, t: state.T, trails: Array.from({ length: N_TRAILS }, (_, i) => [P[2 * i], P[2 * i + 1]]), rng: r, wait: 0 };
  lastGen = null;
};
const showField = $<HTMLInputElement>('#show-field');
showField.onchange = () => drawReverse();

function drawReverse(): void {
  background(revCtx);
  // punti veri, tenui, come riferimento
  dots(revCtx, real.flat(), N_POINTS, 'rgba(0,0,0,0.09)', 2);
  const t = gen ? Math.max(1, gen.t) : 1;
  if (showField.checked && gen) {
    const G = 15;
    const P = new Float32Array(G * G * 2);
    for (let r = 0; r < G; r++)
      for (let c = 0; c < G; c++) {
        P[2 * (r * G + c)] = -VIEW + ((c + 0.5) / G) * 2 * VIEW;
        P[2 * (r * G + c) + 1] = VIEW - ((r + 0.5) / G) * 2 * VIEW;
      }
    const eps = model.predictNoise(P, G * G, t);
    // spostamento del passo deterministico, amplificato per vederlo
    const c = sched.beta[t] / Math.sqrt(1 - sched.alphaBar[t]);
    revCtx.strokeStyle = 'rgba(106,61,154,0.45)';
    revCtx.lineWidth = 1.2;
    for (let k = 0; k < G * G; k++) {
      const x = P[2 * k];
      const y = P[2 * k + 1];
      const nx = x / Math.sqrt(sched.alpha[t]) - (c * eps[2 * k]) / Math.sqrt(sched.alpha[t]);
      const ny = y / Math.sqrt(sched.alpha[t]) - (c * eps[2 * k + 1]) / Math.sqrt(sched.alpha[t]);
      let dx = nx - x;
      let dy = ny - y;
      const len = Math.hypot(dx, dy) || 1;
      const L = Math.min(0.15, len * 4);
      dx = (dx / len) * L;
      dy = (dy / len) * L;
      const [x0, y0, x1, y1] = [toPx(x), toPy(y), toPx(x + dx), toPy(y + dy)];
      revCtx.beginPath();
      revCtx.moveTo(x0, y0);
      revCtx.lineTo(x1, y1);
      const a = Math.atan2(y1 - y0, x1 - x0);
      revCtx.lineTo(x1 - 4 * Math.cos(a - 0.5), y1 - 4 * Math.sin(a - 0.5));
      revCtx.moveTo(x1, y1);
      revCtx.lineTo(x1 - 4 * Math.cos(a + 0.5), y1 - 4 * Math.sin(a + 0.5));
      revCtx.stroke();
    }
  }
  const P = gen?.P ?? lastGen;
  if (gen) {
    revCtx.lineWidth = 1;
    revCtx.strokeStyle = 'rgba(214,39,40,0.35)';
    for (const tr of gen.trails) {
      revCtx.beginPath();
      for (let k = 0; k < tr.length; k += 2) {
        if (k === 0) revCtx.moveTo(toPx(tr[k]), toPy(tr[k + 1]));
        else revCtx.lineTo(toPx(tr[k]), toPy(tr[k + 1]));
      }
      revCtx.stroke();
    }
  }
  if (P) dots(revCtx, P, N_POINTS, 'rgba(214,39,40,0.75)');
  if (!P) {
    revCtx.fillStyle = '#888';
    revCtx.font = '13px system-ui';
    revCtx.textAlign = 'center';
    revCtx.fillText('Premi «Genera dal rumore»', SIZE / 2, SIZE / 2);
  }
  $('#gen-info').textContent = gen ? `Passo ${gen.t} di ${state.T}: ${gen.t === state.T ? 'rumore puro' : 'tolgo un po’ del rumore stimato…'}` : lastGen ? 'Fatto: i punti rossi sono nuovi, generati dalla rete; in grigio i dati veri.' : '';
}

function genTick(): void {
  if (!gen) return;
  const every = state.speed === 'lenta' ? 12 : state.speed === 'normale' ? 4 : 1;
  if (++gen.wait < every) return;
  gen.wait = 0;
  if (gen.t >= 1) {
    model.reverseStep(gen.P, N_POINTS, gen.t, gen.rng);
    gen.trails.forEach((tr, i) => tr.push(gen!.P[2 * i], gen!.P[2 * i + 1]));
    gen.t--;
  }
  drawReverse();
  if (gen.t < 1) {
    lastGen = gen.P;
    const trails = gen.trails;
    gen = null;
    drawReverse();
    // lascia visibili le traiettorie finali
    revCtx.strokeStyle = 'rgba(214,39,40,0.2)';
    for (const tr of trails) {
      revCtx.beginPath();
      for (let k = 0; k < tr.length; k += 2) {
        if (k === 0) revCtx.moveTo(toPx(tr[k]), toPy(tr[k + 1]));
        else revCtx.lineTo(toPx(tr[k]), toPy(tr[k + 1]));
      }
      revCtx.stroke();
    }
  }
}

function updateStats(): void {
  $('#steps').textContent = model.steps.toLocaleString('it');
  $('#loss').textContent = Number.isNaN(ema.value) ? '–' : ema.value.toFixed(3);
}

function setPlaying(p: boolean): void {
  playing = p;
  $('#play').textContent = p ? '⏸ Pausa' : '▶ Allena';
}
$<HTMLButtonElement>('#play').onclick = () => setPlaying(!playing);
$<HTMLButtonElement>('#reset').onclick = reset;

let frame = 0;
function loop(): void {
  requestAnimationFrame(loop);
  frame++;
  if (playing) {
    const t0 = performance.now();
    while (performance.now() - t0 < (gen ? 8 : 14)) {
      ema.push(model.train(() => TARGETS[state.target].sample(rng), state.batch, state.lr));
      if (model.steps % 25 === 0) chart.push(model.steps, [ema.value]);
    }
    if (frame % 10 === 0) {
      chart.draw();
      updateStats();
    }
  }
  genTick();
}

reset();
requestAnimationFrame(loop);
