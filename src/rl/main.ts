import '../style.css';
import GUI from 'lil-gui';
import { createRng } from '../util/random';
import { setupCanvas } from '../viz/heatmap';
import { diverging } from '../viz/colors';
import { MultiChart } from '../viz/multiChart';
import { ACTION_NAMES, ACTIONS, GridWorld } from './env';
import { NetAgent, TableAgent, chooseAction, type Agent, type QParams } from './agents';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;

const state = {
  agent: 'table' as 'table' | 'net',
  gamma: 0.95,
  alpha: 0.5,
  learningRate: 0.003,
  epsilon: 0.2,
  wind: 0,
  speed: 20,
  seed: 1,
};
const qp: QParams = { gamma: state.gamma, alpha: state.alpha, learningRate: state.learningRate };
const syncParams = () => {
  qp.gamma = state.gamma;
  qp.alpha = state.alpha;
  qp.learningRate = state.learningRate;
  env.wind = state.wind;
};

const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
gui.add(state, 'agent', { 'Tabella Q': 'table', 'Rete neurale (DQN)': 'net' }).name('Agente').onChange(reset);
gui.add(state, 'gamma', [0.5, 0.8, 0.9, 0.95, 0.99]).name('γ (peso del futuro)').onChange(syncParams);
gui.add(state, 'epsilon', [0, 0.05, 0.1, 0.2, 0.5, 1]).name('ε (esplorazione)');
gui.add(state, 'alpha', [0.05, 0.1, 0.3, 0.5, 1]).name('α (tabella)').onChange(syncParams);
gui.add(state, 'learningRate', [0.001, 0.003, 0.01]).name('Learning rate (rete)').onChange(syncParams);
gui.add(state, 'wind', { nessuno: 0, '10%': 0.1, '30%': 0.3 }).name('Vento (mossa a caso)').onChange(syncParams);
gui.add(state, 'speed', { 'un passo alla volta': 0.2, lenta: 1, normale: 20, veloce: 300 }).name('Velocità');
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent =
  "La tabella ha un numero per ogni casella e azione: funziona perché il mondo è piccolo. Con milioni di stati (le immagini di un videogioco) non si può: allora si usa una rete neurale che stima Q, come nel Deep Q-Network che imparò i giochi Atari. Qui la rete riceve la casella e restituisce i 4 valori.";
$('#controls').appendChild(tip);

const env = new GridWorld();
let rng = createRng(state.seed);
let agent: Agent;
let pos = env.start;
let trail: number[] = [];
let episodes = 0;
let steps = 0;
let epSteps = 0;
let epReward = 0;
let recent: { win: boolean; len: number }[] = [];
let playing = false;
let greedyRun: number[] | null = null;
let hover = -1;
const chart = new MultiChart($('#chart'), [{ label: 'media su 20 episodi', color: '#2b7bb9' }, { label: 'singolo episodio', color: '#bbb' }], {
  width: 420,
  height: 200,
  xLabel: 'episodio',
});
let rewards: number[] = [];

function reset(): void {
  rng = createRng(state.seed);
  syncParams();
  agent = state.agent === 'table' ? new TableAgent(env.nStates, qp) : new NetAgent(env.nStates, qp, rng);
  pos = env.start;
  trail = [pos];
  episodes = steps = epSteps = 0;
  epReward = 0;
  recent = [];
  rewards = [];
  greedyRun = null;
  chart.reset();
  draw();
  stats();
}

function stepAgent(): void {
  const a = chooseAction(agent.q(pos), state.epsilon, rng);
  const r = env.step(pos, a, rng);
  agent.learn(pos, a, r.r, r.s, r.done);
  epReward += r.r;
  pos = r.s;
  trail.push(pos);
  steps++;
  epSteps++;
  if (r.done || epSteps >= 100) {
    episodes++;
    recent.push({ win: r.done && r.r > 0, len: epSteps });
    if (recent.length > 50) recent.shift();
    rewards.push(epReward);
    const last = rewards.slice(-20);
    chart.push(episodes, [last.reduce((s, v) => s + v, 0) / last.length, epReward]);
    pos = env.start;
    trail = [pos];
    epSteps = 0;
    epReward = 0;
  }
}

// ---- Disegno ----
const CELL = 54;
const canvas = $<HTMLCanvasElement>('#grid');
const GW = env.W * CELL;
const GH = env.H * CELL;
const ctx = setupCanvas(canvas, GW, GH);
const rgb = new Uint8ClampedArray(4);

function draw(): void {
  const dpr = canvas.width / GW;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, GW, GH);
  const values = Array.from({ length: env.nStates }, (_, s) => Math.max(...agent.q(s)));
  let maxAbs = 1e-6;
  values.forEach((v, s) => {
    if (env.cells[s] !== 'wall' && !env.isTerminal(s)) maxAbs = Math.max(maxAbs, Math.abs(v));
  });
  for (let s = 0; s < env.nStates; s++) {
    const x = (s % env.W) * CELL;
    const y = Math.floor(s / env.W) * CELL;
    const c = env.cells[s];
    if (c === 'wall') ctx.fillStyle = '#3a3f44';
    else if (c === 'goal') ctx.fillStyle = '#2f9e55';
    else if (c === 'trap') ctx.fillStyle = '#c0392b';
    else {
      diverging(values[s] / maxAbs, rgb, 0);
      ctx.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
    }
    ctx.fillRect(x + 1, y + 1, CELL - 2, CELL - 2);
    ctx.fillStyle = '#fff';
    ctx.font = 'bold 13px system-ui';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    if (c === 'goal') ctx.fillText('+1', x + CELL / 2, y + CELL / 2);
    else if (c === 'trap') ctx.fillText('−1', x + CELL / 2, y + CELL / 2);
    if (c === 'wall' || env.isTerminal(s)) continue;
    if (c === 'start') {
      ctx.fillStyle = '#222';
      ctx.font = '10px system-ui';
      ctx.fillText('S', x + 8, y + 10);
    }
    // freccia dell'azione migliore
    const q = agent.q(s);
    let best = 0;
    for (let a = 1; a < 4; a++) if (q[a] > q[best]) best = a;
    if (q[0] === q[1] && q[1] === q[2] && q[2] === q[3]) continue;
    const [dx, dy] = ACTIONS[best];
    const cx = x + CELL / 2;
    const cy = y + CELL / 2;
    ctx.strokeStyle = 'rgba(20,20,20,0.75)';
    ctx.fillStyle = 'rgba(20,20,20,0.75)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx - dx * 12, cy - dy * 12);
    ctx.lineTo(cx + dx * 12, cy + dy * 12);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx + dx * 16, cy + dy * 16);
    ctx.lineTo(cx + dx * 9 - dy * 5, cy + dy * 9 + dx * 5);
    ctx.lineTo(cx + dx * 9 + dy * 5, cy + dy * 9 - dx * 5);
    ctx.fill();
  }
  if (hover >= 0) {
    ctx.strokeStyle = '#111';
    ctx.lineWidth = 2;
    ctx.strokeRect((hover % env.W) * CELL + 1, Math.floor(hover / env.W) * CELL + 1, CELL - 2, CELL - 2);
  }
  const path = greedyRun ?? trail;
  const center = (s: number): [number, number] => [(s % env.W) * CELL + CELL / 2, Math.floor(s / env.W) * CELL + CELL / 2];
  ctx.strokeStyle = greedyRun ? 'rgba(17,17,17,0.9)' : 'rgba(214,39,40,0.6)';
  ctx.lineWidth = greedyRun ? 4 : 2.5;
  ctx.beginPath();
  path.slice(-40).forEach((s, i) => {
    const [x, y] = center(s);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  if (!greedyRun) {
    const [ax, ay] = center(pos);
    ctx.fillStyle = '#d62728';
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(ax, ay, 10, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
  updateQBox();
}

function updateQBox(): void {
  const el = $('#qbox');
  const s = hover >= 0 ? hover : pos;
  if (env.cells[s] === 'wall' || env.isTerminal(s)) {
    el.textContent = 'Casella senza azioni.';
    return;
  }
  const q = agent.q(s);
  el.innerHTML = `<b>Casella (${(s % env.W) + 1}, ${Math.floor(s / env.W) + 1})</b><br>` + ACTION_NAMES.map((n, a) => `${n}: <b>${q[a].toFixed(3)}</b>`).join(' · ');
}

function stats(): void {
  $('#episodes').textContent = episodes.toLocaleString('it');
  $('#steps').textContent = steps.toLocaleString('it');
  if (recent.length) {
    $('#wins').textContent = `${recent.filter((r) => r.win).length} su ${recent.length}`;
    $('#ep-len').textContent = (recent.reduce((s, r) => s + r.len, 0) / recent.length).toFixed(1);
  } else {
    $('#wins').textContent = '–';
    $('#ep-len').textContent = '–';
  }
}

function cellAt(e: PointerEvent): number {
  const r = canvas.getBoundingClientRect();
  const cx = Math.floor(((e.clientX - r.left) / r.width) * env.W);
  const cy = Math.floor(((e.clientY - r.top) / r.height) * env.H);
  return cx >= 0 && cx < env.W && cy >= 0 && cy < env.H ? cy * env.W + cx : -1;
}
canvas.addEventListener('pointermove', (e) => {
  hover = cellAt(e);
  if (!playing) draw();
});
canvas.addEventListener('pointerleave', () => {
  hover = -1;
  if (!playing) draw();
});
canvas.addEventListener('pointerdown', (e) => {
  const s = cellAt(e);
  if (s < 0 || env.cells[s] === 'start' || env.isTerminal(s)) return;
  env.cells[s] = env.cells[s] === 'wall' ? 'empty' : 'wall';
  if (pos === s) pos = env.start;
  draw();
});

const playBtn = $<HTMLButtonElement>('#play');
playBtn.onclick = () => {
  playing = !playing;
  greedyRun = null;
  playBtn.textContent = playing ? '⏸ Pausa' : '▶ Avvia';
};
$<HTMLButtonElement>('#reset').onclick = reset;
$<HTMLButtonElement>('#greedy').onclick = () => {
  // Un episodio senza esplorazione: sempre l'azione migliore secondo Q.
  let s = env.start;
  const path = [s];
  const r = createRng(5);
  for (let t = 0; t < 60; t++) {
    const res = env.step(s, chooseAction(agent.q(s), 0, r), r);
    s = res.s;
    path.push(s);
    if (res.done) break;
  }
  greedyRun = path;
  playing = false;
  playBtn.textContent = '▶ Avvia';
  draw();
};

let acc = 0;
function loop(): void {
  requestAnimationFrame(loop);
  if (!playing) return;
  acc += state.speed;
  const t0 = performance.now();
  while (acc >= 1 && performance.now() - t0 < 20) {
    stepAgent();
    acc--;
  }
  if (acc > 1) acc = 0;
  draw();
  chart.draw();
  stats();
}

reset();
requestAnimationFrame(loop);
