import '../style.css';
import GUI from 'lil-gui';
import { PROVERBI } from '../text/corpus';
import { MultiChart } from '../viz/multiChart';
import { Bpe, encode, pretokenize, type Merge } from './bpe';

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
const state = { maxMerges: 300, speed: 'normale', lines: 14 };
const SAMPLE = () => PROVERBI.split('\n').slice(0, state.lines).join('\n');

const gui = new GUI({ container: $('#controls'), title: 'Parametri', width: 260 });
gui.add(state, 'maxMerges', [50, 100, 300, 1000]).name('Fusioni massime');
gui.add(state, 'speed', ['lenta', 'normale', 'veloce']).name('Velocità');
gui.add(state, 'lines', [6, 14, 30]).name('Proverbi mostrati').onChange(() => render());
const tip = document.createElement('p');
tip.className = 'hint';
tip.textContent = `Il testo sono ${PROVERBI.split('\n').length} proverbi italiani. Fai qualche fusione a mano con «Una fusione» e guarda quali coppie vengono scelte, poi lascia andare.`;
$('#controls').appendChild(tip);

let bpe: Bpe;
let playing = false;
let last: Merge | null = null;
const chart = new MultiChart($('#chart'), [{ label: 'caratteri per token', color: '#4e79a7' }], {
  width: 420,
  height: 150,
  xLabel: 'fusioni',
  emptyText: 'Premi Avvia',
});

/** Colore stabile per un token: tinta ricavata dal testo del token. */
function color(tok: string): string {
  let h = 2166136261;
  for (const c of tok) h = Math.imul(h ^ c.codePointAt(0)!, 16777619);
  return `hsl(${(h >>> 0) % 360} 70% 86%)`;
}

function tokenSpans(el: HTMLElement, tokens: string[]): void {
  el.replaceChildren();
  for (const t of tokens) {
    if (t === '\n') {
      el.appendChild(document.createElement('br'));
      continue;
    }
    const s = document.createElement('span');
    s.className = 'tok';
    s.textContent = t;
    s.style.background = color(t);
    if (last && t === last.a + last.b) s.classList.add('new');
    el.appendChild(s);
  }
}

function reset(): void {
  bpe = new Bpe(PROVERBI);
  last = null;
  chart.reset();
  chart.push(0, [1]);
  render();
}

function stepOnce(): boolean {
  if (bpe.merges.length >= state.maxMerges) return false;
  const m = bpe.step();
  if (!m) return false;
  last = m;
  chart.push(bpe.merges.length, [bpe.chars / bpe.tokenCount()]);
  return true;
}

function render(): void {
  // Testo di esempio: per ogni parola i simboli correnti
  const symbolsOf = new Map(bpe.words.map((w) => [w.word, w.symbols]));
  const toks = pretokenize(SAMPLE()).flatMap((w) => symbolsOf.get(w) ?? [...w]);
  tokenSpans($('#text'), toks);
  $('#last-merge').innerHTML = last
    ? `Ultima fusione: <span class="tok" style="background:${color(last.a)}">${last.a}</span> + <span class="tok" style="background:${color(last.b)}">${last.b}</span> → <span class="tok new" style="background:${color(last.a + last.b)}">${last.a + last.b}</span>, coppia trovata ${last.count} volte.`
    : 'Nessuna fusione ancora: ogni carattere è un token.';
  // Tabella delle fusioni (le ultime 40, la più recente in alto)
  const rows = bpe.merges
    .map((m, i) => ({ m, i }))
    .slice(-40)
    .reverse()
    .map(({ m, i }) => `<tr><td class="num">${i + 1}</td><td><span class="tok" style="background:${color(m.a)}">${m.a}</span> + <span class="tok" style="background:${color(m.b)}">${m.b}</span></td><td><span class="tok" style="background:${color(m.a + m.b)}">${m.a + m.b}</span></td><td class="num">${m.count}</td></tr>`)
    .join('');
  $<HTMLTableElement>('#merges').innerHTML = `<tr><th>#</th><th>Coppia</th><th>Nuovo token</th><th class="num">Volte</th></tr>${rows}`;
  // Vocabolario: i token più lunghi
  const vocab = [...bpe.vocab].sort((a, b) => [...b].length - [...a].length || a.localeCompare(b)).slice(0, 80);
  $('#vocab').innerHTML = vocab.map((t) => `<span class="tok" style="background:${color(t)}">${t === '\n' ? '↵' : t}</span>`).join('');
  const tokens = bpe.tokenCount();
  $('#n-merges').textContent = String(bpe.merges.length);
  $('#n-vocab').textContent = String(bpe.vocab.size);
  $('#n-tokens').textContent = `${tokens.toLocaleString('it')} (da ${bpe.chars.toLocaleString('it')} caratteri)`;
  $('#ratio').textContent = (bpe.chars / tokens).toFixed(2);
  chart.draw();
  renderSentence();
}

const sentence = $<HTMLInputElement>('#sentence');
function renderSentence(): void {
  const toks = encode(sentence.value.toLowerCase(), bpe.merges);
  tokenSpans($('#encoded'), toks);
  const ids = new Map([...bpe.vocab].map((t, i) => [t, i]));
  const unknown = toks.filter((t) => !ids.has(t)).length;
  $('#encoded-info').innerHTML =
    `<b>${toks.length}</b> token per ${[...sentence.value].length} caratteri. Numeri che la rete vedrebbe: ` +
    toks
      .slice(0, 30)
      .map((t) => (ids.has(t) ? ids.get(t) : '?'))
      .join(' ') +
    (toks.length > 30 ? ' …' : '') +
    (unknown ? ` (${unknown} con «?»: caratteri mai visti nei proverbi)` : '');
}
sentence.oninput = renderSentence;

function setPlaying(p: boolean): void {
  playing = p;
  $('#play').textContent = p ? '⏸ Pausa' : '▶ Avvia';
}
$<HTMLButtonElement>('#play').onclick = () => setPlaying(!playing);
$<HTMLButtonElement>('#step').onclick = () => {
  setPlaying(false);
  if (stepOnce()) render();
};
$<HTMLButtonElement>('#reset').onclick = () => {
  setPlaying(false);
  reset();
};

let frame = 0;
function loop(): void {
  requestAnimationFrame(loop);
  if (!playing) return;
  frame++;
  const every = state.speed === 'lenta' ? 30 : state.speed === 'normale' ? 6 : 1;
  if (frame % every) return;
  const n = state.speed === 'veloce' ? 5 : 1;
  let any = false;
  for (let k = 0; k < n; k++) any = stepOnce() || any;
  if (!any) setPlaying(false);
  render();
}

reset();
requestAnimationFrame(loop);
