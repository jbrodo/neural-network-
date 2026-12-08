import { NEG, POS } from './colors';

/** Matrice di confusione: riga = classe vera, colonna = prevista; diagonale in blu, errori in arancio. */
export function renderConfusion(table: HTMLTableElement, conf: ArrayLike<number>, names: string[], short: string[] = names): void {
  const K = names.length;
  const rows: string[] = ['<tr><th></th>' + names.map((n, p) => `<th title="${n}">${short[p]}</th>`).join('') + '</tr>'];
  for (let t = 0; t < K; t++) {
    let total = 0;
    for (let p = 0; p < K; p++) total += conf[t * K + p];
    const cells = names.map((_, p) => {
      const v = conf[t * K + p];
      const frac = total ? v / total : 0;
      const k = t === p ? frac : Math.min(1, frac * 5);
      const base = t === p ? POS : NEG;
      const bg = `rgba(${base.join(',')},${(k * 0.9).toFixed(2)})`;
      const color = k > 0.55 ? '#fff' : '#333';
      return `<td style="background:${bg};color:${color}" title="vera ${names[t]}, prevista ${names[p]}: ${v}">${v || ''}</td>`;
    });
    rows.push(`<tr><th title="${names[t]}">${short[t]}</th>${cells.join('')}</tr>`);
  }
  table.innerHTML = rows.join('');
}

/** Barre delle probabilità con etichetta e percentuale. */
export class ProbBars {
  private readonly bars: HTMLDivElement[] = [];
  private readonly pcts: HTMLSpanElement[] = [];

  constructor(container: HTMLElement, names: string[]) {
    this.setNames(container, names);
  }

  setNames(container: HTMLElement, names: string[]): void {
    container.replaceChildren();
    this.bars.length = this.pcts.length = 0;
    for (const name of names) {
      const label = document.createElement('b');
      label.textContent = name;
      const track = document.createElement('div');
      const bar = document.createElement('div');
      bar.className = 'bar';
      track.appendChild(bar);
      const pct = document.createElement('span');
      pct.className = 'pct';
      container.append(label, track, pct);
      this.bars.push(bar);
      this.pcts.push(pct);
    }
  }

  /** `probs` null = nessun dato (barre vuote). */
  update(probs: ArrayLike<number> | null): void {
    let best = -1;
    if (probs) for (let k = 0; k < this.bars.length; k++) if (best < 0 || probs[k] > probs[best]) best = k;
    this.bars.forEach((bar, k) => {
      const p = probs ? probs[k] : 0;
      bar.style.width = `${(p * 100).toFixed(1)}%`;
      bar.classList.toggle('top', k === best);
      this.pcts[k].textContent = probs ? `${(p * 100).toFixed(0)}%` : '';
    });
  }
}
