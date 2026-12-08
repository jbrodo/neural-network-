/**
 * Byte Pair Encoding (Sennrich e colleghi, 2016), la tokenizzazione dei modelli di linguaggio.
 * Si parte dai singoli caratteri e si fonde, una volta dopo l'altra, la coppia di simboli vicini
 * più frequente nel testo. Ogni fusione aggiunge un token al vocabolario.
 * Come in SentencePiece, lo spazio diventa "▁" attaccato all'inizio della parola che segue.
 */

export const SPACE = '▁';

export interface Merge {
  a: string;
  b: string;
  /** Quante volte compariva la coppia quando è stata scelta. */
  count: number;
}

/** Divide il testo in "parole": ▁parola, oppure un segno di punteggiatura, oppure un a capo. */
export function pretokenize(text: string): string[] {
  const out: string[] = [];
  const re = /\n|[^\s\p{L}\p{N}']|[\p{L}\p{N}']+/gu;
  let prevSpace = false;
  let last = 0;
  for (const m of text.matchAll(re)) {
    const gap = text.slice(last, m.index);
    prevSpace = /[ \t]/.test(gap);
    last = m.index! + m[0].length;
    const isWord = /[\p{L}\p{N}']/u.test(m[0][0]);
    out.push(isWord && (prevSpace || out.length === 0 || out[out.length - 1] === '\n') ? SPACE + m[0] : m[0]);
  }
  return out;
}

export class Bpe {
  /** Parole distinte, con frequenza e simboli attuali. */
  readonly words: { word: string; count: number; symbols: string[] }[];
  readonly merges: Merge[] = [];
  readonly vocab = new Set<string>();
  readonly chars: number;

  constructor(text: string) {
    const counts = new Map<string, number>();
    for (const w of pretokenize(text)) counts.set(w, (counts.get(w) ?? 0) + 1);
    this.words = [...counts].map(([word, count]) => ({ word, count, symbols: [...word] }));
    for (const w of this.words) for (const s of w.symbols) this.vocab.add(s);
    this.chars = this.words.reduce((a, w) => a + w.count * w.symbols.length, 0);
  }

  /** Numero di token con cui viene scritto tutto il testo adesso. */
  tokenCount(): number {
    return this.words.reduce((a, w) => a + w.count * w.symbols.length, 0);
  }

  /** La coppia più frequente (a parità, la prima in ordine alfabetico), oppure null se non ce ne sono. */
  bestPair(): Merge | null {
    const pairs = new Map<string, number>();
    for (const w of this.words)
      for (let i = 0; i + 1 < w.symbols.length; i++) {
        const k = w.symbols[i] + '\u0000' + w.symbols[i + 1];
        pairs.set(k, (pairs.get(k) ?? 0) + w.count);
      }
    let best: string | null = null;
    let bc = 0;
    for (const [k, c] of pairs) if (c > bc || (c === bc && best !== null && k < best)) [best, bc] = [k, c];
    if (!best || bc < 2) return null;
    const [a, b] = best.split('\u0000');
    return { a, b, count: bc };
  }

  /** Esegue una fusione; restituisce null quando non c'è più niente da fondere. */
  step(): Merge | null {
    const m = this.bestPair();
    if (!m) return null;
    for (const w of this.words) w.symbols = applyMerge(w.symbols, m.a, m.b);
    this.merges.push(m);
    this.vocab.add(m.a + m.b);
    return m;
  }
}

function applyMerge(sym: string[], a: string, b: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < sym.length; i++) {
    if (i + 1 < sym.length && sym[i] === a && sym[i + 1] === b) {
      out.push(a + b);
      i++;
    } else out.push(sym[i]);
  }
  return out;
}

/** Tokenizza un testo nuovo applicando le fusioni imparate, nello stesso ordine. */
export function encode(text: string, merges: Merge[]): string[] {
  const rank = new Map(merges.map((m, i) => [m.a + '\u0000' + m.b, i]));
  const out: string[] = [];
  for (const word of pretokenize(text)) {
    let sym = [...word];
    for (;;) {
      let best = -1;
      let br = Infinity;
      for (let i = 0; i + 1 < sym.length; i++) {
        const r = rank.get(sym[i] + '\u0000' + sym[i + 1]);
        if (r !== undefined && r < br) [best, br] = [i, r];
      }
      if (best < 0) break;
      sym = applyMerge(sym, merges[br].a, merges[br].b);
    }
    out.push(...sym);
  }
  return out;
}
