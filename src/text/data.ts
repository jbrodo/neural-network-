import { normalizeText, vocabulary } from './corpus';

/** Un testo pronto per l'allenamento: alfabeto e caratteri convertiti in indici. */
export interface TextData {
  vocab: string[];
  /** Testo di addestramento e di validazione (una riga su dieci), come indici nell'alfabeto. */
  train: Uint16Array;
  val: Uint16Array;
}

export function prepareText(raw: string): TextData {
  const text = normalizeText(raw);
  const vocab = vocabulary(text);
  const lines = text.split('\n').filter(Boolean);
  const pick = (keep: (i: number) => boolean) =>
    lines
      .filter((_, i) => keep(i))
      .map((l) => l + '\n')
      .join('');
  // Con poche righe la validazione è un pezzo della stessa riga: comunque testo non visto.
  let trainText = pick((i) => i % 10 !== 5);
  let valText = pick((i) => i % 10 === 5);
  if (valText.length < 20) {
    const cut = Math.floor(text.length * 0.9);
    trainText = text.slice(0, cut);
    valText = text.slice(cut);
  }
  const index = new Map(vocab.map((c, i) => [c, i]));
  const enc = (s: string) => Uint16Array.from(s, (c) => index.get(c) ?? 0);
  return { vocab, train: enc(trainText), val: enc(valText) };
}

/** Converte una stringa in indici, saltando i caratteri che non sono nell'alfabeto. */
export function encode(vocab: string[], s: string): number[] {
  const out: number[] = [];
  for (const c of s.toLowerCase()) {
    const i = vocab.indexOf(c);
    if (i >= 0) out.push(i);
  }
  return out;
}

/** Come mostrare un carattere (spazi e a capo sono invisibili). */
export function showChar(c: string): string {
  return c === ' ' ? '␣' : c === '\n' ? '↵' : c;
}
