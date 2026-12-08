import type { ActivationName } from '../nn/activations';

/** Colori della classe 0 (arancio), del valore neutro e della classe 1 (blu). */
export const NEG = [224, 122, 63] as const;
export const MID = [243, 241, 236] as const;
export const POS = [43, 123, 185] as const;

export const NEG_CSS = `rgb(${NEG.join(',')})`;
export const POS_CSS = `rgb(${POS.join(',')})`;

/** Colore per t in [-1, 1]: −1 arancio, 0 neutro, +1 blu. */
export function diverging(t: number, out: Uint8ClampedArray, offset: number): void {
  const u = Math.max(-1, Math.min(1, t));
  const to = u >= 0 ? POS : NEG;
  const k = Math.abs(u);
  out[offset] = MID[0] + (to[0] - MID[0]) * k;
  out[offset + 1] = MID[1] + (to[1] - MID[1]) * k;
  out[offset + 2] = MID[2] + (to[2] - MID[2]) * k;
  out[offset + 3] = 255;
}

/** Colore per t in [0, 1] (il segno viene ignorato): neutro → viola. Per mappe di incertezza. */
export function sequential(t: number, out: Uint8ClampedArray, offset: number): void {
  const k = Math.min(1, Math.abs(t));
  const to = [106, 61, 154];
  out[offset] = MID[0] + (to[0] - MID[0]) * k;
  out[offset + 1] = MID[1] + (to[1] - MID[1]) * k;
  out[offset + 2] = MID[2] + (to[2] - MID[2]) * k;
  out[offset + 3] = 255;
}

/**
 * Porta l'uscita di un neurone in [-1, 1] per colorarla.
 * tanh è già in [-1, 1], la sigmoide va da 0 a 1; ReLU e lineare non hanno limiti,
 * quindi le scaliamo sul valore massimo assunto sulla griglia.
 */
export function normalizer(act: ActivationName, values: ArrayLike<number>): (v: number) => number {
  switch (act) {
    case 'tanh':
      return (v) => v;
    case 'sigmoid':
      return (v) => 2 * v - 1;
    default: {
      let max = 0;
      for (let i = 0; i < values.length; i++) max = Math.max(max, Math.abs(values[i]));
      return max > 0 ? (v) => v / max : () => 0;
    }
  }
}
