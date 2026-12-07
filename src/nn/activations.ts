/**
 * Funzioni di attivazione. Ogni neurone calcola z = Σ wᵢ·xᵢ + b e poi a = f(z).
 * Per la backpropagation serve anche la derivata f'(z); la calcoliamo da z
 * oppure, quando conviene, dall'uscita a già calcolata.
 */
export type ActivationName = 'tanh' | 'relu' | 'sigmoid' | 'linear';

export interface Activation {
  name: ActivationName;
  f(z: number): number;
  /** Derivata f'(z), dati sia z sia a = f(z). */
  df(z: number, a: number): number;
}

export const ACTIVATIONS: Record<ActivationName, Activation> = {
  tanh: { name: 'tanh', f: Math.tanh, df: (_z, a) => 1 - a * a },
  relu: { name: 'relu', f: (z) => (z > 0 ? z : 0), df: (z) => (z > 0 ? 1 : 0) },
  sigmoid: { name: 'sigmoid', f: sigmoid, df: (_z, a) => a * (1 - a) },
  linear: { name: 'linear', f: (z) => z, df: () => 1 },
};

export function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}
