import { expect } from 'vitest';
import type { Param } from '../src/deep/core';

/** Confronta i gradienti analitici di `params` con quelli numerici di `loss`. */
export function gradCheck(params: Param[], loss: () => number, backward: () => void, maxPerParam = 40, eps = 1e-2): void {
  for (const p of params) p.g.fill(0);
  backward();
  for (const p of params) {
    const n = Math.min(p.w.length, maxPerParam);
    for (let s = 0; s < n; s++) {
      const k = Math.floor((s * p.w.length) / n);
      const orig = p.w[k];
      p.w[k] = orig + eps;
      const up = loss();
      p.w[k] = orig - eps;
      const down = loss();
      p.w[k] = orig;
      const numeric = (up - down) / (2 * eps);
      expect(Math.abs(p.g[k] - numeric), `${p.name}[${k}]`).toBeLessThan(3e-3 + 3e-2 * Math.abs(numeric));
    }
  }
}

