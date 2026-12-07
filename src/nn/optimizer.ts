import type { Gradients, MLP } from './mlp';

export type OptimizerName = 'sgd' | 'adam';

export interface OptimizerConfig {
  learningRate: number;
  /** Regolarizzazione L2 sui pesi (non sui bias). */
  l2: number;
}

export interface Optimizer {
  readonly name: OptimizerName;
  /** Aggiorna i parametri con gradienti già mediati sul batch. */
  apply(model: MLP, grads: Gradients, cfg: OptimizerConfig): void;
}

/** Discesa del gradiente stocastica: w ← w − η·g */
export class SGD implements Optimizer {
  readonly name = 'sgd';
  apply(model: MLP, grads: Gradients, { learningRate: lr, l2 }: OptimizerConfig): void {
    model.layers.forEach((layer, l) => {
      const gW = grads.W[l];
      const gb = grads.b[l];
      for (let k = 0; k < layer.W.length; k++) layer.W[k] -= lr * (gW[k] + l2 * layer.W[k]);
      for (let k = 0; k < layer.b.length; k++) layer.b[k] -= lr * gb[k];
    });
  }
}

/** Adam: media mobile del gradiente (m) e del suo quadrato (v), con correzione del bias. */
export class Adam implements Optimizer {
  readonly name = 'adam';
  private t = 0;
  private readonly m: Gradients;
  private readonly v: Gradients;

  constructor(
    model: MLP,
    private readonly beta1 = 0.9,
    private readonly beta2 = 0.999,
    private readonly eps = 1e-8,
  ) {
    this.m = model.createGradients();
    this.v = model.createGradients();
  }

  apply(model: MLP, grads: Gradients, { learningRate: lr, l2 }: OptimizerConfig): void {
    this.t++;
    const c1 = 1 - Math.pow(this.beta1, this.t);
    const c2 = 1 - Math.pow(this.beta2, this.t);
    const step = (p: Float32Array, g: Float32Array, m: Float32Array, v: Float32Array, decay: number) => {
      for (let k = 0; k < p.length; k++) {
        const gk = g[k] + decay * p[k];
        m[k] = this.beta1 * m[k] + (1 - this.beta1) * gk;
        v[k] = this.beta2 * v[k] + (1 - this.beta2) * gk * gk;
        p[k] -= (lr * (m[k] / c1)) / (Math.sqrt(v[k] / c2) + this.eps);
      }
    };
    model.layers.forEach((layer, l) => {
      step(layer.W, grads.W[l], this.m.W[l], this.v.W[l], l2);
      step(layer.b, grads.b[l], this.m.b[l], this.v.b[l], 0);
    });
  }
}

export function createOptimizer(name: OptimizerName, model: MLP): Optimizer {
  return name === 'adam' ? new Adam(model) : new SGD();
}
