/**
 * Gli shader WGSL che allenano la rete sulla GPU.
 *
 * L'idea è la stessa della versione CPU in src/nn/mlp.ts, ma invece di un ciclo
 * su un esempio alla volta, ogni kernel lancia migliaia di thread in parallelo:
 * un thread per ogni numero da calcolare (un neurone di un esempio, un peso…).
 * Un passo di allenamento è una sequenza di kernel:
 *
 *   gather → forward (per strato) → softmax → [grad + backprop] (per strato, all'indietro) → update
 *
 * Le matrici sono salvate per righe, come nella versione CPU:
 * pesi W[j * nIn + i], attivazioni A[riga * n + neurone].
 */

/** Parti comuni: dimensioni dello strato, parametri del passo e funzioni di attivazione. */
const COMMON = /* wgsl */ `
struct Layer {
  nIn: u32,
  nOut: u32,
  act: u32,   // 0 lineare, 1 tanh, 2 ReLU, 3 sigmoide
  _pad: u32,
}

struct Step {
  rows: u32,       // esempi nel batch
  offset: u32,     // da dove leggere nell'ordine degli esempi
  optimizer: u32,  // 0 SGD, 1 Adam
  _pad: u32,
  lr: f32,
  l2: f32,
  c1: f32,         // correzioni del bias di Adam: 1 - β1^t e 1 - β2^t
  c2: f32,
}

fn activate(z: f32, act: u32) -> f32 {
  switch act {
    case 1u: { return tanh(z); }
    case 2u: { return max(z, 0.0); }
    case 3u: { return 1.0 / (1.0 + exp(-z)); }
    default: { return z; }
  }
}

// Derivata f'(z), dati z e a = f(z).
fn derivative(z: f32, a: f32, act: u32) -> f32 {
  switch act {
    case 1u: { return 1.0 - a * a; }
    case 2u: { return select(0.0, 1.0, z > 0.0); }
    case 3u: { return a * (1.0 - a); }
    default: { return 1.0; }
  }
}
`;

/** Copia nel buffer d'ingresso gli esempi del batch, presi dal dataset secondo l'ordine mescolato. */
export const GATHER = /* wgsl */ `${COMMON}
override DIM: u32 = 784u;
@group(0) @binding(0) var<uniform> cfg: Step;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> labels: array<u32>;
@group(0) @binding(3) var<storage, read> order: array<u32>;
@group(0) @binding(4) var<storage, read_write> A0: array<f32>;
@group(0) @binding(5) var<storage, read_write> Y: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let k = g.x;
  if (k >= cfg.rows * DIM) { return; }
  let r = k / DIM;
  let i = k % DIM;
  let src = order[cfg.offset + r];
  A0[k] = X[src * DIM + i];
  if (i == 0u) { Y[r] = labels[src]; }
}
`;

/** Forward di uno strato denso: un thread per ogni (esempio, neurone). z = Σ w·a + b, a = f(z). */
export const FORWARD = /* wgsl */ `${COMMON}
@group(0) @binding(0) var<uniform> cfg: Step;
@group(0) @binding(1) var<uniform> layer: Layer;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> Ain: array<f32>;
@group(0) @binding(5) var<storage, read_write> Z: array<f32>;
@group(0) @binding(6) var<storage, read_write> Aout: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let idx = g.x;
  if (idx >= cfg.rows * layer.nOut) { return; }
  let r = idx / layer.nOut;
  let j = idx % layer.nOut;
  var s = b[j];
  for (var i = 0u; i < layer.nIn; i++) {
    s += W[j * layer.nIn + i] * Ain[r * layer.nIn + i];
  }
  Z[idx] = s;
  Aout[idx] = activate(s, layer.act);
}
`;

/**
 * Uscita: softmax ed entropia incrociata, un thread per esempio.
 * Scrive le probabilità, l'errore δ = (p − one_hot(y)) / righe (già mediato sul batch)
 * e, per le statistiche, perdita, risposta giusta (0/1) e cifra prevista.
 */
export const SOFTMAX = /* wgsl */ `${COMMON}
@group(0) @binding(0) var<uniform> cfg: Step;
@group(0) @binding(1) var<uniform> layer: Layer;
@group(0) @binding(2) var<storage, read> Z: array<f32>;
@group(0) @binding(3) var<storage, read> Y: array<u32>;
@group(0) @binding(4) var<storage, read_write> P: array<f32>;
@group(0) @binding(5) var<storage, read_write> delta: array<f32>;
@group(0) @binding(6) var<storage, read_write> stats: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let r = g.x;
  if (r >= cfg.rows) { return; }
  let n = layer.nOut;
  let base = r * n;
  var m = Z[base];
  var best = 0u;
  for (var j = 1u; j < n; j++) {
    if (Z[base + j] > m) { m = Z[base + j]; best = j; }
  }
  var sum = 0.0;
  for (var j = 0u; j < n; j++) { sum += exp(Z[base + j] - m); }
  let y = Y[r];
  let inv = 1.0 / f32(cfg.rows);
  for (var j = 0u; j < n; j++) {
    let p = exp(Z[base + j] - m) / sum;
    P[base + j] = p;
    delta[base + j] = (p - select(0.0, 1.0, j == y)) * inv;
  }
  stats[r * 3u] = -log(max(P[base + y], 1e-7));
  stats[r * 3u + 1u] = select(0.0, 1.0, best == y);
  stats[r * 3u + 2u] = f32(best);
}
`;

/**
 * Gradienti di uno strato: un thread per ogni peso (e per ogni bias).
 * ∂L/∂w[j,i] = Σ_r δ[r,j] · a[r,i]      ∂L/∂b[j] = Σ_r δ[r,j]
 */
export const GRAD = /* wgsl */ `${COMMON}
@group(0) @binding(0) var<uniform> cfg: Step;
@group(0) @binding(1) var<uniform> layer: Layer;
@group(0) @binding(2) var<storage, read> delta: array<f32>;
@group(0) @binding(3) var<storage, read> Ain: array<f32>;
@group(0) @binding(4) var<storage, read_write> gW: array<f32>;
@group(0) @binding(5) var<storage, read_write> gb: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let idx = g.x;
  let nW = layer.nOut * layer.nIn;
  if (idx < nW) {
    let j = idx / layer.nIn;
    let i = idx % layer.nIn;
    var s = 0.0;
    for (var r = 0u; r < cfg.rows; r++) {
      s += delta[r * layer.nOut + j] * Ain[r * layer.nIn + i];
    }
    gW[idx] = s;
  } else if (idx < nW + layer.nOut) {
    let j = idx - nW;
    var s = 0.0;
    for (var r = 0u; r < cfg.rows; r++) { s += delta[r * layer.nOut + j]; }
    gb[j] = s;
  }
}
`;

/**
 * Backpropagation verso lo strato precedente: un thread per ogni (esempio, neurone precedente).
 * δ_prec[r,i] = (Σ_j W[j,i] · δ[r,j]) · f'(z_prec[r,i])
 */
export const BACKPROP = /* wgsl */ `${COMMON}
@group(0) @binding(0) var<uniform> cfg: Step;
@group(0) @binding(1) var<uniform> layer: Layer;
@group(0) @binding(2) var<uniform> prev: Layer;
@group(0) @binding(3) var<storage, read> W: array<f32>;
@group(0) @binding(4) var<storage, read> delta: array<f32>;
@group(0) @binding(5) var<storage, read> Zprev: array<f32>;
@group(0) @binding(6) var<storage, read> Aprev: array<f32>;
@group(0) @binding(7) var<storage, read_write> deltaPrev: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let idx = g.x;
  if (idx >= cfg.rows * layer.nIn) { return; }
  let r = idx / layer.nIn;
  let i = idx % layer.nIn;
  var s = 0.0;
  for (var j = 0u; j < layer.nOut; j++) {
    s += W[j * layer.nIn + i] * delta[r * layer.nOut + j];
  }
  deltaPrev[idx] = s * derivative(Zprev[idx], Aprev[idx], prev.act);
}
`;

/** Aggiornamento dei parametri, un thread per parametro: SGD oppure Adam, con L2 sui soli pesi. */
export const UPDATE = /* wgsl */ `${COMMON}
struct Params {
  count: u32,
  useL2: u32,
}
@group(0) @binding(0) var<uniform> cfg: Step;
@group(0) @binding(1) var<uniform> info: Params;
@group(0) @binding(2) var<storage, read_write> p: array<f32>;
@group(0) @binding(3) var<storage, read> grad: array<f32>;
@group(0) @binding(4) var<storage, read_write> m: array<f32>;
@group(0) @binding(5) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  if (k >= info.count) { return; }
  var g = grad[k];
  if (info.useL2 == 1u) { g += cfg.l2 * p[k]; }
  if (cfg.optimizer == 0u) {
    p[k] -= cfg.lr * g;
  } else {
    m[k] = 0.9 * m[k] + 0.1 * g;
    v[k] = 0.999 * v[k] + 0.001 * g * g;
    p[k] -= cfg.lr * (m[k] / cfg.c1) / (sqrt(v[k] / cfg.c2) + 1e-8);
  }
}
`;
