import type { Dataset } from '../data/datasets';

/** Immagini MNIST grezze: n immagini 28 × 28 in scala di grigi (0–255) con le etichette 0–9. */
export interface MnistSet {
  n: number;
  images: Uint8Array;
  labels: Uint8Array;
}

export const SIDE = 28;
export const PIXELS = SIDE * SIDE;

/**
 * Legge un file IDX (il formato originale di MNIST): 4 byte di "numero magico",
 * poi una dimensione per asse (32 bit big-endian), poi i dati come byte.
 */
export function parseIdx(buf: ArrayBuffer): { dims: number[]; data: Uint8Array } {
  const view = new DataView(buf);
  const nDims = view.getUint8(3);
  const dims = Array.from({ length: nDims }, (_, d) => view.getUint32(4 + 4 * d));
  const offset = 4 + 4 * nDims;
  const size = dims.reduce((a, b) => a * b, 1);
  return { dims, data: new Uint8Array(buf, offset, size) };
}

/** Scarica un file e lo decomprime se è in gzip (alcuni server lo decomprimono già da soli). */
async function fetchMaybeGzip(url: string): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const buf = await res.arrayBuffer();
  const head = new Uint8Array(buf, 0, 2);
  if (head[0] !== 0x1f || head[1] !== 0x8b) return buf;
  const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).arrayBuffer();
}

export async function loadMnist(baseUrl: string): Promise<{ train: MnistSet; test: MnistSet }> {
  const [trI, trL, teI, teL] = await Promise.all(
    ['train-images-idx3-ubyte', 'train-labels-idx1-ubyte', 't10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte'].map((f) =>
      fetchMaybeGzip(`${baseUrl}${f}.gz`).then(parseIdx),
    ),
  );
  return {
    train: { n: trI.dims[0], images: trI.data, labels: trL.data },
    test: { n: teI.dims[0], images: teI.data, labels: teL.data },
  };
}

/** Converte in Dataset per il Trainer: pixel in [0, 1], etichetta = indice della cifra. */
export function toDataset(set: MnistSet): Dataset {
  const x = new Float32Array(set.n * PIXELS);
  for (let k = 0; k < x.length; k++) x[k] = set.images[k] / 255;
  return { n: set.n, dim: PIXELS, x, y: Float32Array.from(set.labels) };
}
