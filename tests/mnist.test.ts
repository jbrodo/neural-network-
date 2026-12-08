import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { parseIdx, toDataset } from '../src/mnist/data';

const load = (name: string, dir = 'mnist') => {
  const buf = gunzipSync(readFileSync(new URL(`../public/${dir}/${name}.gz`, import.meta.url)));
  return parseIdx(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
};

describe('MNIST', () => {
  it('legge il formato IDX', () => {
    const buf = new Uint8Array([0, 0, 8, 2, 0, 0, 0, 2, 0, 0, 0, 3, 1, 2, 3, 4, 5, 6]).buffer;
    const { dims, data } = parseIdx(buf);
    expect(dims).toEqual([2, 3]);
    expect(Array.from(data)).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it.each(['mnist', 'fashion'])('i file inclusi (%s) hanno immagini 28 × 28 ed etichette coerenti', (dir) => {
    const images = load('t10k-images-idx3-ubyte', dir);
    const labels = load('t10k-labels-idx1-ubyte', dir);
    expect(images.dims.slice(1)).toEqual([28, 28]);
    expect(labels.dims[0]).toBe(images.dims[0]);
    expect(Math.max(...labels.data)).toBe(9);
    const ds = toDataset({ n: images.dims[0], images: images.data, labels: labels.data });
    expect(ds.dim).toBe(784);
    expect(Math.max(...ds.x.subarray(0, 784))).toBeLessThanOrEqual(1);
  });
});
