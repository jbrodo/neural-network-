// Scarica MNIST (mirror pubblico di Google) o Fashion-MNIST (repo di Zalando Research)
// e salva un sottoinsieme in public/<dataset>/, nello stesso formato IDX originale, compresso con gzip.
// Uso: node scripts/prepare-mnist.mjs [mnist|fashion] [esempi_train] [esempi_test]
//      (predefiniti: mnist 15000 5000; massimo 60000 10000)
import { gunzipSync, gzipSync } from 'node:zlib';
import { mkdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const SOURCES = {
  mnist: 'https://storage.googleapis.com/cvdf-datasets/mnist/',
  fashion: 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/',
};
const args = process.argv.slice(2);
const dataset = args[0] in SOURCES ? args.shift() : 'mnist';
const BASE = SOURCES[dataset];
const OUT = fileURLToPath(new URL(`../public/${dataset}/`, import.meta.url));
const nTrain = Number(args[0] ?? 15000);
const nTest = Number(args[1] ?? 5000);

async function download(name) {
  const res = await fetch(BASE + name + '.gz');
  if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
  return gunzipSync(Buffer.from(await res.arrayBuffer()));
}

/** Tiene i primi n elementi di un file IDX e aggiorna il conteggio nell'intestazione. */
function subset(buf, n) {
  const dims = buf[3];
  const header = 4 + 4 * dims;
  const count = buf.readUInt32BE(4);
  const keep = Math.min(n, count);
  let itemSize = 1;
  for (let d = 1; d < dims; d++) itemSize *= buf.readUInt32BE(4 + 4 * d);
  const out = Buffer.from(buf.subarray(0, header + keep * itemSize));
  out.writeUInt32BE(keep, 4);
  return out;
}

mkdirSync(OUT, { recursive: true });
const files = [
  ['train-images-idx3-ubyte', nTrain],
  ['train-labels-idx1-ubyte', nTrain],
  ['t10k-images-idx3-ubyte', nTest],
  ['t10k-labels-idx1-ubyte', nTest],
];
for (const [name, n] of files) {
  const data = gzipSync(subset(await download(name), n), { level: 9 });
  writeFileSync(OUT + name + '.gz', data);
  console.log(`${name}.gz: ${n} esempi, ${(data.length / 1024).toFixed(0)} KB`);
}
