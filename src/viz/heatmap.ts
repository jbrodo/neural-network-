import { diverging } from './colors';

const buffers = new Map<number, { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D; img: ImageData }>();

/** Disegna una griglia G × G di valori (già nell'intervallo [-1, 1] dopo `norm`) su tutto il canvas. */
export function paintGrid(
  ctx: CanvasRenderingContext2D,
  values: ArrayLike<number>,
  G: number,
  norm: (v: number) => number,
  smooth = true,
  color: (t: number, out: Uint8ClampedArray, offset: number) => void = diverging,
): void {
  let buf = buffers.get(G);
  if (!buf) {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = G;
    const c = canvas.getContext('2d')!;
    buf = { canvas, ctx: c, img: c.createImageData(G, G) };
    buffers.set(G, buf);
  }
  const data = buf.img.data;
  for (let i = 0; i < G * G; i++) color(norm(values[i]), data, i * 4);
  buf.ctx.putImageData(buf.img, 0, 0);
  ctx.imageSmoothingEnabled = smooth;
  ctx.drawImage(buf.canvas, 0, 0, ctx.canvas.width, ctx.canvas.height);
}

/** Prepara un canvas nitido sugli schermi ad alta densità. */
export function setupCanvas(canvas: HTMLCanvasElement, cssW: number, cssH: number): CanvasRenderingContext2D {
  const dpr = window.devicePixelRatio || 1;
  canvas.style.width = `${cssW}px`;
  canvas.style.height = `${cssH}px`;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  return canvas.getContext('2d')!;
}
