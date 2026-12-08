import { PIXELS, SIDE } from './data';

/**
 * Riquadro dove disegnare una cifra col mouse o col dito.
 * `toInput` la prepara come le immagini di MNIST: la cifra viene ridotta a stare
 * in un box 20 × 20 e centrata sul suo baricentro in un'immagine 28 × 28.
 */
export class DrawPad {
  private readonly ctx: CanvasRenderingContext2D;
  private drawing = false;
  private last: [number, number] | null = null;
  /** Immagine già pronta (es. presa dal test): in quel caso non serve il preprocessing. */
  private preset: Float32Array | null = null;
  empty = true;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly onChange: () => void,
  ) {
    canvas.width = canvas.height = 280;
    this.ctx = canvas.getContext('2d', { willReadFrequently: true })!;
    this.clear();
    canvas.style.touchAction = 'none';
    canvas.addEventListener('pointerdown', (e) => {
      if (this.preset) this.clear();
      this.drawing = true;
      canvas.setPointerCapture(e.pointerId);
      this.last = this.pos(e);
      this.stroke(this.last);
    });
    canvas.addEventListener('pointermove', (e) => {
      if (this.drawing) this.stroke(this.pos(e));
    });
    const stop = () => {
      this.drawing = false;
      this.last = null;
    };
    canvas.addEventListener('pointerup', stop);
    canvas.addEventListener('pointercancel', stop);
  }

  clear(): void {
    this.ctx.fillStyle = '#000';
    this.ctx.fillRect(0, 0, 280, 280);
    this.preset = null;
    this.empty = true;
    this.onChange();
  }

  private pos(e: PointerEvent): [number, number] {
    const r = this.canvas.getBoundingClientRect();
    return [((e.clientX - r.left) * 280) / r.width, ((e.clientY - r.top) * 280) / r.height];
  }

  private stroke(p: [number, number]): void {
    const { ctx } = this;
    const from = this.last ?? p;
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 20;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(from[0], from[1]);
    ctx.lineTo(p[0] + 0.01, p[1]);
    ctx.stroke();
    this.last = p;
    this.empty = false;
    this.onChange();
  }

  /** Mostra un'immagine 28 × 28 (byte 0–255, chiaro su scuro) e la usa così com'è come ingresso. */
  setImage(pixels: ArrayLike<number>): void {
    const small = document.createElement('canvas');
    small.width = small.height = SIDE;
    const sctx = small.getContext('2d')!;
    const img = sctx.createImageData(SIDE, SIDE);
    this.preset = new Float32Array(PIXELS);
    for (let i = 0; i < PIXELS; i++) {
      const v = pixels[i];
      this.preset[i] = v / 255;
      img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    sctx.putImageData(img, 0, 0);
    this.ctx.imageSmoothingEnabled = false;
    this.ctx.drawImage(small, 0, 0, 280, 280);
    this.empty = false;
    this.onChange();
  }

  toInput(): Float32Array {
    if (this.preset) return this.preset;
    const out = new Float32Array(PIXELS);
    if (this.empty) return out;
    const src = this.ctx.getImageData(0, 0, 280, 280).data;
    let x0 = 280, y0 = 280, x1 = -1, y1 = -1;
    for (let y = 0; y < 280; y++)
      for (let x = 0; x < 280; x++)
        if (src[(y * 280 + x) * 4] > 30) {
          x0 = Math.min(x0, x);
          x1 = Math.max(x1, x);
          y0 = Math.min(y0, y);
          y1 = Math.max(y1, y);
        }
    if (x1 < 0) return out;

    // 1) Riduce la cifra a stare in 20 × 20, mantenendo le proporzioni.
    const bw = x1 - x0 + 1;
    const bh = y1 - y0 + 1;
    const s = 20 / Math.max(bw, bh);
    const small = document.createElement('canvas');
    small.width = small.height = SIDE;
    const sctx = small.getContext('2d', { willReadFrequently: true })!;
    sctx.fillStyle = '#000';
    sctx.fillRect(0, 0, SIDE, SIDE);
    sctx.imageSmoothingEnabled = true;
    sctx.imageSmoothingQuality = 'high';
    const dw = bw * s;
    const dh = bh * s;
    sctx.drawImage(this.canvas, x0, y0, bw, bh, (SIDE - dw) / 2, (SIDE - dh) / 2, dw, dh);

    // 2) Sposta l'immagine in modo che il baricentro dell'inchiostro sia al centro.
    const img = sctx.getImageData(0, 0, SIDE, SIDE).data;
    let mass = 0, cx = 0, cy = 0;
    for (let y = 0; y < SIDE; y++)
      for (let x = 0; x < SIDE; x++) {
        const v = img[(y * SIDE + x) * 4];
        mass += v;
        cx += v * x;
        cy += v * y;
      }
    const dx = Math.round(SIDE / 2 - 0.5 - cx / mass);
    const dy = Math.round(SIDE / 2 - 0.5 - cy / mass);
    for (let y = 0; y < SIDE; y++)
      for (let x = 0; x < SIDE; x++) {
        const sx = x - dx;
        const sy = y - dy;
        if (sx >= 0 && sx < SIDE && sy >= 0 && sy < SIDE) out[y * SIDE + x] = img[(sy * SIDE + sx) * 4] / 255;
      }
    return out;
  }
}

/** Disegna un'immagine 28 × 28 (valori 0–1 o 0–255) in scala di grigi su un canvas. */
export function paintDigit(ctx: CanvasRenderingContext2D, values: ArrayLike<number>, scale255 = false): void {
  const img = ctx.createImageData(SIDE, SIDE);
  for (let i = 0; i < PIXELS; i++) {
    const v = scale255 ? values[i] : values[i] * 255;
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = 255 - v;
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}
