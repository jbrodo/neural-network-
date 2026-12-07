import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';

export default defineConfig({
  base: './',
  worker: { format: 'es' },
  build: {
    rollupOptions: {
      input: {
        main: fileURLToPath(new URL('./index.html', import.meta.url)),
        mnist: fileURLToPath(new URL('./mnist.html', import.meta.url)),
        fashion: fileURLToPath(new URL('./fashion.html', import.meta.url)),
        iris: fileURLToPath(new URL('./iris.html', import.meta.url)),
        regression: fileURLToPath(new URL('./regression.html', import.meta.url)),
      },
    },
  },
});
