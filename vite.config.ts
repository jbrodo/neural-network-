import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';

export default defineConfig({
  base: './',
  worker: { format: 'es' },
  build: {
    rollupOptions: {
      input: {
        index: fileURLToPath(new URL('./index.html', import.meta.url)),
        piano: fileURLToPath(new URL('./piano.html', import.meta.url)),
        optimizers: fileURLToPath(new URL('./optimizers.html', import.meta.url)),
        init: fileURLToPath(new URL('./init.html', import.meta.url)),
        saliency: fileURLToPath(new URL('./saliency.html', import.meta.url)),
        gan: fileURLToPath(new URL('./gan.html', import.meta.url)),
        rl: fileURLToPath(new URL('./rl.html', import.meta.url)),
        mnist: fileURLToPath(new URL('./mnist.html', import.meta.url)),
        fashion: fileURLToPath(new URL('./fashion.html', import.meta.url)),
        iris: fileURLToPath(new URL('./iris.html', import.meta.url)),
        regression: fileURLToPath(new URL('./regression.html', import.meta.url)),
        cnn: fileURLToPath(new URL('./cnn.html', import.meta.url)),
        autoencoder: fileURLToPath(new URL('./autoencoder.html', import.meta.url)),
        rnn: fileURLToPath(new URL('./rnn.html', import.meta.url)),
        transformer: fileURLToPath(new URL('./transformer.html', import.meta.url)),
      },
    },
  },
});
