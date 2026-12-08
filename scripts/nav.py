"""Rigenera il menu <nav class="tabs"> in tutte le pagine HTML."""
import re, pathlib
PAGES = [
    ('index.html', 'Percorso'),
    ('piano.html', 'Piano 2D'),
    ('regression.html', 'Curva (regressione)'),
    ('iris.html', 'Fiori (Iris)'),
    ('init.html', 'Inizializzazione'),
    ('optimizers.html', 'Ottimizzatori'),
    ('mnist.html', 'Cifre (MNIST)'),
    ('fashion.html', 'Moda (Fashion-MNIST)'),
    ('cnn.html', 'CNN (filtri)'),
    ('saliency.html', 'Salienza'),
    ('interp.html', 'Interpretabilità'),
    ('autoencoder.html', 'Autoencoder'),
    ('contrastive.html', 'Contrastivo'),
    ('validation.html', 'Validazione'),
    ('adversarial.html', 'Adversarial'),
    ('calibration.html', 'Calibrazione'),
    ('rnn.html', 'RNN (sequenze)'),
    ('bpe.html', 'Token (BPE)'),
    ('transformer.html', 'Transformer'),
    ('gnn.html', 'GNN (grafi)'),
    ('gan.html', 'GAN'),
    ('diffusion.html', 'Diffusione'),
    ('rl.html', 'Reinforcement learning'),
]
root = pathlib.Path(__file__).resolve().parent.parent
for page, _ in PAGES:
    f = root / page
    if not f.exists():
        continue
    links = ''.join(f'<a href="./{p}"{" class=\"active\"" if p == page else ""}>{label}</a>' for p, label in PAGES)
    s = f.read_text()
    s = re.sub(r'<nav class="tabs">.*?</nav>', f'<nav class="tabs">{links}</nav>', s, flags=re.S)
    f.write_text(s)
