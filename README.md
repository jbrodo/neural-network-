# Rete neurale in tempo reale

Una rete neurale scritta da zero in TypeScript, che si allena nel browser mentre ne guardi il funzionamento: pesi, uscita di ogni neurone, confine di decisione e curve di perdita si aggiornano circa 30 volte al secondo.

Progetto didattico: niente librerie di machine learning, così ogni passo (forward, backpropagation, discesa del gradiente) è leggibile nel codice.

La pagina iniziale (`index.html`) è un **percorso guidato** in sedici lezioni e cinque capitoli (le basi, allenare bene, immagini, sequenze e linguaggio, generare e agire): ogni lezione spiega cosa si impara, rimanda alla pagina interattiva, propone esercizi e una domanda di verifica con risposta; le lezioni fatte si segnano e restano salvate nel browser (le lezioni sono in `src/course/lessons.ts`). Le pagine sono: **Piano 2D** (`piano.html`), **Curva** (`regression.html`), **Fiori (Iris)** (`iris.html`), **Inizializzazione** (`init.html`), **Ottimizzatori** (`optimizers.html`), **Cifre (MNIST)** (`mnist.html`), **Moda (Fashion-MNIST)** (`fashion.html`), **CNN**, **Salienza** (`saliency.html`), **Autoencoder**, **RNN**, **Transformer**, **GAN** (`gan.html`) e **Reinforcement learning** (`rl.html`).

## Avvio

```bash
npm install
npm run dev      # apre l'app su http://localhost:5173
npm test         # test, incluso il controllo numerico dei gradienti
npm run build    # versione statica in dist/
npm run mnist    # (facoltativo) riscarica MNIST; es. `npm run mnist -- 60000 10000` per il set completo
npm run fashion  # (facoltativo) riscarica Fashion-MNIST; es. `npm run fashion -- 60000 10000`
```

## Pubblicazione su GitHub Pages

Il workflow `.github/workflows/pages.yml` costruisce e pubblica l'app a ogni push su `main`. Va attivato una volta in **Settings → Pages → Build and deployment → Source: GitHub Actions**. Per un repo privato GitHub Pages richiede un piano a pagamento (Pro, Team o Enterprise); altrimenti il repo deve essere pubblico. L'app usa percorsi relativi (`base: './'` in `vite.config.ts`), quindi funziona anche sotto `https://<utente>.github.io/neural-network-/`.

## Cosa si vede

- **La rete**: ogni quadratino è un neurone e mostra la sua uscita su tutto il piano. Le linee sono i pesi: spessore = intensità, blu = positivo, arancio = negativo. Passando il mouse su un neurone lo vedi in grande.
- **Il piano dei dati**: i punti da classificare e, sotto, la previsione della rete. Dove blu e arancio si incontrano c'è il confine di decisione.
- **Perdita**: quanto sbaglia la rete sui dati di addestramento e su quelli di test, epoca per epoca.

- **Passo per passo**: il pulsante *Segui un esempio* ferma l'allenamento e porta un singolo punto attraverso la rete, una fase alla volta: forward strato per strato (z = Σ w·a + b, poi l'attivazione), perdita, backpropagation (gli errori δ che tornano indietro e i gradienti dei pesi, mostrati come spessore delle linee) e aggiornamento w ← w − η·∂L/∂w. Ogni fase mostra i numeri veri; *Applica* scrive i nuovi pesi nella rete.

Dataset: cerchio, XOR, due nuvole, spirale, due lune. Parametri: rumore, numero di punti, strati nascosti (es. `4, 2`), attivazione (tanh, ReLU, sigmoide, lineare), learning rate, batch, SGD o Adam, regolarizzazione L2, velocità.

## Cifre scritte a mano (MNIST)

La stessa rete, con 784 ingressi (i pixel di un'immagine 28 × 28) e 10 uscite con softmax, una per cifra. Il repo include 15.000 immagini di addestramento e 5.000 di test (circa 3 MB, nel formato IDX originale compresso), scaricate dal mirror pubblico di Google con `scripts/prepare-mnist.mjs`. Con i valori predefiniti (64 neuroni ReLU, Adam) arriva a circa il 94% sul test in una quindicina di secondi.

- **Disegna una cifra**: la rete la vede ridotta a 28 × 28 e centrata come le immagini di MNIST, e mostra la probabilità di ogni cifra e le attivazioni del primo strato, mentre si allena.
- **Cosa guarda ogni neurone**: i 784 pesi di ogni neurone del primo strato disegnati come immagine. I neuroni più attivi per il tuo disegno sono cerchiati.
- **Matrice di confusione** ed **errori sul test**: quali cifre la rete confonde, con esempi.

## Capi d'abbigliamento (Fashion-MNIST)

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) di Zalando Research ha lo stesso formato di MNIST (immagini 28 × 28, 10 classi) ma mostra magliette, pantaloni, maglioni, vestiti, cappotti, sandali, camicie, sneaker, borse e stivaletti. La pagina `fashion.html` usa lo stesso codice di quella delle cifre (`<body data-dataset="fashion">`) e lo stesso motore CPU/GPU. È un problema più difficile: con i valori predefiniti la rete arriva a circa l'84% sul test, e la matrice di confusione mostra che gli errori sono quasi tutti tra camicia, maglietta, maglione e cappotto. Il repo include 10.000 immagini di addestramento e 3.000 di test (circa 5,5 MB). In entrambe le pagine *Immagine di test a caso* mette nel riquadro un'immagine vera del test.

## Fiori di iris

Il dataset Iris di Fisher (1936), 150 fiori di tre specie con quattro misure in centimetri, è il classico esempio di dati tabellari. La pagina `iris.html` allena una rete 4 → 5 → 3 (softmax) nel thread principale, perché è minuscola, e mostra:

- il grafo della rete, con i neuroni disegnati sul piano di due misure a scelta (le altre due restano alla media);
- il piano delle due misure colorato con la specie prevista, con i fiori di train e test e gli errori segnati con ×;
- quattro cursori per inventare un fiore e vedere le probabilità delle tre specie (la stella gialla sul piano);
- la standardizzazione delle misure, (x − media) / deviazione calcolate sul train, spiegata con i valori veri.

I dati sono in `src/iris/data.ts` (fonte: UCI, tramite scikit-learn).

### Allenamento sulla GPU (WebGPU)

Se il browser supporta WebGPU (Chrome, Edge, Firefox e Safari recenti), la pagina MNIST allena la rete sulla scheda grafica con shader scritti a mano in WGSL (`src/gpu/kernels.ts`). Un passo di allenamento è una sequenza di kernel, ognuno con un thread per ogni numero da calcolare:

1. `gather`: copia il batch dal dataset (già caricato nella memoria della GPU);
2. `forward`: per ogni strato, un thread per (esempio, neurone) calcola z = Σ w·a + b e a = f(z);
3. `softmax`: probabilità, perdita ed errore in uscita δ = p − y;
4. `grad` e `backprop`: all'indietro, un thread per peso calcola ∂L/∂w = Σ δ·a, un thread per neurone calcola il δ dello strato precedente;
5. `update`: un thread per parametro applica SGD o Adam.

All'avvio la pagina fa una verifica: un passo sulla GPU e lo stesso passo sulla CPU devono dare gli stessi pesi (la differenza massima viene mostrata sotto i parametri). Il controllo *Motore* passa da CPU a GPU anche durante l'allenamento, copiando i pesi, e *Esempi/s* mostra la velocità. Con reti piccole la differenza è modesta, perché ogni passo lancia molti kernel brevi; con 512 neuroni e batch 256 ci si aspetta che la GPU stacchi nettamente la CPU (provalo con *Esempi/s*). Senza WebGPU la pagina usa la CPU.

Suggerimento per il piano 2D: la spirale è difficile. Prova `8, 8, 8` con ReLU e Adam a learning rate 0.01.

## Ottimizzatori e regolarizzazione

La pagina `optimizers.html` ha due parti:

- **Quattro modi di scendere**: SGD, Momentum, RMSProp e Adam partono dallo stesso punto di una superficie di perdita a due pesi (valle stretta, Rosenbrock, due valli, punto di sella) e si muovono insieme; si sceglie il punto di partenza cliccando sulla mappa, si regolano i learning rate e si può aggiungere rumore al gradiente per simulare il mini-batch. Un grafico logaritmico confronta la perdita passo per passo.
- **Regolarizzazione**: quattro reti identiche (stessi pesi iniziali, stessi pochi punti rumorosi) senza regolarizzazione, con weight decay (stile AdamW), con dropout e con batch normalization, allenate in parallelo. Per ciascuna il confine di decisione con i punti di test, accuratezza e perdita; un grafico mostra le perdite di train e test. La rete a batch con dropout e batch norm è in `src/deep/batch.ts`, con gradient check.

## Inizializzazione, salienza, GAN e reinforcement learning

- **Inizializzazione e attivazioni** (`init.html`): 500 ingressi casuali attraversano una rete profonda (fino a 20 strati) con pesi iniziali a scelta (zero, piccoli, grandi, Xavier, He) e attivazione sigmoide, tanh o ReLU. Istogrammi delle attivazioni strato per strato con percentuale di neuroni saturi o spenti, funzione e derivata, norma del gradiente per strato, e allenamento con SGD sul Cerchio per confrontare le configurazioni (`src/init/deepnet.ts`).
- **Salienza** (`saliency.html`): una CNN si allena sulle cifre nel worker della pagina CNN; per l'immagine scelta si calcolano gradiente, gradiente × ingresso, SmoothGrad e occlusione per qualsiasi classe, più gradiente × ingresso per tutte le classi (`src/saliency/maps.ts`). Un pulsante mostra un errore della rete da spiegare.
- **GAN** (`gan.html`): generatore e discriminatore in 2D su quattro distribuzioni (otto nuvole, anello, spirale, due lune), con il giudizio del discriminatore sullo sfondo, le frecce del gradiente che guidano il generatore, l'andamento di D sui veri e sui falsi e la deformazione dello spazio del rumore (`src/gan/model.ts`).
- **Reinforcement learning** (`rl.html`): Q-learning in una griglia con muri modificabili, trappole e traguardo, con agente a tabella o con rete neurale (DQN con experience replay e rete bersaglio). Valori e politica disegnati sulla griglia, ricompensa per episodio, percorso migliore senza esplorazione (`src/rl`).

## Reti avanzate

Quattro pagine che usano un piccolo framework scritto da zero in `src/deep` (parametri con gradiente, Adam con taglio della norma, strati densi, convoluzionali, pooling, LayerNorm, attenzione), con gradient check in `tests/deep.test.ts` e `tests/sequence.test.ts`. Tutte si allenano in un Web Worker sulla CPU; la pagina riceve una copia dei pesi qualche volta al secondo e fa da sé i calcoli per le visualizzazioni.

- **CNN** (`cnn.html`): conv → ReLU → max pooling → conv → ReLU → max pooling → denso, su MNIST o Fashion-MNIST. Mostra i filtri del primo strato accanto alle loro feature map, tutte le mappe intermedie per l'immagine disegnata, i filtri del secondo strato e la matrice di confusione. Circa 4 mila parametri, oltre il 95% sul test in meno di un'epoca.
- **Autoencoder** (`autoencoder.html`): 784 → 128 → 32 → **2** → 32 → 128 → 784, allenato solo a ricostruire l'immagine (auto-supervisionato). Lo spazio latente 2D mostra le immagini di test colorate per classe (mai usata per allenare); passando sopra il piano il decodificatore genera un'immagine da quel punto, e sullo sfondo c'è la mappa di ciò che genera. Opzione «Pixel spenti» per un autoencoder che toglie il rumore.
- **RNN** (`rnn.html`): rete ricorrente a caratteri allenata sui proverbi italiani (`src/text/corpus.ts`) con backpropagation nel tempo troncata e taglio del gradiente. Mostra il testo generato (con temperatura), lo stato nascosto a ogni carattere con le previsioni, e la norma di ∂L/∂h<sub>t</sub> andando indietro nel tempo (gradienti che svaniscono). Si può incollare un proprio testo.
- **Transformer** (`transformer.html`): un mini-GPT a caratteri (embedding + posizione, blocchi con attenzione causale multi-testa e MLP, LayerNorm, connessioni residue). Mostra le probabilità del prossimo carattere (cliccabili, per scrivere un token alla volta), la generazione e le matrici d'attenzione di ogni testa, con il testo colorato secondo dove guarda una posizione.

## Valutare, fidarsi, capire

- **Validazione e generalizzazione** (`validation.html`): train/validazione/test con arresto anticipato (curve di train e validazione, passo migliore, pazienza, test rivelato alla fine), prova di complessità con dieci reti da 1 a 64 neuroni per strato (la U dell'errore di validazione) e validazione incrociata k-fold con accuratezza media e deviazione (`src/validation`).
- **Robustezza adversarial** (`adversarial.html`): attacchi FGSM e PGD, anche con bersaglio, sulla CNN delle cifre; originale, perturbazione amplificata e immagine avversaria con le probabilità prima e dopo; accuratezza al crescere di ε su 200 immagini di test confrontata con rumore casuale (`src/adversarial/attacks.ts`).
- **Calibrazione e incertezza** (`calibration.html`): diagramma di affidabilità ed ECE della CNN prima e dopo il temperature scaling (T scelta su un set di calibrazione separato), istogramma della fiducia; in 2D una rete sola, un ensemble di cinque reti e il MC dropout, con le mappe del disaccordo (`src/calibration`).
- **Interpretabilità avanzata** (`interp.html`): Integrated Gradients con baseline a scelta, cammino dalla baseline all'immagine e verifica della completezza; massimizzazione delle attivazioni per le classi e per i filtri del secondo strato, accanto alle immagini di test che li attivano di più (`src/interp/methods.ts`).

## Altre architetture e altri modi di imparare

- **Apprendimento contrastivo** (`contrastive.html`): SimCLR in miniatura su MNIST o Fashion-MNIST, senza etichette: due viste ritoccate per immagine, encoder denso a 32 dimensioni, perdita InfoNCE. Valutazione con k-NN usando solo 10 etichette per classe, confrontata con lo stesso k-NN sui pixel; spazio delle rappresentazioni (PCA) con le immagini più vicine al punto cliccato (`src/contrastive`, allenamento in un worker).
- **Tokenizzazione BPE** (`bpe.html`): Byte Pair Encoding sui proverbi, una fusione alla volta, con il testo colorato per token, la tabella delle fusioni, il vocabolario, la compressione e la tokenizzazione di una frase scritta da chi usa la pagina (`src/bpe/bpe.ts`).
- **Graph Neural Networks** (`gnn.html`): una GCN con matrici dense su un grafo a tre comunità (stochastic block model) con poche etichette note, confrontata con la stessa rete senza archi; disposizione a forze (d3-force), campo recettivo al passaggio del mouse e rappresentazioni del primo strato (`src/gnn/gcn.ts`).
- **Modelli di diffusione** (`diffusion.html`): un DDPM in 2D sulle stesse distribuzioni della GAN, con rumore in avanti regolabile passo per passo e generazione all'indietro animata, traiettorie dei punti e frecce del denoising (`src/diffusion/ddpm.ts`).

## Struttura

| Cartella | Contenuto |
| --- | --- |
| `src/nn` | La rete: attivazioni, strati densi, backpropagation, SGD e Adam, calcolo passo per passo di un esempio. Nessuna dipendenza dal DOM. |
| `src/data` | Generatori dei dataset 2D e divisione train/test. |
| `src/train` | Web Worker che allena la rete e invia istantanee alla pagina. |
| `src/viz` | Grafo della rete (SVG con D3), mappe di colore (Canvas), curve di perdita (uPlot). |
| `src/ui` | Pannello dei parametri (lil-gui) e testi del passo per passo. |
| `src/gpu` | Shader WGSL e motore di allenamento WebGPU. |
| `src/mnist` | Pagine MNIST e Fashion-MNIST: caricamento dei file IDX, worker di allenamento, riquadro di disegno. |
| `src/iris` | Pagina Iris e dati. |
| `src/deep` | Framework per le reti avanzate: parametri, Adam, strati (denso, conv, pooling, attivazioni), operazioni su matrici, ciclo di allenamento dei worker. |
| `src/cnn`, `src/autoencoder`, `src/rnn`, `src/transformer` | Modello, worker e pagina di ciascuna rete avanzata. |
| `src/optim` | Superfici di perdita, ottimizzatori in 2D e confronto delle regolarizzazioni. |
| `src/init`, `src/saliency`, `src/gan`, `src/rl` | Pagine di inizializzazione, salienza, GAN e reinforcement learning. |
| `src/validation`, `src/adversarial`, `src/calibration`, `src/interp` | Pagine di validazione, attacchi avversari, calibrazione e interpretabilità avanzata. |
| `src/contrastive`, `src/bpe`, `src/gnn`, `src/diffusion` | Apprendimento contrastivo (con worker), tokenizzazione BPE, GCN e modello di diffusione. |
| `src/course` | Pagina del percorso guidato e testo delle lezioni. |
| `src/text` | Testo dei proverbi e preparazione dei testi a caratteri. |
| `public/mnist`, `public/fashion` | Sottoinsiemi di MNIST e Fashion-MNIST inclusi nel repo. |
| `tests` | Gradient check, apprendimento su XOR, dataset. |

## Come gira in tempo reale

L'allenamento gira in un Web Worker per non bloccare la pagina. Circa 30 volte al secondo il worker esegue alcuni passi di discesa del gradiente, valuta la rete su una griglia 48 × 48 del piano e invia pesi, metriche e uscite dei neuroni. La pagina disegna sempre l'ultima istantanea ricevuta con `requestAnimationFrame`.

