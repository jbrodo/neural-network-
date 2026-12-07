# Rete neurale in tempo reale

Una rete neurale scritta da zero in TypeScript, che si allena nel browser mentre ne guardi il funzionamento: pesi, uscita di ogni neurone, confine di decisione e curve di perdita si aggiornano circa 30 volte al secondo.

Progetto didattico: niente librerie di machine learning, così ogni passo (forward, backpropagation, discesa del gradiente) è leggibile nel codice.

L'app ha due pagine: **Piano 2D** (`index.html`) e **Cifre (MNIST)** (`mnist.html`).

## Avvio

```bash
npm install
npm run dev      # apre l'app su http://localhost:5173
npm test         # test, incluso il controllo numerico dei gradienti
npm run build    # versione statica in dist/
npm run mnist    # (facoltativo) riscarica MNIST; es. `npm run mnist -- 60000 10000` per il set completo
```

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

Suggerimento per il piano 2D: la spirale è difficile. Prova `8, 8, 8` con ReLU e Adam a learning rate 0.01.

## Struttura

| Cartella | Contenuto |
| --- | --- |
| `src/nn` | La rete: attivazioni, strati densi, backpropagation, SGD e Adam, calcolo passo per passo di un esempio. Nessuna dipendenza dal DOM. |
| `src/data` | Generatori dei dataset 2D e divisione train/test. |
| `src/train` | Web Worker che allena la rete e invia istantanee alla pagina. |
| `src/viz` | Grafo della rete (SVG con D3), mappe di colore (Canvas), curve di perdita (uPlot). |
| `src/ui` | Pannello dei parametri (lil-gui) e testi del passo per passo. |
| `src/mnist` | Pagina MNIST: caricamento dei file IDX, worker di allenamento, riquadro di disegno. |
| `public/mnist` | Sottoinsieme di MNIST incluso nel repo. |
| `tests` | Gradient check, apprendimento su XOR, dataset. |

## Come gira in tempo reale

L'allenamento gira in un Web Worker per non bloccare la pagina. Circa 30 volte al secondo il worker esegue alcuni passi di discesa del gradiente, valuta la rete su una griglia 48 × 48 del piano e invia pesi, metriche e uscite dei neuroni. La pagina disegna sempre l'ultima istantanea ricevuta con `requestAnimationFrame`.

## Prossimi passi

- Accelerazione con WebGPU.
