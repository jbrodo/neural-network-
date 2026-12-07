# Rete neurale in tempo reale

Una rete neurale scritta da zero in TypeScript, che si allena nel browser mentre ne guardi il funzionamento: pesi, uscita di ogni neurone, confine di decisione e curve di perdita si aggiornano circa 30 volte al secondo.

Progetto didattico: niente librerie di machine learning, così ogni passo (forward, backpropagation, discesa del gradiente) è leggibile nel codice.

## Avvio

```bash
npm install
npm run dev      # apre l'app su http://localhost:5173
npm test         # test, incluso il controllo numerico dei gradienti
npm run build    # versione statica in dist/
```

## Cosa si vede

- **La rete**: ogni quadratino è un neurone e mostra la sua uscita su tutto il piano. Le linee sono i pesi: spessore = intensità, blu = positivo, arancio = negativo. Passando il mouse su un neurone lo vedi in grande.
- **Il piano dei dati**: i punti da classificare e, sotto, la previsione della rete. Dove blu e arancio si incontrano c'è il confine di decisione.
- **Perdita**: quanto sbaglia la rete sui dati di addestramento e su quelli di test, epoca per epoca.

Dataset: cerchio, XOR, due nuvole, spirale, due lune. Parametri: rumore, numero di punti, strati nascosti (es. `4, 2`), attivazione (tanh, ReLU, sigmoide, lineare), learning rate, batch, SGD o Adam, regolarizzazione L2, velocità.

Suggerimento: la spirale è difficile. Prova `8, 8, 8` con ReLU e Adam a learning rate 0.01.

## Struttura

| Cartella | Contenuto |
| --- | --- |
| `src/nn` | La rete: attivazioni, strati densi, backpropagation, SGD e Adam. Nessuna dipendenza dal DOM. |
| `src/data` | Generatori dei dataset 2D e divisione train/test. |
| `src/train` | Web Worker che allena la rete e invia istantanee alla pagina. |
| `src/viz` | Grafo della rete (SVG con D3), mappe di colore (Canvas), curve di perdita (uPlot). |
| `src/ui` | Pannello dei parametri (lil-gui). |
| `tests` | Gradient check, apprendimento su XOR, dataset. |

## Come gira in tempo reale

L'allenamento gira in un Web Worker per non bloccare la pagina. Circa 30 volte al secondo il worker esegue alcuni passi di discesa del gradiente, valuta la rete su una griglia 48 × 48 del piano e invia pesi, metriche e uscite dei neuroni. La pagina disegna sempre l'ultima istantanea ricevuta con `requestAnimationFrame`.

## Prossimi passi

- Animazione passo per passo di forward e backpropagation su un singolo esempio.
- Fase MNIST: cifre scritte a mano, pesi del primo strato come immagini, disegno di una cifra dal vivo.
- Accelerazione con WebGPU.
