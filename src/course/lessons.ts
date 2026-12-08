/** Le lezioni del percorso, in ordine. Ogni lezione porta a una pagina della app. */
export interface Lesson {
  id: string;
  page: string;
  title: string;
  learn: string;
  tryIt: string[];
  question: string;
  answer: string;
}

export interface Chapter {
  title: string;
  intro: string;
  lessons: Lesson[];
}

export const CHAPTERS: Chapter[] = [
  {
    title: 'Le basi',
    intro: 'Che cos’è un neurone, come si mettono in fila e come una rete impara dai propri errori.',
    lessons: [
      {
        id: 'piano',
        page: 'piano.html',
        title: 'Una rete che separa due colori',
        learn:
          'Ogni neurone fa una somma pesata dei suoi ingressi e la passa per una funzione di attivazione. Da solo traccia una linea; messi in strati, i neuroni combinano le linee in confini curvi. Allenare vuol dire aggiustare i pesi un poco alla volta per ridurre la perdita.',
        tryIt: [
          'Con il dataset Cerchio, metti «Strati nascosti» a 1: la rete non ci riesce. Poi prova 3 e poi 4, 2. Quanti neuroni servono?',
          'Passa sopra i neuroni del primo strato: ognuno è una linea. Guarda come quelli dopo le combinano.',
          'Scegli la Spirale, la più difficile: prova 8, 8, 8 con ReLU, Adam e learning rate 0.01.',
        ],
        question: 'Perché con l’attivazione «lineare» la rete non riesce a separare il cerchio, qualunque sia il numero di strati?',
        answer:
          'Perché una composizione di funzioni lineari è ancora lineare: tutta la rete equivale a un solo neurone e può tracciare solo una linea retta. Sono le attivazioni non lineari (tanh, ReLU, sigmoide) a permettere le curve.',
      },
      {
        id: 'passo',
        page: 'piano.html',
        title: 'Passo per passo: forward e backpropagation',
        learn:
          'Con «Segui un esempio» la rete si ferma e mostra, con i numeri veri, cosa succede a un solo punto: il calcolo in avanti, la perdita, il gradiente che torna indietro strato per strato (backpropagation) e l’aggiornamento dei pesi.',
        tryIt: [
          'Premi «Segui un esempio» e avanza fino alla perdita: confrontala con la probabilità prevista.',
          'Nella fase all’indietro, trova un neurone con δ quasi zero: i suoi pesi cambieranno molto o poco?',
          'Alza il learning rate e rifai il passo: di quanto cambiano ora i pesi?',
        ],
        question: 'Cosa dice il segno del gradiente di un peso?',
        answer:
          'In che direzione cresce la perdita se quel peso aumenta. La discesa del gradiente sposta il peso nella direzione opposta, di un passo proporzionale al learning rate.',
      },
      {
        id: 'curva',
        page: 'regression.html',
        title: 'Imparare una curva (regressione)',
        learn:
          'Non sempre si deve scegliere una classe: a volte si vuole un numero. Qui la rete impara una funzione y = f(x) dai punti. Con «Mostra i contributi» si vede che la curva finale è la somma dei pezzi prodotti dai neuroni nascosti.',
        tryIt: [
          'Con il Gradino, confronta tanh e ReLU: quale disegna lo spigolo meglio? Guarda i contributi.',
          'Metti pochi punti (10) e alza il rumore: la curva passa per tutti i punti di train ma l’errore di test sale?',
          'Con 1 solo neurone nascosto, quali curve riesce a imparare?',
        ],
        question: 'Con la ReLU, perché la curva imparata è fatta di segmenti dritti?',
        answer:
          'Ogni neurone ReLU è zero fino a un punto e poi una retta: sommandone tanti si ottiene una spezzata, con un angolo dove si accende ciascun neurone.',
      },
      {
        id: 'iris',
        page: 'iris.html',
        title: 'Dati veri: i fiori di iris',
        learn:
          'Quattro misure di un fiore, tre specie: un problema di classificazione con più di due classi (softmax). Si vede perché conviene standardizzare gli ingressi e come leggere una matrice di confusione.',
        tryIt: [
          'Cambia gli assi e trova la coppia di misure che separa meglio le specie.',
          'Con i cursori, inventa un fiore a metà tra versicolor e virginica: cosa dicono le probabilità?',
          'Metti «Quota train» a 0.3: l’accuratezza di test cambia molto tra una divisione e l’altra?',
        ],
        question: 'Perché le misure vengono standardizzate prima di entrare nella rete?',
        answer:
          'Perché misure con scale diverse (centimetri grandi e piccoli) farebbero dominare alcuni ingressi e renderebbero la discesa del gradiente lenta e sbilanciata; con media 0 e deviazione 1 tutti partono alla pari.',
      },
    ],
  },
  {
    title: 'Allenare bene',
    intro: 'Come si scende lungo la perdita e come evitare che la rete impari a memoria.',
    lessons: [
      {
        id: 'inizializzazione',
        page: 'init.html',
        title: 'Inizializzazione e funzioni di attivazione',
        learn:
          'In una rete profonda il segnale e il gradiente attraversano molti strati: se a ogni strato si rimpiccioliscono svaniscono, se crescono esplodono. Si vede come la scala dei pesi iniziali e la funzione di attivazione decidono quale dei due succede.',
        tryIt: [
          'Con tanh e pesi piccoli, guarda gli istogrammi scendendo negli strati: cosa resta all’ultimo?',
          'Passa a pesi grandi: quanti neuroni sono saturi? Che fine fa il gradiente dei primi strati?',
          'Allena ReLU con He e poi sigmoide con pesi grandi, 10 strati: confronta le curve.',
        ],
        question: 'Perché con la ReLU si usa varianza 2/n invece di 1/n?',
        answer:
          'La ReLU azzera circa metà dei valori, quindi a ogni strato la varianza del segnale si dimezzerebbe. Raddoppiare la varianza dei pesi compensa esattamente quella perdita (inizializzazione di He).',
      },
      {
        id: 'ottimizzatori',
        page: 'optimizers.html',
        title: 'Ottimizzatori: SGD, Momentum, RMSProp, Adam',
        learn:
          'Quattro ottimizzatori partono dallo stesso punto della stessa superficie di perdita. SGD segue il gradiente, il momentum accumula velocità, RMSProp e Adam adattano il passo a ogni direzione.',
        tryIt: [
          'Sulla Valle stretta, guarda SGD rimbalzare tra le pareti. Poi alza η per SGD fino a farlo divergere.',
          'Su Due valli, quale ottimizzatore arriva al minimo più basso? Cambia il punto di partenza.',
          'Aggiungi rumore del mini-batch: chi ne soffre di più?',
        ],
        question: 'Perché il momentum aiuta nella valle stretta?',
        answer:
          'Di traverso i gradienti cambiano segno a ogni passo e nella media si annullano; lungo la valle hanno sempre lo stesso verso e si sommano. Così il momentum smorza i rimbalzi e accelera dove serve.',
      },
      {
        id: 'regolarizzazione',
        page: 'optimizers.html#regolarizzazione',
        title: 'Regolarizzazione: weight decay, dropout, batch norm',
        learn:
          'Con pochi dati e una rete grande, la rete impara anche il rumore (overfitting). Quattro reti identiche, una senza regolarizzazione e tre con tecniche diverse, si allenano insieme sugli stessi punti.',
        tryIt: [
          'Con 15 punti di train e rumore alto, confronta i confini: quale è più liscio?',
          'Porta i punti a 240: le differenze tra le reti si riducono. Perché?',
          'Metti dropout al 50% e weight decay a 2: si può esagerare con la regolarizzazione?',
        ],
        question: 'Perché la perdita di test può salire mentre l’accuratezza di test resta quasi uguale?',
        answer:
          'L’accuratezza conta solo se la classe è giusta; la perdita misura anche quanto la rete è sicura. Una rete in overfitting diventa sicurissima anche sui punti che sbaglia, e quegli errori «convinti» costano molto nella perdita.',
      },
    ],
  },
  {
    title: 'Immagini',
    intro: 'Dalle 784 cifre di un’immagine ai filtri che scorrono, fino a reti che comprimono e generano.',
    lessons: [
      {
        id: 'mnist',
        page: 'mnist.html',
        title: 'Cifre scritte a mano (MNIST)',
        learn:
          'La stessa rete di prima, con 784 ingressi e 10 uscite. Si vedono i pesi del primo strato come immagini e, se il browser lo permette, l’allenamento gira sulla GPU con WebGPU.',
        tryIt: [
          'Allena per un’epoca, poi disegna una cifra storta o piccola: la rete se la cava?',
          'Guarda la matrice di confusione: quali cifre confonde di più? Ha senso?',
          'Se hai WebGPU, prova 512 neuroni e batch 256 e confronta gli esempi al secondo tra CPU e GPU.',
        ],
        question: 'Perché un 1 disegnato molto a sinistra può essere riconosciuto male?',
        answer:
          'Ogni neurone del primo strato ha un peso fisso per ogni pixel: se il tratto cade su pixel diversi da quelli visti in allenamento, la somma pesata cambia. La rete densa non sa che un tratto spostato è lo stesso tratto (le CNN invece sì, in parte).',
      },
      {
        id: 'moda',
        page: 'fashion.html',
        title: 'Capi d’abbigliamento (Fashion-MNIST)',
        learn: 'Stesso formato delle cifre, problema più difficile: magliette, camicie e maglioni si somigliano.',
        tryIt: [
          'Confronta l’accuratezza con quella delle cifre, a parità di rete e di epoche.',
          'Nella matrice di confusione, quali capi si confondono? Guardali tra gli errori.',
        ],
        question: 'Perché lo stesso modello ottiene meno qui che sulle cifre?',
        answer:
          'Le classi si sovrappongono di più: forma e contorno di una camicia e di una maglietta sono simili, e a 28 × 28 pixel molti dettagli (bottoni, colletto) si perdono.',
      },
      {
        id: 'cnn',
        page: 'cnn.html',
        title: 'Reti convoluzionali: filtri e feature map',
        learn:
          'Piccoli filtri scorrono sull’immagine e cercano lo stesso dettaglio in ogni posizione; il pooling rimpicciolisce le mappe. Con pochissimi parametri si supera la rete densa.',
        tryIt: [
          'Con 2 filtri nel primo strato, guarda cosa diventa ciascuno durante l’allenamento.',
          'Disegna una cifra e seguila strato per strato: dove si accendono le mappe?',
          'Confronta il numero di parametri con quello della rete densa delle cifre.',
        ],
        question: 'Perché la mappa di un filtro 5 × 5 su un’immagine 28 × 28 è 24 × 24?',
        answer: 'Il filtro deve stare tutto dentro l’immagine: le posizioni possibili per ogni lato sono 28 − 5 + 1 = 24.',
      },
      {
        id: 'salienza',
        page: 'saliency.html',
        title: 'Interpretabilità: mappe di salienza',
        learn:
          'Quali pixel hanno deciso la risposta? Con lo stesso gradiente dell’allenamento, calcolato rispetto all’immagine invece che ai pesi, si ottengono mappe di salienza. Le confrontiamo con l’occlusione, che copre pezzi d’immagine e guarda cosa cambia.',
        tryIt: [
          'Guarda le mappe con la rete non allenata, poi dopo 10 secondi di allenamento: cosa cambia?',
          'Premi «Un errore della rete»: la mappa spiega perché ha sbagliato?',
          'Clicca una classe diversa da quella scelta: quali tratti la rete «cerca» per quella classe?',
        ],
        question: 'Perché il gradiente rispetto ai pixel dice qualcosa su cosa conta?',
        answer:
          'Indica di quanto cambierebbe il punteggio della classe ritoccando ogni pixel: dove è grande, piccole modifiche cambiano molto la decisione. È però un’informazione locale e rumorosa, per questo si usano varianti come SmoothGrad o metodi diversi come l’occlusione.',
      },
      {
        id: 'autoencoder',
        page: 'autoencoder.html',
        title: 'Autoencoder: lo spazio latente',
        learn:
          'Una rete che impara senza etichette a comprimere ogni immagine in 2 numeri e a ricostruirla. Le immagini simili finiscono vicine, e da ogni punto dello spazio latente si può generare un’immagine nuova.',
        tryIt: [
          'Allena qualche epoca e passa sopra lo spazio latente: dove vivono gli 1? E gli 0?',
          'Genera un’immagine tra due gruppi di colori diversi: cosa viene fuori?',
          'Accendi «Pixel spenti» al 50%: riesce a ricostruire le cifre rovinate?',
        ],
        question: 'Perché le ricostruzioni sono sfocate?',
        answer:
          'Due soli numeri non bastano a descrivere ogni dettaglio: il decodificatore produce la «media» delle immagini che finiscono in quel punto, e la media di tante cifre simili è sfocata.',
      },
    ],
  },
  {
    title: 'Sequenze e linguaggio',
    intro: 'Reti che leggono un carattere alla volta e prevedono il successivo, come i modelli linguistici.',
    lessons: [
      {
        id: 'rnn',
        page: 'rnn.html',
        title: 'Reti ricorrenti: memoria nel tempo',
        learn:
          'Una RNN porta con sé una memoria che aggiorna a ogni carattere. Si allena «srotolandola» nel tempo (backpropagation nel tempo), e si vede come il gradiente svanisce andando indietro.',
        tryIt: [
          'Allena e leggi il testo generato ogni tanto: quando compaiono le prime parole vere?',
          'Metti «Passi di BPTT» a 5 e poi a 50: cambia la qualità del testo?',
          'Togli il taglio del gradiente e alza il learning rate: osserva la norma del gradiente.',
        ],
        question: 'Perché il gradiente tende a svanire andando indietro nel tempo?',
        answer:
          'A ogni passo indietro viene moltiplicato per la matrice ricorrente e per la derivata della tanh (minore di 1). Tante moltiplicazioni per numeri piccoli lo riducono in fretta, quindi i legami tra caratteri lontani si imparano male.',
      },
      {
        id: 'transformer',
        page: 'transformer.html',
        title: 'Transformer: l’attenzione',
        learn:
          'Invece di passarsi una memoria, ogni posizione guarda direttamente le precedenti e decide quanto ascoltarle (attenzione). È il cuore dei modelli linguistici moderni, qui in miniatura.',
        tryIt: [
          'Clicca i caratteri più probabili uno dopo l’altro e costruisci un proverbio.',
          'Passa sopra le righe delle matrici: trovi una testa che guarda sempre il carattere appena prima?',
          'Con 1 blocco e 1 testa, quanto peggiora la perdita?',
        ],
        question: 'Perché le matrici d’attenzione hanno il triangolo in alto a destra vuoto?',
        answer:
          'Perché l’attenzione è causale: per prevedere il carattere successivo una posizione può guardare solo il passato, altrimenti in allenamento vedrebbe la risposta.',
      },
    ],
  },
  {
    title: 'Generare e agire',
    intro: 'Reti che inventano dati nuovi e agenti che imparano dalle ricompense invece che dalle risposte giuste.',
    lessons: [
      {
        id: 'gan',
        page: 'gan.html',
        title: 'GAN: due reti che si sfidano',
        learn:
          'Un generatore trasforma rumore in dati, un discriminatore cerca di distinguere i falsi dai veri. Allenati uno contro l’altro, il generatore impara a produrre punti indistinguibili dai dati. In due dimensioni si vede tutto, compresi i difetti.',
        tryIt: [
          'Con «Otto nuvole», quante nuvole copre il generatore dopo un minuto? Prova learning rate più alti.',
          'Metti 5 passi del discriminatore per ogni passo del generatore: cosa succede alle frecce?',
          'Guarda lo spazio del rumore: come viene deformata la griglia per fare un anello?',
        ],
        question: 'Cos’è il collasso dei modi?',
        answer:
          'Il generatore trova poche uscite che ingannano il discriminatore e produce solo quelle, ignorando il resto dei dati (per esempio due nuvole su otto). Il discriminatore poi impara a smascherarle, il generatore salta altrove, e la varietà non arriva mai.',
      },
      {
        id: 'rl',
        page: 'rl.html',
        title: 'Reinforcement learning: imparare dalle ricompense',
        learn:
          'Un agente esplora una griglia e riceve solo ricompense: +1 al traguardo, −1 nelle trappole. Con il Q-learning stima quanto vale ogni azione in ogni casella; il valore del traguardo si propaga all’indietro finché emerge la strada migliore. La stessa idea con una rete neurale è il Deep Q-Network.',
        tryIt: [
          'Avvia a velocità lenta e guarda il blu partire dal traguardo e allargarsi.',
          'Metti ε a 0 dall’inizio: l’agente trova la strada? E con ε a 1?',
          'Aggiungi un muro sulla strada migliore cliccando la griglia: quanto ci mette ad adattarsi?',
        ],
        question: 'Perché serve γ < 1?',
        answer:
          'Con γ < 1 una ricompensa vale meno quanto più è lontana nel futuro: l’agente preferisce arrivare presto e i valori restano finiti anche se gli episodi sono lunghi. Con γ troppo basso però il traguardo lontano non conta quasi nulla e l’agente non lo cerca.',
      },
    ],
  },
];
