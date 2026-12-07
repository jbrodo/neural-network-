import type { ActivationName } from '../nn/activations';
import type { Phase, StepThrough } from '../nn/stepper';
import type { StepOverlay } from '../viz/network';

/** Numero con segno leggibile, tra parentesi se negativo dentro una formula. */
const f = (v: number, digits = 2) => v.toFixed(digits).replace('-', '−');
const fp = (v: number, digits = 2) => (v < 0 ? `(${f(v, digits)})` : f(v, digits));

const ACT_LABEL: Record<ActivationName, string> = {
  tanh: 'tanh',
  relu: 'ReLU',
  sigmoid: 'σ',
  linear: 'lineare',
};

const DERIV_LABEL: Record<ActivationName, string> = {
  tanh: "tanh'(z) = 1 − a²",
  relu: "ReLU'(z) = 1 se z > 0, altrimenti 0",
  sigmoid: "σ'(z) = a·(1 − a)",
  linear: "f'(z) = 1",
};

export function layerName(l: number, L: number): string {
  if (l === 0) return 'ingresso';
  if (l === L) return 'uscita';
  return `nascosto ${l}`;
}

export interface StepView {
  title: string;
  html: string;
  overlay: StepOverlay;
}

/** Testo, numeri ed evidenziazioni da mostrare per una fase. */
export function describePhase(st: StepThrough, phase: Phase): StepView {
  const L = st.sizes.length - 1;
  const actOf = (l: number): ActivationName => (l === L ? 'sigmoid' : st.activation);
  const values = (upTo: number) =>
    st.sizes.map((n, l) => (l <= upTo ? Array.from(st.activations(l), (v) => f(v)) : new Array<string | null>(n).fill(null)));
  const valueKinds = (upTo: number) => st.sizes.map((_, l) => (l <= upTo ? ('value' as const) : null));
  const yName = st.y === 1 ? 'blu (1)' : 'arancio (0)';
  const point = `il punto (${f(st.x[0])}, ${f(st.x[1])}), di classe ${yName}`;

  switch (phase.kind) {
    case 'forward': {
      const l = phase.layer;
      const layer = st.model.layers[l - 1];
      const input = st.activations(l - 1);
      const act = actOf(l);
      const rows = Array.from({ length: layer.nOut }, (_, j) => {
        const terms = Array.from({ length: layer.nIn }, (_, i) => `${fp(layer.W[j * layer.nIn + i])}·${fp(input[i])}`);
        const sum = layer.nIn <= 3 ? `${terms.join(' + ')} + ${fp(layer.b[j])}` : `Σ di ${layer.nIn} termini w·a + ${fp(layer.b[j])}`;
        const z = st.preActivations(l)[j];
        const a = st.activations(l)[j];
        return `<li><b>n${j + 1}</b>: z = ${sum} = <b>${f(z)}</b> → a = ${ACT_LABEL[act]}(${f(z)}) = <b>${f(a)}</b></li>`;
      });
      const intro =
        l === 1
          ? `Prendiamo ${point}. Le sue coordinate entrano nella rete come x₁ e x₂.`
          : `Le uscite dello strato precedente diventano gli ingressi di questo.`;
      return {
        title: `Forward · strato ${layerName(l, L)}`,
        html: `<p>${intro} Ogni neurone fa una somma pesata degli ingressi più il bias, <i>z = Σ w·a + b</i>, poi applica l'attivazione ${ACT_LABEL[act]}.</p><ul>${rows.join('')}</ul>`,
        overlay: { labels: values(l), labelKinds: valueKinds(l), activeWeights: [l - 1] },
      };
    }
    case 'loss': {
      const p = st.prediction;
      return {
        title: 'Perdita',
        html: `<p>La rete dice <b>p = ${f(p, 3)}</b>: è la probabilità che il punto sia blu. L'etichetta vera è <b>y = ${st.y}</b>.</p>
<p>Perdita (entropia incrociata): L = −[y·ln p + (1 − y)·ln(1 − p)] = <b>${f(st.loss, 3)}</b>.</p>
<p>${Math.abs(p - st.y) < 0.5 ? 'La previsione è dalla parte giusta, ma la perdita premia anche la sicurezza: più p è vicina a y, più L si avvicina a 0.' : 'La previsione è sbagliata: la perdita è alta, e i gradienti saranno grandi.'}</p>`,
        overlay: { labels: values(L), labelKinds: valueKinds(L), activeWeights: [] },
      };
    }
    case 'backward': {
      const l = phase.layer;
      const labels = st.sizes.map((n, k) =>
        k >= l ? Array.from(st.delta(k), (v) => `δ ${f(v, 3)}`) : k === l - 1 ? Array.from(st.activations(k), (v) => f(v)) : new Array<string | null>(n).fill(null),
      );
      const kinds = st.sizes.map((_, k) => (k >= l ? ('delta' as const) : k === l - 1 ? ('value' as const) : null));
      const edgeValues = st.sizes.slice(1).map((_, k) => (k >= l - 1 ? st.grads.W[k] : null));
      let body: string;
      if (l === L) {
        const d = st.delta(L)[0];
        body = `<p>Si parte dall'uscita. Con sigmoide ed entropia incrociata l'errore del neurone d'uscita è semplicemente <b>δ = p − y = ${f(st.prediction, 3)} − ${st.y} = ${f(d, 3)}</b>.</p>
<p>${d < 0 ? 'δ negativo: z dovrebbe salire, per spingere p verso 1.' : 'δ positivo: z dovrebbe scendere, per spingere p verso 0.'}</p>`;
      } else {
        const next = st.model.layers[l];
        const act = actOf(l);
        const dNext = st.delta(l + 1);
        const rows = Array.from({ length: st.sizes[l] }, (_, j) => {
          const terms = Array.from({ length: next.nOut }, (_, k) => `${fp(next.W[k * next.nIn + j])}·${fp(dNext[k], 3)}`);
          const back = terms.reduce((s, _t, k) => s + next.W[k * next.nIn + j] * dNext[k], 0);
          const sum = next.nOut <= 3 ? terms.join(' + ') : `Σ di ${next.nOut} termini w·δ`;
          const z = st.preActivations(l)[j];
          const a = st.activations(l)[j];
          const deriv = st.model.layers[l - 1].act.df(z, a);
          return `<li><b>n${j + 1}</b>: δ = (${sum}) · ${f(deriv)} = (${f(back, 3)}) · ${f(deriv)} = <b>${f(st.delta(l)[j], 3)}</b></li>`;
        });
        body = `<p>L'errore torna indietro lungo gli stessi pesi usati nel forward (regola della catena): ogni neurone riceve gli errori δ dello strato successivo pesati dai collegamenti, moltiplicati per la pendenza della sua attivazione, ${DERIV_LABEL[act]}.</p><ul>${rows.join('')}</ul>`;
      }
      body += `<p class="note">Ora conosciamo anche il gradiente dei pesi che entrano in questo strato: <i>∂L/∂w = δ · a dell'ingresso</i>. Spessore delle linee = |gradiente|; passa il mouse su una linea per il valore.</p>`;
      return {
        title: `Backpropagation · strato ${layerName(l, L)}`,
        html: body,
        overlay: { labels, labelKinds: kinds, activeWeights: [l - 1], edgeValues, edgeLabel: 'gradiente' },
      };
    }
    case 'update': {
      const changes: { l: number; i: number; j: number; from: number; to: number }[] = [];
      st.model.layers.forEach((layer, l) => {
        for (let j = 0; j < layer.nOut; j++)
          for (let i = 0; i < layer.nIn; i++) {
            const k = j * layer.nIn + i;
            changes.push({ l, i, j, from: layer.W[k], to: st.updated[l].W[k] });
          }
      });
      changes.sort((a, b) => Math.abs(b.to - b.from) - Math.abs(a.to - a.from));
      const top = changes
        .slice(0, 3)
        .map((c) => `<li>peso ${layerName(c.l, L)} n${c.i + 1} → ${layerName(c.l + 1, L)} n${c.j + 1}: ${f(c.from, 3)} → <b>${f(c.to, 3)}</b></li>`)
        .join('');
      return {
        title: 'Aggiornamento dei pesi',
        html: `<p>Ogni peso si sposta un poco contro il proprio gradiente: <i>w ← w − η·∂L/∂w</i>, con learning rate η = ${st.learningRate} (qui è la discesa del gradiente semplice su un solo esempio, anche se nel pannello hai scelto Adam). I cambiamenti più grandi:</p><ul>${top}</ul>
<p>Dopo l'aggiornamento la perdita su questo esempio passa da ${f(st.loss, 3)} a <b>${f(st.lossAfter, 3)}</b>. Premi <b>Applica</b> per scrivere i nuovi pesi nella rete: vedrai il confine spostarsi un poco.</p>`,
        overlay: {
          labels: st.sizes.map((n) => new Array<string | null>(n).fill(null)),
          labelKinds: st.sizes.map(() => null),
          activeWeights: st.model.layers.map((_, l) => l),
          edgeValues: st.grads.W,
          edgeLabel: 'gradiente',
        },
      };
    }
  }
}
