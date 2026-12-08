/**
 * Testo per allenare le reti su sequenze di caratteri: proverbi italiani della tradizione
 * popolare, uno per riga. È piccolo apposta: la rete impara in pochi minuti nel browser.
 */
export const PROVERBI = `chi va piano va sano e va lontano.
chi dorme non piglia pesci.
chi trova un amico trova un tesoro.
chi la fa l'aspetti.
chi semina vento raccoglie tempesta.
chi tace acconsente.
chi cerca trova.
chi rompe paga e i cocci sono suoi.
chi va con lo zoppo impara a zoppicare.
chi ben comincia è a metà dell'opera.
chi non risica non rosica.
chi troppo vuole nulla stringe.
chi fa da sé fa per tre.
chi ha tempo non aspetti tempo.
chi lascia la via vecchia per la nuova sa quel che lascia ma non sa quel che trova.
chi si contenta gode.
chi di spada ferisce di spada perisce.
chi è causa del suo mal pianga sé stesso.
chi semina raccoglie.
chi disprezza compra.
chi non fa non falla.
chi ride il venerdì piange la domenica.
chi non ha testa abbia gambe.
chi tardi arriva male alloggia.
chi va al mulino s'infarina.
chi si somiglia si piglia.
chi ha fatto trenta può fare trentuno.
chi di speranza vive disperato muore.
chi pecora si fa il lupo se la mangia.
chi mangia solo crepa solo.
chi non lavora non mangia.
chi ha il pane non ha i denti.
chi la dura la vince.
chi si loda s'imbroda.
chi tace non dice niente.
chi vivrà vedrà.
chi primo arriva meglio alloggia.
chi vuol vada e chi non vuol mandi.
l'abito non fa il monaco.
l'appetito vien mangiando.
l'erba del vicino è sempre più verde.
l'unione fa la forza.
l'occhio del padrone ingrassa il cavallo.
l'ospite è come il pesce: dopo tre giorni puzza.
l'apparenza inganna.
l'esperienza è madre di scienza.
l'ozio è il padre dei vizi.
la gatta frettolosa fa i gattini ciechi.
la notte porta consiglio.
la pazienza è la virtù dei forti.
la fortuna aiuta gli audaci.
la lingua batte dove il dente duole.
la mela non cade lontano dall'albero.
la speranza è l'ultima a morire.
la gallina vecchia fa buon brodo.
la superbia andò a cavallo e tornò a piedi.
la bugia ha le gambe corte.
la prima impressione è quella che conta.
la madre degli sciocchi è sempre incinta.
la fretta è cattiva consigliera.
la miglior difesa è l'attacco.
la verità viene sempre a galla.
le bugie hanno le gambe corte.
le vie del signore sono infinite.
le parole volano, gli scritti restano.
il buon giorno si vede dal mattino.
il lupo perde il pelo ma non il vizio.
il mattino ha l'oro in bocca.
il riso fa buon sangue.
il tempo è denaro.
il fine giustifica i mezzi.
il diavolo fa le pentole ma non i coperchi.
il pesce puzza dalla testa.
il silenzio è d'oro.
il troppo stroppia.
il vino fa buon sangue.
il cane morde sempre lo straccione.
il sangue non è acqua.
il gioco è bello quando dura poco.
il meglio è nemico del bene.
il medico pietoso fa la piaga purulenta.
il primo amore non si scorda mai.
il tempo guarisce ogni ferita.
il buon vino fa buon sangue.
il diavolo non è così brutto come lo si dipinge.
il lupo cambia il pelo ma non il vizio.
il frutto proibito è il più dolce.
il sole bacia i belli.
i panni sporchi si lavano in famiglia.
i soldi non fanno la felicità.
i guai della pentola li sa il mestolo.
gli esami non finiscono mai.
gli amici si vedono nel momento del bisogno.
gallina che canta ha fatto l'uovo.
meglio tardi che mai.
meglio soli che male accompagnati.
meglio un uovo oggi che una gallina domani.
meglio un asino vivo che un dottore morto.
meglio prevenire che curare.
meglio poco che niente.
moglie e buoi dei paesi tuoi.
morto un papa se ne fa un altro.
non tutto il male vien per nuocere.
non è tutto oro quel che luccica.
non svegliare il can che dorme.
non dire gatto se non ce l'hai nel sacco.
non si può avere la botte piena e la moglie ubriaca.
non c'è rosa senza spine.
non c'è due senza tre.
non rimandare a domani quello che puoi fare oggi.
non fasciarti la testa prima di rompertela.
non si vive di solo pane.
non tutte le ciambelle riescono col buco.
non c'è peggior sordo di chi non vuol sentire.
non piangere sul latte versato.
non è bello ciò che è bello ma è bello ciò che piace.
non si muove foglia che dio non voglia.
non ci sono più le mezze stagioni.
occhio non vede cuore non duole.
ogni lasciata è persa.
ogni medaglia ha il suo rovescio.
ogni promessa è debito.
ogni simile ama il suo simile.
ogni scarrafone è bello a mamma sua.
ogni cosa a suo tempo.
ogni bel gioco dura poco.
ride bene chi ride ultimo.
rosso di sera bel tempo si spera.
sbagliando s'impara.
tra il dire e il fare c'è di mezzo il mare.
tanto va la gatta al lardo che ci lascia lo zampino.
tutte le strade portano a roma.
tutto è bene quel che finisce bene.
una mano lava l'altra.
una rondine non fa primavera.
una mela al giorno toglie il medico di torno.
uomo avvisato mezzo salvato.
anno nuovo vita nuova.
aprile ogni goccia un barile.
batti il ferro finché è caldo.
buon sangue non mente.
can che abbaia non morde.
casa mia casa mia, per piccina che tu sia, tu mi sembri una badia.
cosa fatta capo ha.
dagli amici mi guardi dio, che dai nemici mi guardo io.
dimmi con chi vai e ti dirò chi sei.
dio li fa e poi li accoppia.
due cuori e una capanna.
fatta la legge trovato l'inganno.
fidarsi è bene, non fidarsi è meglio.
gatto ci cova.
impara l'arte e mettila da parte.
in bocca al lupo.
in vino veritas.
l'amore non è bello se non è litigarello.
lontano dagli occhi lontano dal cuore.
mal comune mezzo gaudio.
natale con i tuoi, pasqua con chi vuoi.
paese che vai usanza che trovi.
patti chiari amicizia lunga.
piove sul bagnato.
quando il gatto non c'è i topi ballano.
quando si chiude una porta si apre un portone.
ad ogni uccello il suo nido è bello.
a buon intenditor poche parole.
a caval donato non si guarda in bocca.
a mali estremi estremi rimedi.
a ogni santo la sua candela.
a tavola non s'invecchia.
al cuor non si comanda.
altezza mezza bellezza.
campa cavallo che l'erba cresce.
cambiano i suonatori ma la musica è sempre quella.
chi nasce tondo non muore quadro.
dove c'è fumo c'è arrosto.
del senno di poi son piene le fosse.
finché c'è vita c'è speranza.
fra i due litiganti il terzo gode.
gallo che canta presto, presto la gallina mangia.
il cliente ha sempre ragione.
il lavoro nobilita l'uomo.
l'uomo propone e dio dispone.
le ore del mattino hanno l'oro in bocca.
mogli e buoi dei paesi tuoi.
nella botte piccola c'è il vino buono.
o mangi questa minestra o salti dalla finestra.
paese piccolo gente mormora.
prima il dovere poi il piacere.
quattro occhi vedono meglio di due.
sotto la neve pane, sotto la pioggia fame.
tale padre tale figlio.
tempo al tempo.
uno per tutti, tutti per uno.
volere è potere.
`;

/** Alfabeto del testo: i caratteri distinti, ordinati. */
export function vocabulary(text: string): string[] {
  return [...new Set(text)].sort();
}

/** Prepara un testo: minuscole, spazi semplici, niente righe vuote. */
export function normalizeText(text: string): string {
  return text
    .toLowerCase()
    .replace(/\r/g, '')
    .replace(/[ \t]+/g, ' ')
    .replace(/\n{2,}/g, '\n')
    .trim()
    .concat('\n');
}
