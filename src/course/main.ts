import '../style.css';
import { CHAPTERS } from './lessons';

const KEY = 'percorso-fatte';
const done = new Set<string>(JSON.parse(localStorage.getItem(KEY) ?? '[]') as string[]);
const total = CHAPTERS.reduce((s, c) => s + c.lessons.length, 0);

function updateProgress(): void {
  document.querySelector('#progress-text')!.textContent = `${done.size} di ${total} lezioni fatte`;
  document.querySelector<HTMLDivElement>('#progress-fill')!.style.width = `${(done.size / total) * 100}%`;
  localStorage.setItem(KEY, JSON.stringify([...done]));
}

const el = (tag: string, cls: string, text = ''): HTMLElement => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text) e.textContent = text;
  return e;
};

let n = 0;
const root = document.querySelector('#chapters')!;
CHAPTERS.forEach((chapter, ci) => {
  const sec = el('section', 'chapter');
  sec.append(el('h2', 'chapter-title', `Capitolo ${ci + 1}. ${chapter.title}`), el('p', 'chapter-intro', chapter.intro));
  const grid = el('div', 'lessons');
  for (const lesson of chapter.lessons) {
    n++;
    const card = el('article', 'lesson');
    if (done.has(lesson.id)) card.classList.add('done');
    const head = el('div', 'lesson-head');
    head.append(el('span', 'lesson-num', String(n)), el('h3', '', lesson.title));
    const learn = el('p', 'lesson-learn', lesson.learn);
    const tryTitle = el('b', 'lesson-sub', 'Prova');
    const ol = el('ol', 'lesson-try');
    for (const t of lesson.tryIt) ol.appendChild(el('li', '', t));
    const q = document.createElement('details');
    q.className = 'lesson-q';
    const sum = el('summary', '', lesson.question);
    q.append(sum, el('p', '', lesson.answer));
    const foot = el('div', 'lesson-foot');
    const link = document.createElement('a');
    link.className = 'lesson-open';
    link.href = `./${lesson.page}`;
    link.textContent = 'Apri la lezione →';
    const label = document.createElement('label');
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = done.has(lesson.id);
    cb.onchange = () => {
      if (cb.checked) done.add(lesson.id);
      else done.delete(lesson.id);
      card.classList.toggle('done', cb.checked);
      updateProgress();
    };
    label.append(cb, ' Fatta');
    foot.append(link, label);
    card.append(head, learn, tryTitle, ol, q, foot);
    grid.appendChild(card);
  }
  sec.appendChild(grid);
  root.appendChild(sec);
});
updateProgress();
