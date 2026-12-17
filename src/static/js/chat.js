/* Assistant NIDS : bulle de discussion présente sur toutes les pages.
   Les réponses viennent de /api/chat (mode hors-ligne ou LLM si une clé est configurée). */
(() => {
  const PAGE = document.body.dataset.page || '';
  const KEY = 'nids_chat_history';
  let history = [];
  try { history = JSON.parse(sessionStorage.getItem(KEY) || '[]'); } catch { history = []; }

  const md = (s) => NIDS.esc(s)
    .replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/^- (.*)$/gm, '• $1')
    .replace(/\n/g, '<br>');

  const root = document.createElement('div');
  root.innerHTML = `
    <button id="chat-fab" class="chat-fab" aria-label="Ouvrir l'assistant" title="Assistant NIDS">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg>
    </button>
    <section id="chat-panel" class="chat-panel hidden" role="dialog" aria-label="Assistant NIDS">
      <header><div><b>Assistant NIDS</b><span id="chat-mode" class="badge muted">hors-ligne</span></div>
        <button class="chat-x" id="chat-close" aria-label="Fermer">×</button></header>
      <div class="chat-log" id="chat-log" role="log" aria-live="polite"></div>
      <div class="chat-sugg" id="chat-sugg"></div>
      <form id="chat-form"><input type="text" id="chat-in" autocomplete="off" maxlength="1000" aria-label="Votre question" placeholder="Posez une question (ex. c'est quoi sttl ?)">
        <button class="btn primary small" type="submit">Envoyer</button></form>
      <div class="chat-foot">Outil d'aide : la détection est faite par les modèles ML, pas par l'assistant.</div>
    </section>`;
  document.body.appendChild(root);
  const $ = (id) => document.getElementById(id);
  const log = $('chat-log');

  function add(role, text, save = true) {
    const div = document.createElement('div');
    div.className = 'msg ' + role;
    div.innerHTML = role === 'bot' ? md(text) : NIDS.esc(text);
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
    if (save) {
      history.push({ role: role === 'bot' ? 'assistant' : 'user', content: text });
      history = history.slice(-20);
      sessionStorage.setItem(KEY, JSON.stringify(history));
    }
    return div;
  }
  function suggest(list) {
    $('chat-sugg').innerHTML = (list || []).map((s) => `<button class="chip" type="button">${NIDS.esc(s)}</button>`).join('');
    $('chat-sugg').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => ask(b.textContent)));
  }
  // avis sur une réponse, enregistré dans la base locale de l'application
  function rate(div, q, r) {
    const box = document.createElement('div');
    box.className = 'msg-rate';
    box.innerHTML = '<button type="button" aria-label="Réponse utile">👍</button><button type="button" aria-label="Réponse pas utile">👎</button>';
    box.querySelectorAll('button').forEach((b, i) => b.addEventListener('click', async () => {
      try { await NIDS.post('/api/chat/feedback', { question: q, answer: r.answer, mode: r.mode, helpful: i === 0 }); box.textContent = 'Merci pour votre avis.'; }
      catch (e) { box.textContent = '⚠ ' + e.message; }
    }));
    div.appendChild(box);
    log.scrollTop = log.scrollHeight;
  }
  async function ask(q) {
    q = (q || '').trim();
    if (!q) return;
    add('user', q);
    const wait = add('bot', '…', false);
    wait.classList.add('typing');
    try {
      const r = await NIDS.post('/api/chat', { message: q, history: history.slice(0, -1), page: PAGE });
      wait.remove();
      rate(add('bot', r.answer), q, r);
      suggest(r.did_you_mean && r.did_you_mean.length ? r.did_you_mean : r.suggestions);
    } catch (e) {
      wait.remove();
      add('bot', '⚠ ' + (e.message || e), false);
    }
  }

  function open() {
    $('chat-panel').classList.remove('hidden');
    $('chat-fab').classList.add('hidden');
    $('chat-in').focus();
  }
  function close() {
    $('chat-panel').classList.add('hidden');
    $('chat-fab').classList.remove('hidden');
  }
  $('chat-fab').addEventListener('click', open);
  $('chat-close').addEventListener('click', close);
  $('chat-form').addEventListener('submit', (e) => { e.preventDefault(); const v = $('chat-in').value; $('chat-in').value = ''; ask(v); });

  history.forEach((h) => add(h.role === 'assistant' ? 'bot' : 'user', h.content, false));
  if (!history.length) add('bot', "Bonjour ! Je réponds aux questions sur l'application, les données et les résultats. Essayez une suggestion ci-dessous.", false);
  NIDS.get('/api/chat/info?page=' + encodeURIComponent(PAGE)).then((i) => {
    suggest(i.suggestions);
    if (i.llm) { $('chat-mode').textContent = 'IA'; $('chat-mode').className = 'badge info'; $('chat-mode').title = i.model; }
  }).catch(() => {});

  window.NIDSChat = { open, ask };
})();
