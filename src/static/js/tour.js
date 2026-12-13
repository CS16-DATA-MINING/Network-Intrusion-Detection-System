/* Visite guidée : proposée à la première visite, relançable depuis le menu.
   L'état est conservé dans localStorage (aucun compte, aucune base de données). */
(() => {
  const DONE = 'nids_tour_done';
  const STEP = 'nids_tour_step';
  const STEPS = [
    { url: '/', sel: '#kpis', title: 'Les chiffres clés', text: "Taille du jeu UNSW-NB15, nettoyage et performance des meilleurs modèles (F1 sur le jeu de test)." },
    { url: '/', sel: '.nav', title: 'Le menu', text: "Chaque page correspond à une étape de la chaîne Data Mining : exploration, tests, modèles, explicabilité, prédiction, PCAP, non supervisé." },
    { url: '/quality', sel: '#kpis', title: 'Qualité des données', text: "Doublons supprimés, flux identiques étiquetés différemment, contrôle de fuite entre train et test et valeurs extrêmes : on vérifie les données avant de modéliser." },
    { url: '/eda', sel: '#filters', title: 'Dashboard EDA', text: "Ces filtres (catégorie, protocole, service, plage de valeurs) mettent à jour en temps réel les statistiques, histogrammes + KDE, fréquences et corrélations." },
    { url: '/stats', sel: '.page-head', title: 'Tests statistiques', text: "Shapiro-Wilk, Mann-Whitney U, Kruskal-Wallis, Chi² et Spearman, avec correction de Benjamini-Hochberg. Chaque choix de test est justifié." },
    { url: '/models', sel: '.page-head', title: 'Modèles & résultats', text: "Zero-R, K-NN, arbre, Random Forest, Naïve Bayes, SVM… optimisés par GridSearchCV (5-fold) : tableau comparatif, matrices de confusion, ROC." },
    { url: '/importance', sel: '.page-head', title: 'Explicabilité', text: "Quelles variables comptent le plus ? Impureté, permutation, SHAP et information mutuelle sont comparées." },
    { url: '/predict', sel: '#presets', title: 'Prédiction temps réel', text: "Choisissez un exemple réel (DoS, Worms…) ou modifiez les champs : le modèle renvoie la décision et sa probabilité." },
    { url: '/batch', sel: '.section', title: 'Prédiction par lot', text: "Téléchargez le modèle de CSV, déposez un fichier de flux : chaque ligne est classée et comparée à la vérité si elle est fournie." },
    { url: '/pcap', sel: '.demo-row', title: 'Analyse PCAP', text: "Déposez une capture réseau, ou cliquez sur une démo : les flux sont extraits (47 features) puis classés un par un." },
    { url: '/clustering', sel: '.page-head', title: 'Non supervisé', text: "K-Means, PAM, AGNES, DIANA, DBSCAN, GMM et détection d'anomalies, évalués par silhouette, Davies-Bouldin et Rand Index." },
    { url: '/history', sel: '#kpis', title: 'Historique', text: "Les analyses et les prédictions enregistrées sont gardées dans une base SQLite locale : graphiques, filtres et export CSV." },
    { url: null, sel: '#chat-fab', title: "L'assistant", text: "Une question ? Cliquez sur cette bulle : l'assistant explique les pages, les features et les résultats.", last: true },
  ];
  const path = location.pathname.replace(/\/$/, '') || '/';
  const same = (u) => (u.replace(/\/$/, '') || '/') === path;

  let layer, box;
  function clear() { layer?.remove(); box?.remove(); document.querySelectorAll('.tour-target').forEach((e) => e.classList.remove('tour-target')); }
  function end() { clear(); localStorage.setItem(DONE, '1'); localStorage.removeItem(STEP); }

  function go(i) {
    if (i >= STEPS.length) { end(); return; }
    localStorage.setItem(STEP, String(i));
    const s = STEPS[i];
    if (s.url && !same(s.url)) { location.href = s.url; return; }
    show(i);
  }

  function show(i) {
    clear();
    const s = STEPS[i];
    const target = document.querySelector(s.sel) || document.querySelector('.page-head');
    layer = document.createElement('div');
    layer.className = 'tour-layer';
    document.body.appendChild(layer);
    if (target) { target.classList.add('tour-target'); target.scrollIntoView({ block: 'center', behavior: 'smooth' }); }
    box = document.createElement('div');
    box.className = 'tour-box';
    box.setAttribute('role', 'dialog');
    box.innerHTML = `<div class="tour-count">Étape ${i + 1} / ${STEPS.length}</div><h2>${s.title}</h2><p>${s.text}</p>
      <div class="tour-actions"><button class="btn small" data-a="skip">Quitter</button>
      ${i > 0 ? '<button class="btn small" data-a="prev">Précédent</button>' : ''}
      ${s.last ? '<button class="btn small" data-a="end">Terminer</button><button class="btn primary small" data-a="demo">Lancer la démo PCAP</button>'
               : '<button class="btn primary small" data-a="next">Suivant</button>'}</div>`;
    document.body.appendChild(box);
    place(target);
    box.querySelector('[data-a="skip"]').onclick = end;
    box.querySelector('[data-a="prev"]')?.addEventListener('click', () => go(i - 1));
    box.querySelector('[data-a="next"]')?.addEventListener('click', () => go(i + 1));
    box.querySelector('[data-a="end"]')?.addEventListener('click', end);
    box.querySelector('[data-a="demo"]')?.addEventListener('click', () => { end(); location.href = '/pcap?demo=demo_unsw_replay&profile=portable'; });
  }

  function place(target) {
    const w = Math.min(360, window.innerWidth - 24);
    box.style.width = w + 'px';
    if (!target) { box.style.left = `calc(50% - ${w / 2}px)`; box.style.top = '30%'; return; }
    setTimeout(() => {
      const r = target.getBoundingClientRect();
      const h = box.offsetHeight;
      let top = r.bottom + 12;
      if (top + h > window.innerHeight - 12) top = Math.max(12, r.top - h - 12);
      let left = Math.min(Math.max(12, r.left), window.innerWidth - w - 12);
      if (r.width < 120 && r.left > window.innerWidth / 2) left = Math.max(12, r.left - w - 12);
      box.style.top = top + 'px';
      box.style.left = left + 'px';
    }, 350);
  }

  function welcome() {
    clear();
    layer = document.createElement('div');
    layer.className = 'tour-layer';
    document.body.appendChild(layer);
    box = document.createElement('div');
    box.className = 'tour-box tour-welcome';
    box.innerHTML = `<h2>Bienvenue dans le NIDS UNSW-NB15</h2>
      <p>Cette application détecte les intrusions réseau : des fichiers de capture (PCAP) jusqu'à la décision « normal / attaque » et la catégorie d'attaque.</p>
      <p>Voulez-vous une visite guidée de 3 minutes ?</p>
      <div class="tour-actions"><button class="btn small" data-a="no">Plus tard</button><button class="btn primary small" data-a="yes">Commencer la visite</button></div>`;
    document.body.appendChild(box);
    box.style.left = 'calc(50% - 210px)'; box.style.top = '22%'; box.style.width = '420px';
    box.querySelector('[data-a="no"]').onclick = end;
    box.querySelector('[data-a="yes"]').onclick = () => go(0);
  }

  window.NIDSTour = { start: () => { localStorage.removeItem(DONE); go(0); }, end };
  document.addEventListener('DOMContentLoaded', () => {
    const cur = localStorage.getItem(STEP);
    if (cur !== null) {
      const i = +cur;
      const s = STEPS[i];
      if (s && (!s.url || same(s.url))) setTimeout(() => show(i), 400);   // laisse la page se dessiner
      else end();
    } else if (!localStorage.getItem(DONE) && !new URLSearchParams(location.search).has('notour')) {
      setTimeout(welcome, 500);   // ?notour : pas d'accueil (captures d'écran du rapport)
    }
    document.getElementById('tour-start')?.addEventListener('click', (e) => { e.preventDefault(); window.NIDSTour.start(); });
  });
})();
