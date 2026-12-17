/* Utilitaires communs : thème des graphiques, tableaux, formats, requêtes. */
const NIDS = (() => {
  // couleur du thème courant (clair ou sombre), ex. css('--surface')
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const LIGHT = document.documentElement.dataset.theme === 'light';
  // Palette catégorielle sombre validée (ordre fixe, jamais cyclée au-delà de 8)
  const SERIES = ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#0ca30c', '#9085e9', '#e66767'];
  const STATUS = { normal: '#0ca30c', attack: '#d03b3b', warning: '#fab219' };
  const SEQ = LIGHT ? [[0, '#ffffff'], [0.15, '#d9e8fb'], [0.4, '#9fc5f3'], [0.7, '#5a9beb'], [1, '#256abf']]
    : [[0, '#151a21'], [0.15, '#0d366b'], [0.4, '#184f95'], [0.7, '#256abf'], [1, '#3987e5']];
  const DIV = [[0, '#2a78d6'], [0.5, LIGHT ? '#f1f1ee' : '#383835'], [1, '#e34948']];
  const CATS = ['Normal', 'Generic', 'Exploits', 'Fuzzers', 'DoS', 'Reconnaissance', 'Analysis', 'Backdoor', 'Shellcode', 'Worms'];

  function layout(extra = {}) {
    const line = css('--axis'), axis = { gridcolor: css('--grid'), zerolinecolor: line, linecolor: line, tickcolor: line };
    const base = {
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: { family: 'system-ui, -apple-system, Segoe UI, sans-serif', size: 12, color: css('--text-2') },
      margin: { l: 56, r: 18, t: 18, b: 48 },
      colorway: SERIES,
      xaxis: { ...axis, automargin: true },
      yaxis: { ...axis, automargin: true },
      legend: { orientation: 'h', y: 1.1, x: 0, font: { size: 12 }, bgcolor: 'rgba(0,0,0,0)' },
      hoverlabel: { bgcolor: css('--surface-2'), bordercolor: css('--axis'), font: { color: css('--text'), size: 12 } },
      bargap: 0.25,
    };
    return deepMerge(base, extra);
  }
  function deepMerge(a, b) {
    const out = { ...a };
    for (const k in b) {
      if (b[k] && typeof b[k] === 'object' && !Array.isArray(b[k]) && a[k] && typeof a[k] === 'object') out[k] = deepMerge(a[k], b[k]);
      else out[k] = b[k];
    }
    return out;
  }
  const config = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'] };
  function plot(id, data, lay = {}) {
    const el = typeof id === 'string' ? document.getElementById(id) : id;
    if (!el) return;
    // étiquettes de valeur en bout de barre : jamais rognées par la zone de tracé
    data = data.map((t) => (t.type === 'bar' && t.textposition === 'outside' && t.cliponaxis === undefined) ? { ...t, cliponaxis: false } : t);
    Plotly.react(el, data, layout(lay), config);
  }

  // ------------------------------------------------------------ formats
  function fmt(x, d = 4) {
    if (x === null || x === undefined || x === '') return '—';
    if (typeof x !== 'number') return x;
    if (!isFinite(x)) return '∞';
    if (Number.isInteger(x) && Math.abs(x) < 1e15) return x.toLocaleString('fr-FR');
    const a = Math.abs(x);
    if (a !== 0 && (a < 1e-3 || a >= 1e7)) return x.toExponential(2);
    return x.toLocaleString('fr-FR', { maximumFractionDigits: d });
  }
  const pct = (x, d = 1) => (x === null || x === undefined) ? '—' : (100 * x).toLocaleString('fr-FR', { maximumFractionDigits: d }) + ' %';
  const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  // ------------------------------------------------------------ tableaux
  /* cols : [{key, label, fmt?: fn|'pct'|digits, num?: bool, html?: fn(row)}] */
  function table(el, rows, cols, opts = {}) {
    el = typeof el === 'string' ? document.getElementById(el) : el;
    if (!el) return;
    if (!rows || !rows.length) { el.innerHTML = '<div class="loading">Aucune donnée.</div>'; return; }
    cols = cols || Object.keys(rows[0]).map((k) => ({ key: k, label: k }));
    let sortKey = opts.sortKey || null, asc = opts.asc ?? false;
    const render = () => {
      let data = rows.slice();
      if (sortKey) {
        data.sort((a, b) => {
          const x = a[sortKey], y = b[sortKey];
          if (x === y) return 0;
          if (x === null || x === undefined) return 1;
          if (y === null || y === undefined) return -1;
          return (x > y ? 1 : -1) * (asc ? 1 : -1);
        });
      }
      if (opts.limit) data = data.slice(0, opts.limit);
      const head = cols.map((c) => `<th class="${c.num ? 'num' : ''}" data-k="${c.key}" scope="col" tabindex="0" aria-sort="${sortKey === c.key ? (asc ? 'ascending' : 'descending') : 'none'}">${esc(c.label ?? c.key)}${sortKey === c.key ? (asc ? ' ▲' : ' ▼') : ''}</th>`).join('');
      const body = data.map((r) => {
        const cls = opts.rowClass ? opts.rowClass(r) : '';
        const attrs = opts.rowAttr ? opts.rowAttr(r) : '';
        return `<tr class="${cls}" ${attrs}>` + cols.map((c) => {
          let val = r[c.key];
          let out;
          if (c.html) out = c.html(r);
          else if (c.fmt === 'pct') out = pct(val);
          else if (typeof c.fmt === 'function') out = c.fmt(val, r);
          else if (typeof val === 'number') out = fmt(val, c.fmt ?? 4);
          else out = esc(val ?? '—');
          return `<td class="${c.num || typeof val === 'number' ? 'num' : ''}">${out}</td>`;
        }).join('') + '</tr>';
      }).join('');
      el.innerHTML = `<div class="table-wrap" style="${opts.maxHeight ? 'max-height:' + opts.maxHeight : ''}"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
      const sortBy = (k) => { if (sortKey === k) asc = !asc; else { sortKey = k; asc = false; } render(); };
      el.querySelectorAll('th').forEach((th) => {
        th.addEventListener('click', () => sortBy(th.dataset.k));
        th.addEventListener('keydown', (e) => {
          if (e.key !== 'Enter' && e.key !== ' ') return;
          e.preventDefault(); const k = th.dataset.k; sortBy(k);
          el.querySelector(`th[data-k="${CSS.escape(k)}"]`)?.focus();
        });
      });
      if (opts.onRow) el.querySelectorAll('tbody tr').forEach((tr, i) => tr.addEventListener('click', () => opts.onRow(data[i])));
    };
    render();
  }

  async function get(url) {
    const r = await fetch(url);
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  }
  async function post(url, body) {
    const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  }
  function seg(el, onChange) {
    el = typeof el === 'string' ? document.getElementById(el) : el;
    el.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
      el.querySelectorAll('button').forEach((x) => x.classList.remove('on'));
      b.classList.add('on');
      onChange(b.dataset.v);
    }));
    return () => el.querySelector('button.on')?.dataset.v;
  }
  /* Bandeau : la capture ressemble-t-elle aux données d'entraînement ? */
  function driftBanner(d, profile) {
    if (!d || d.status === 'unavailable') return '';
    if (d.status === 'too_few') return `<p class="hint">Dérive non évaluée : ${d.n} flux, il en faut au moins ${d.min}.</p>`;
    const num = (x) => (x === null || x === undefined ? '—' : fmt(x, 3));
    const ttl = d.ttl_drift.length && profile === 'full'
      ? ` Les TTL (${d.ttl_drift.join(', ')}) diffèrent de ceux du banc de test : <b>préférez le profil portable</b>.` : '';
    const head = d.level === 'ok' ? `<b>Capture proche des données d'entraînement</b> (${d.n_drift} feature(s) sur ${d.n_features} en dérive).`
      : `<b>⚠ Capture ${d.level === 'high' ? 'très différente' : 'différente'} des données d'entraînement</b> : ${d.n_drift} features sur ${d.n_features} en dérive (PSI > 0,25). Les prédictions sont moins fiables.${ttl}`;
    return `<div class="callout ${d.level === 'ok' ? '' : 'warn'}">${head}
      <details><summary>Features les plus décalées</summary><div class="table-wrap" style="margin-top:8px"><table><thead><tr><th>Feature</th><th>PSI</th><th>KS</th><th>Médiane entraînement</th><th>Médiane capture</th></tr></thead><tbody>
      ${d.top.map((r) => `<tr><td class="mono">${esc(r.feature)}</td><td class="num">${num(r.psi)}</td><td class="num">${num(r.ks)}</td><td class="num">${num(r.median_train)}</td><td class="num">${num(r.median_capture)}</td></tr>`).join('')}
      </tbody></table></div><p class="hint">Une proportion d'attaques différente de celle de l'entraînement suffit aussi à créer une dérive.</p></details></div>`;
  }
  function showError(el, err) {
    el = typeof el === 'string' ? document.getElementById(el) : el;
    if (el) el.innerHTML = `<div class="err">⚠ ${esc(err.message || err)}</div>`;
  }
  function confusionHeatmap(id, matrix, labels, title = '') {
    const z = matrix.map((row) => { const s = row.reduce((a, b) => a + b, 0) || 1; return row.map((x) => x / s); });
    const text = matrix.map((row, i) => row.map((x, j) => `${x}<br>${(100 * z[i][j]).toFixed(1)} %`));
    plot(id, [{
      type: 'heatmap', z, x: labels, y: labels, text, texttemplate: '%{text}', textfont: { size: labels.length > 4 ? 10 : 13 },
      colorscale: SEQ, zmin: 0, zmax: 1, showscale: false, xgap: 2, ygap: 2,
      hovertemplate: 'Réel %{y} → prédit %{x}<br>%{text}<extra></extra>',
    }], { xaxis: { title: 'Classe prédite', side: 'bottom', gridcolor: 'rgba(0,0,0,0)' }, yaxis: { title: 'Classe réelle', autorange: 'reversed', gridcolor: 'rgba(0,0,0,0)' }, margin: { l: 110, b: 90, t: title ? 30 : 10 }, title: title ? { text: title, font: { size: 13 } } : undefined });
  }
  // nuage de points : SVG (marche partout) jusqu'à 3 000 points, WebGL au-delà
  const scatterType = (n) => (n > 3000 ? 'scattergl' : 'scatter');
  return { css, scatterType, driftBanner, SERIES, STATUS, SEQ, DIV, CATS, layout, plot, fmt, pct, esc, table, get, post, seg, showError, confusionHeatmap };
})();
