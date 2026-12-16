// Onglet Laboratoire : statistiques des parties enregistrées, duels entre bots,
// relecture des donnes avec l'avis du bot « Règles », avancement du projet.
// Utilise les fonctions communes définies dans app.js (cardHtml, SUITS, esc…).

"use strict";

(function () {
  const OUTCOME_LABELS = {
    reussi: "Contrat réussi", dedans: "Dedans", litige: "Litige", capot: "Capot", redistribution: "Redistribution",
    inachevee: "Inachevée",
  };
  let sub = "resume";
  let pollTimer = null;
  let bots = {};

  const pct = (x) => (x === null || x === undefined ? "—" : `${Math.round(100 * x)} %`);
  const num = (x, d = 1) => Number(x).toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });
  const humansOnly = () => ($("humans-only").checked ? 1 : 0);
  const content = () => $("labo-content");
  const date = (iso) => new Date(iso).toLocaleString("fr-FR", { dateStyle: "short", timeStyle: "short" });

  async function api(path, options) {
    const r = await fetch(path, options);
    if (!r.ok) {
      let msg = r.statusText;
      try { msg = (await r.json()).detail || msg; } catch (e) { /* réponse non JSON */ }
      throw new Error(msg);
    }
    return r.json();
  }

  /** Redessine la page `name` dans une seconde, tant qu'elle est affichée. Si le serveur ne
   * répond pas (PC sorti de veille, par exemple), on réessaie au lieu de s'arrêter. */
  function poll(render, name, delay = 1000) {
    pollTimer = setTimeout(async () => {
      if (sub !== name || currentView !== "labo") return;
      try {
        await render();
      } catch (e) {
        poll(render, name, 3000);
      }
    }, delay);
  }

  // Retour sur l'onglet (ou sortie de veille) : on remet à jour les pages qui suivent un calcul.
  document.addEventListener("visibilitychange", () => {
    if (document.hidden || currentView !== "labo") return;
    if (sub === "entrainement") pollTraining(true); // (sans redessiner les formulaires)
    else if (["duels", "classement"].includes(sub)) show(sub);
  });

  async function show(name) {
    sub = name;
    for (const b of document.querySelectorAll(".labo-nav .sub")) b.classList.toggle("active", b.dataset.sub === name);
    // Le filtre « parties avec des humains » ne concerne que ces pages.
    document.querySelector(".humans-only").hidden = !["joueurs", "donnes"].includes(name);
    clearTimeout(pollTimer);
    // Indicateur de chargement si la page met du temps à arriver.
    const loading = setTimeout(() => { content().innerHTML = `<p class="hint"><span class="spinner"></span> Chargement…</p>`; }, 250);
    try {
      if (name === "resume") await renderSummary();
      else if (name === "joueurs") await renderPlayers();
      else if (name === "classement") await renderArena();
      else if (name === "entrainement") await renderTraining();
      else if (name === "duels") await renderDuels();
      else if (name === "donnes") await renderDeals();
      else if (name === "avancement") await renderRoadmap();
    } catch (e) {
      content().innerHTML = `<p class="hint">${esc(e.message)}</p>`;
    } finally {
      clearTimeout(loading);
    }
  }

  // ---------------------------------------------------------------- résumé

  async function renderSummary() {
    const o = await api("/api/labo/overview");
    const best = o.elo[0];
    const bestPimc = o.vs_pimc[0];
    const signed = (v) => (v >= 0 ? "+" : "") + num(v, 1);
    const verdict = (m, mg) => (m - mg > 0 ? `<span class="verdict-good">meilleur</span>` : m + mg < 0 ? `<span class="verdict-bad">moins bon</span>` : `<span class="muted">pas de différence nette</span>`);
    content().innerHTML = `
      <h2>Où en sont les bots</h2>
      <div class="tiles">
        <div class="tile"><div class="v">${best ? esc(best.name) : "—"}</div><div class="l">${best ? `meilleur bot au classement · Elo ${num(best.elo, 0)} ± ${num(best.margin, 0)}` : "aucun tournoi pour l'instant"}</div></div>
        <div class="tile"><div class="v">${bestPimc ? signed(bestPimc.mean) : "—"}</div><div class="l">${bestPimc ? `meilleur écart contre le PIMC (${esc(bestPimc.name)}), points par donne` : "aucun duel contre le PIMC"}</div></div>
        <div class="tile"><div class="v">${o.models.length}</div><div class="l">réseaux entraînés (+ ${o.versions} versions gardées)</div></div>
        <div class="tile"><div class="v">${(o.data.decisions / 1e6).toLocaleString("fr-FR", { maximumFractionDigits: 1 })} M</div><div class="l">décisions d'imitation dans ${o.data.datasets} jeu(x) de données</div></div>
        ${o.games ? `<div class="tile"><div class="v">${o.games.human_matches}</div><div class="l">parties jouées avec des humains (${o.games.human_deals} donnes)</div></div>` : ""}
      </div>
      ${o.elo.length ? `<h2>Classement Elo actuel</h2>${whiskerChart(o.elo, { value: (r) => r.elo, margin: (r) => r.margin,
        fmt: (v) => num(v, 0), ref: 1500, refLabel: "Règles (1500)" })}` : ""}
      ${o.vs_pimc.length ? `<h2>Contre le PIMC</h2>
        <p class="explain">Dernier duel de chaque bot contre le PIMC (points gagnés par donne, au-dessus de 0 : meilleur que le PIMC).</p>
        <table class="data"><tr><th class="l">Bot</th><th>Écart</th><th>Donnes</th><th class="l">Conclusion</th><th class="l">Date</th></tr>
        ${o.vs_pimc.map((r) => `<tr><td class="l">${esc(r.name)}</td><td>${signed(r.mean)} ± ${num(r.margin, 1)}</td><td>${r.deals}</td>
          <td class="l">${verdict(r.mean, r.margin)}</td><td class="l">${date(r.date)}</td></tr>`).join("")}</table>` : ""}
      ${o.timeline.length ? `<h2>Derniers entraînements</h2>
        <ul class="timeline">${o.timeline.map((e) => `<li><span class="muted">${date(e.date)}</span> <b>${esc(e.what)}</b>
          ${e.detail ? `<span class="muted">· ${esc(e.detail)}</span>` : ""}</li>`).join("")}</ul>` : ""}
      ${o.duels.length ? `<h2>Derniers duels</h2>
        <table class="data"><tr><th class="l">Bot A</th><th class="l">Bot B</th><th>A − B par donne</th><th>Donnes</th><th class="l">Date</th></tr>
        ${o.duels.map((d) => `<tr><td class="l">${esc(d.name_a)}</td><td class="l">${esc(d.name_b)}</td>
          <td>${signed(d.mean_diff)} ± ${num(d.margin, 1)}</td><td>${d.deals}</td><td class="l">${date(d.created_at)}</td></tr>`).join("")}</table>` : ""}
      <h2>Réseaux</h2>
      <table class="data"><tr><th class="l">Réseau</th><th>Taille</th><th class="l">Mis à jour</th></tr>
        ${o.models.map((m) => `<tr><td class="l">${esc(m.label)}</td><td>${m.size_kb.toLocaleString("fr-FR")} Ko</td><td class="l">${esc(m.updated)}</td></tr>`).join("")}</table>`;
  }

  // ---------------------------------------------------------------- joueurs

  async function renderPlayers() {
    const rows = await api(`/api/labo/players?humains=${humansOnly()}`);
    const s = await api(`/api/labo/summary?humains=${humansOnly()}`);
    const all = humansOnly() ? await api("/api/labo/summary?humains=0") : s;
    content().innerHTML = `
      <h2>Statistiques par joueur</h2>
      <p class="explain"><b>${s.matches} partie(s), ${s.deals} donnes</b> prises en compte${humansOnly()
        ? ` (sur ${all.matches} partie(s) en tout : ${all.matches - s.matches} sans humain mise(s) de côté)` : ""}.
        Les duels et tournois entre bots ne sont pas comptés ici (voir « Duels » et « Classement »).</p>
      <p class="explain">Chaque humain (par son nom) et chaque type de bot. « Points de l'équipe » = points marqués en moyenne
        par son équipe sur une donne. Comparer des joueurs n'a de sens qu'avec assez de donnes (quelques centaines).</p>
      ${rows.length ? `<table class="data">
        <tr><th>Joueur</th><th>Donnes</th><th>Prend</th><th>Contrats réussis quand il prend</th><th>Dedans</th>
          <th>Capots (équipe)</th><th>Points de l'équipe par donne</th></tr>
        ${rows.map((r) => `<tr class="${r.human ? "human" : ""}">
          <td>${esc(r.name)}</td><td>${r.deals}</td><td>${pct(r.take_rate)}</td><td>${pct(r.made_rate)}</td>
          <td>${r.dedans}</td><td>${r.capots}</td><td>${num(r.avg_team_points)}</td></tr>`).join("")}
      </table>` : `<p class="hint">Aucune donne enregistrée pour l'instant : jouez une partie !</p>`}`;
  }

  // ---------------------------------------------------------------- classement (arène)

  /** Graphique « point + moustaches » : une ligne par bot, sa valeur et sa marge d'erreur. */
  function whiskerChart(rows, { value, margin, fmt, ref, refLabel }) {
    if (!rows.length) return "";
    let lo = Math.min(ref, ...rows.map((r) => value(r) - margin(r)));
    let hi = Math.max(ref, ...rows.map((r) => value(r) + margin(r)));
    const pad = (hi - lo) * 0.06 || 1;
    lo -= pad; hi += pad;
    const x = (v) => (100 * (v - lo)) / (hi - lo);
    return `<div class="whisker-chart">
      ${rows.map((r) => {
        const v = value(r), m = margin(r);
        return `<div class="w-row" title="${esc(r.name)} : ${fmt(v)} ± ${fmt(m, true)}">
          <span class="w-name">${esc(r.name)}</span>
          <div class="w-track">
            <div class="w-ref" style="left:${x(ref)}%"></div>
            <div class="w-whisker" style="left:${x(v - m)}%;width:${x(v + m) - x(v - m)}%"></div>
            <div class="w-dot" style="left:${x(v)}%"></div>
          </div>
          <span class="w-val">${fmt(v)} <small>± ${fmt(m, true)}</small></span>
        </div>`;
      }).join("")}
      <div class="w-row w-axis"><span></span><div class="w-track"><span class="w-ref-label" style="left:${x(ref)}%">${esc(refLabel)}</span></div><span></span></div>
    </div>`;
  }

  // Bots cochés pour le tournoi : gardés quand la page se redessine (pendant un tournoi, toutes les
  // secondes) et d'une visite à l'autre (mémoire du navigateur, si elle est disponible).
  const arenaOpts = { selected: null };
  function loadArenaSelection(bots) {
    if (arenaOpts.selected) return;
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem("belota-arena-bots") || "null"); } catch (e) { saved = null; }
    const keys = new Set(bots.map((b) => b.key));
    arenaOpts.selected = new Set(Array.isArray(saved) ? saved.filter((k) => keys.has(k)) : bots.filter((b) => b.default).map((b) => b.key));
  }
  function saveArenaSelection() {
    try { localStorage.setItem("belota-arena-bots", JSON.stringify([...arenaOpts.selected])); } catch (e) { /* pas de mémoire */ }
  }

  async function renderArena() {
    const a = await api("/api/labo/arena");
    const run = a.running;
    loadArenaSelection(a.bots);
    const groups = [];
    for (const b of a.bots) {
      let g = groups.find((x) => x.name === b.group);
      if (!g) groups.push((g = { name: b.group, bots: [] }));
      g.bots.push(b);
    }
    const nSel = () => [...arenaOpts.selected].filter((k) => a.bots.some((b) => b.key === k)).length;
    const pairsText = () => { const n = nSel(); return `${n} bot(s) choisi(s) · ${(n * (n - 1)) / 2} paires au plus`; };
    const prevDeals = $("arena-deals") ? $("arena-deals").value : "200";
    const signed = (v, abs) => (abs ? num(v, 0) : (v >= 0 ? "+" : "") + num(v, 1));
    content().innerHTML = `
      <h2>Classement Elo des bots</h2>
      <p class="explain">Chaque paire de bots joue un duel en donnes dupliquées. Une donne dupliquée est gagnée par le bot qui y marque le
        plus de points ; le score Elo résume toutes ces victoires. Repère : <b>${esc(a.anchor)} = 1500</b>. 200 points d'écart ≈ le plus fort
        gagne 76 % des donnes. Plus l'objectif de donnes par paire est grand, plus la marge d'erreur (les traits) est petite.</p>
      <p class="explain">Un tournoi ne joue que <b>ce qui manque</b> : pour chaque paire de bots cochés, les donnes qui manquent pour atteindre
        l'objectif. Ajouter un bot ne fait donc jouer que ses duels. Quand un réseau est réentraîné, les anciens résultats des bots qui
        l'utilisent sont ignorés tout seuls${a.stale ? ` (${a.stale} résultat(s) périmé(s) ignoré(s) actuellement)` : ""}.</p>
      <div class="arena-bots">
        ${groups.map((g) => `<div class="arena-group"><div class="muted" style="font-size:12.5px">${esc(g.name)}</div>
          ${g.bots.map((b) => `<label title="${b.deals ? `${b.deals.toLocaleString("fr-FR")} donnes valables` : "aucun résultat valable"}">
            <input type="checkbox" data-arena-bot="${esc(b.key)}" ${arenaOpts.selected.has(b.key) ? "checked" : ""} ${run ? "disabled" : ""}>
            ${esc(b.label)}${b.deals ? "" : ` <span class="muted">· nouveau</span>`}</label>`).join("")}</div>`).join("")}
      </div>
      <div class="duel-form">
        Objectif :
        <select id="arena-deals">${[50, 100, 200, 500, 1000, 2000].map((n) => `<option ${String(n) === prevDeals ? "selected" : ""}>${n}</option>`).join("")}</select>
        donnes par paire
        <span class="muted" id="arena-count" style="font-size:12.5px">${pairsText()}</span>
        <button class="primary" id="arena-go" ${run ? "disabled" : ""}>Lancer</button>
        <button class="ghost" id="arena-clear" ${run ? "disabled" : ""}>Effacer les résultats</button>
        <span class="muted" style="font-size:12.5px">${a.info.runs} tournoi(s) enregistré(s)</span>
      </div>
      ${!run && a.paused ? `<div class="duel-progress">Tournoi en pause (objectif ${a.paused.deals} donnes par paire,
        ${a.paused.bots.length} bots) : les morceaux déjà joués sont enregistrés.
        <button class="primary small" id="arena-resume">Reprendre</button><button class="ghost small" id="arena-discard">Abandonner</button></div>` : ""}
      ${run ? `<div class="duel-progress">Tournoi en cours${run.with_slow ? " (avec PIMC)" : ""} : ${run.done} / ${run.total || "…"} morceaux de duels
        ${run.deals_total ? `· ${run.deals_done.toLocaleString("fr-FR")} / ${run.deals_total.toLocaleString("fr-FR")} donnes
          · écoulé ${fmtDuration(run.elapsed)}${run.done ? ` · ≈ ${fmtDuration(run.elapsed / run.done)} par morceau` : ""}
          · ${run.eta == null ? "temps restant : calcul…" : `reste ≈ ${fmtDuration(run.eta)}`}` : ""}
        ${run.cancelling || run.pausing ? `<span class="muted">· ${run.pausing ? "mise en pause" : "annulation"}…</span>`
          : `<button class="ghost small" id="arena-pause">Mettre en pause</button><button class="ghost small" id="arena-cancel">Annuler</button>`}
        <div class="track"><div class="fill" style="width:${run.deals_total ? (100 * run.deals_done) / run.deals_total : run.total ? (100 * run.done) / run.total : 0}%"></div></div></div>` : ""}
      ${a.elo.length ? `<h2>Bot contre bot</h2>${whiskerChart(a.elo, {
        value: (r) => r.elo, margin: (r) => r.margin, fmt: (v) => num(v, 0), ref: 1500, refLabel: `${a.anchor} (1500)`,
      })}` : `<p class="hint">Aucun tournoi pour l'instant : cochez des bots et lancez-en un.</p>`}
      ${a.partner.length ? `<h2>Avec un partenaire humain moyen</h2>
        <p class="explain">Chaque bot joue avec un partenaire « ${esc(a.reference)} » contre deux « ${esc(a.reference)} ». Valeur = points gagnés
          par donne par rapport à cette équipe. C'est la mesure qui compte pour jouer avec des humains : un bot fort mais « incompris » de son
          partenaire y perd des points.</p>
        ${whiskerChart(a.partner, { value: (r) => r.mean_diff, margin: (r) => r.margin, fmt: signed, ref: 0, refLabel: "0" })}` : ""}`;
    for (const el of document.querySelectorAll("[data-arena-bot]")) {
      el.onchange = () => {
        if (el.checked) arenaOpts.selected.add(el.dataset.arenaBot); else arenaOpts.selected.delete(el.dataset.arenaBot);
        saveArenaSelection();
        $("arena-count").textContent = pairsText();
      };
    }
    const arenaPost = async (path, body) => {
      try {
        await api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
      } catch (e) { toast(e.message); }
      renderArena();
    };
    if ($("arena-cancel")) $("arena-cancel").onclick = () => arenaPost("/api/labo/arena/cancel", { pause: false });
    if ($("arena-pause")) $("arena-pause").onclick = () => arenaPost("/api/labo/arena/cancel", { pause: true });
    if ($("arena-resume")) $("arena-resume").onclick = () => arenaPost("/api/labo/arena/resume");
    if ($("arena-discard")) $("arena-discard").onclick = () => arenaPost("/api/labo/arena/cancel", { pause: false });
    $("arena-go").onclick = async () => {
      try {
        await api("/api/labo/arena", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ deals: parseInt($("arena-deals").value, 10), bots: [...arenaOpts.selected] }) });
        renderArena();
      } catch (e) { toast(e.message); }
    };
    $("arena-clear").onclick = async () => {
      if (!window.confirm("Effacer tous les résultats de l'arène ? (À faire quand un bot a été modifié.)")) return;
      try { await api("/api/labo/arena/clear", { method: "POST" }); renderArena(); } catch (e) { toast(e.message); }
    };
    if (run) poll(renderArena, "classement");
  }

  // ---------------------------------------------------------------- entraînement

  /** Graphique en lignes simple (SVG) : plusieurs séries sur un même axe des x. */
  function lineChart(series, { xLabel, yFmt, zero }) {
    const pts = series.flatMap((s) => s.points);
    if (!pts.length) return "";
    const W = 760, H = 260, L = 52, R = 200, T = 14, B = 34;
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    let x0 = Math.min(...xs), x1 = Math.max(...xs);
    let y0 = Math.min(...ys, zero ? 0 : Infinity), y1 = Math.max(...ys, zero ? 0 : -Infinity);
    if (x0 === x1) x1 = x0 + 1;
    const pad = (y1 - y0) * 0.08 || 1; y0 -= pad; y1 += pad;
    const X = (x) => L + ((x - x0) / (x1 - x0)) * (W - L - R);
    const Y = (y) => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => y0 + f * (y1 - y0));
    let svg = `<svg viewBox="0 0 ${W} ${H}" class="line-chart" role="img">`;
    for (const t of ticks) {
      svg += `<line x1="${L}" x2="${W - R}" y1="${Y(t)}" y2="${Y(t)}" class="grid"/>
        <text x="${L - 6}" y="${Y(t) + 4}" class="tick" text-anchor="end">${yFmt(t)}</text>`;
    }
    if (zero && y0 < 0 && y1 > 0) svg += `<line x1="${L}" x2="${W - R}" y1="${Y(0)}" y2="${Y(0)}" class="zero"/>`;
    svg += `<text x="${(L + W - R) / 2}" y="${H - 6}" class="tick" text-anchor="middle">${esc(xLabel)}</text>
      <text x="${L}" y="${H - 6}" class="tick">${x0}</text><text x="${W - R}" y="${H - 6}" class="tick" text-anchor="end">${x1}</text>`;
    // Étiquettes en bout de ligne, écartées si elles se chevauchent.
    const labels = series.filter((s) => s.points.length).map((s) => {
      const last = s.points[s.points.length - 1];
      return { s, x: X(last[0]) + 8, y: Y(last[1]) + 4, text: `${s.name} ${yFmt(last[1])}` };
    }).sort((a, b) => a.y - b.y);
    for (let i = 1; i < labels.length; i++) labels[i].y = Math.max(labels[i].y, labels[i - 1].y + 15);
    series.forEach((s) => {
      if (!s.points.length) return;
      const d = s.points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
      svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2"/>`;
      for (const p of s.points) svg += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="${s.points.length > 40 ? 0 : 4}" fill="${s.color}"><title>${esc(s.name)} : ${yFmt(p[1])} (${p[0]})</title></circle>`;
    });
    for (const l of labels) svg += `<text x="${l.x}" y="${l.y}" class="label">${esc(l.text)}</text>`;
    return svg + "</svg>";
  }

  // ---------------------------------------------------------------- entraînement (pilotage)

  const fmtDuration = (s) => {
    if (s === null || s === undefined || !isFinite(s)) return "—";
    s = Math.max(0, Math.round(s));
    if (s < 60) return `${s} s`;
    if (s < 3600) return `${Math.round(s / 60)} min`;
    const h = Math.floor(s / 3600), m = Math.round((s % 3600) / 60);
    return `${h} h ${String(m).padStart(2, "0")}`;
  };
  const STATE_TEXT = { running: "en cours", done: "terminée", stopped: "arrêtée", error: "erreur" };
  let trainData = null;
  let lastJobState = null;
  const estimateTimers = {};

  /** Cases à cocher des jeux de données : pour l'imitation (décisions du PIMC) ou la croyance (vraies mains). */
  function datasetChecks(kind) {
    const list = (trainData ? trainData.datasets : []).filter((d) => (kind === "train" ? d.decisions : d.situations));
    if (!list.length) return kind === "train" ? `<small>Aucun : lancer d'abord l'étape 1.</small>` : `<small>Aucun pour l'instant (la génération ci-dessus en crée un).</small>`;
    return list.map((d) => `<label><input type="checkbox" value="${esc(d.name)}" ${kind === "train" || d.name === "croyance" ? "checked" : ""}> ${esc(d.name)}
      <small>(${(kind === "train" ? d.decisions : d.situations).toLocaleString("fr-FR")} ${kind === "train" ? "décisions" : "situations"})</small></label>`).join("");
  }

  /** Explications détaillées, affichées dans la bulle « i » à côté de chaque réglage. */
  const TIPS = {
    "dg-deals": `Nombre de donnes complètes que le bot PIMC va jouer. Chaque fois qu'un bot PIMC doit choisir (et qu'il a plus d'un choix
      possible), on enregistre la situation et son choix : environ 11 décisions par donne. 20 000 donnes ≈ 220 000 exemples pour l'imitation.
      Plus d'exemples = le réseau imite mieux et se trompe moins dans les situations rares. Au-delà de ~50 000 donnes, le gain devient
      faible : mieux vaut alors passer au renforcement. La durée est proportionnelle à ce nombre.`,
    "dg-workers": `Nombre de programmes qui jouent des donnes en même temps, chacun sur un fil du processeur. Plus il y en a, plus c'est
      rapide, mais le PC devient moins réactif pour autre chose. Les premiers fils occupent les cœurs P (rapides), puis les cœurs E (deux
      fois plus lents), puis les seconds fils des cœurs P (+20 % seulement chacun) : doubler le nombre de fils ne double donc pas la
      vitesse. La génération n'utilise pas la carte graphique.`,
    "dg-worlds": `À chaque décision, le bot PIMC imagine plusieurs répartitions possibles des cartes cachées (des « mondes »), joue chacune
      à cartes visibles et choisit le coup qui marche le mieux en moyenne. Plus de mondes = moins de hasard dans ses choix, donc un
      meilleur professeur, mais la durée augmente presque proportionnellement. 24 est un bon compromis ; 64 est le réglage de jeu du bot
      PIMC (plus fort, ~2,5 fois plus lent).`,
    "dg-teacher": `Le bot qui joue et dont on enregistre les décisions. « PIMC » : le professeur d'origine. « Bot hybride »
      (phase 6) : le meilleur réseau actuel (renforcement, sinon imitation) guidé par une recherche, avec le réseau de croyance
      s'il existe. C'est l'« itération experte » : le réseau apprend à imiter une version de lui-même qui réfléchit, puis on
      recommence avec le nouveau réseau. Pour ce professeur, les « mondes » sont ceux de la recherche hybride.`,
    "dg-dataset": `Nom du dossier où sont enregistrées les données (data/neural/<nom>). Avec un nom qui existe déjà, les nouvelles donnes
      s'ajoutent aux anciennes (rien n'est effacé). Un nouveau nom crée un jeu séparé, utile pour comparer par exemple des données à 24 et
      à 64 mondes. Lettres, chiffres, - et _ uniquement.`,
    "tr-datasets": `Les jeux de données sur lesquels le réseau apprend. Cocher plusieurs jeux les utilise tous ensemble.`,
    "tr-epochs": `Une époque = le réseau voit une fois chaque exemple. Trop peu d'époques : il n'a pas fini d'apprendre. Trop : il
      « apprend par cœur » les exemples au lieu de comprendre (on le voit quand la précision sur les exemples de contrôle stagne ou baisse
      dans la courbe). 10 à 20 convient en général ; avec peu de données, en mettre moins.`,
    "tr-batch": `Le réseau ne s'ajuste pas après chaque exemple mais après un lot d'exemples (il fait la moyenne des corrections).
      Grand lot = plus rapide sur carte graphique, corrections plus régulières ; petit lot = plus lent mais parfois un peu meilleur.
      1024 convient bien ; si on le multiplie par 2, on peut aussi augmenter un peu la vitesse d'apprentissage.`,
    "tr-lr": `De combien le réseau corrige ses poids à chaque lot. Trop haut : il « saute » d'une solution à l'autre et la précision fait
      le yoyo ou n'augmente pas. Trop bas : il apprend très lentement. 0,001 est la valeur classique pour cette méthode (Adam).
      Elle diminue toute seule jusqu'à la fin de l'entraînement.`,
    "tr-hidden": `Nombre de neurones dans les grandes couches du réseau. Plus grand = le réseau peut retenir des règles plus fines, mais
      il lui faut plus de données pour en profiter, et il joue un peu plus lentement. 512 suffit pour ~200 000 décisions ; essayer 1024 avec
      beaucoup plus de données. Attention : un réseau d'une autre taille ne peut pas reprendre l'entraînement d'un réseau existant.`,
    "tr-device": `Où se font les calculs. « Automatique » prend la carte graphique si PyTorch la détecte (beaucoup plus rapide), sinon le
      processeur. Forcer « processeur » laisse la carte graphique libre, par exemple pour jouer en même temps.`,
    "tr-name": `Nom du fichier du réseau produit (models/<nom>.pt). Garder « reseau » remplace le réseau d'imitation actuel, celui qui
      apparaît comme bot « Réseau (imitation) » dans les parties et l'arène. Un autre nom, par exemple « essai_1024 », crée un réseau à
      part, qui apparaît comme un nouveau bot « Réseau « essai_1024 » » sans toucher aux autres. Dans tous les cas, une copie datée est
      gardée dans models/versions.`,
    "sp-start": `Le réseau qui sert de point de départ. En général : le réseau d'imitation pour un premier renforcement, puis le
      réseau de renforcement pour continuer un entraînement déjà commencé. « Nouveau réseau » part de zéro (déconseillé : très long).`,
    "sp-iterations": `Une itération = le réseau joue un paquet de donnes, puis s'ajuste d'après ce qui a marché ou non. Le progrès est
      rapide au début puis ralentit ; suivre la courbe d'évaluation pour savoir quand ça ne progresse plus. On peut toujours continuer
      plus tard en repartant du réseau obtenu.`,
    "sp-deals": `Donnes jouées avant chaque ajustement. Plus = ajustements plus fiables (moins influencés par la chance des cartes) mais
      moins fréquents. 512 est un bon équilibre.`,
    "sp-workers": `Nombre de processus qui jouent les donnes en même temps. Le réseau s'ajuste ensuite dans le processus
      principal (sur la carte graphique si elle est là). Chaque processus prend environ 100 Mo de mémoire. Comme pour la
      génération, les premiers fils (cœurs P) rapportent le plus. 1 = tout dans un seul processus (plus lent).`,
    "bl-generate": `Des faux humains jouent ce nombre de donnes, et chaque situation du jeu de la carte est enregistrée
      avec les vraies mains (environ 25 situations par donne). C'est très rapide (pas de PIMC). Les nouvelles donnes s'ajoutent
      au jeu de données « croyance ». 20 000 donnes ≈ 500 000 situations ; au-delà de ~100 000 donnes, le gain devient faible.`,
    "bl-datasets": `Jeux de données qui contiennent les vraies mains : « croyance » (faux humains, ci-dessus) et ceux générés à
      l'étape 1 depuis la phase 6 (parties du PIMC). Les mélanger apprend au réseau à deviner contre des styles de jeu variés.`,
    "bn-rounds": `Un tour = 300 000 donnes jouées (rapide : le réseau seul joue la carte) où chaque enchère est notée
      par le résultat réel de la donne, puis un réseau apprend combien rapporte chaque enchère. À partir du 2e tour, les
      donnes suivent la prise apprise au lieu des règles. Le nouveau réseau n'est adopté que s'il bat nettement l'ancien.`,
    "bn-deals": `Donnes jouées à chaque tour (environ 3,4 enchères notées par donne). Une donne prend environ 1 ms.`,
    "bn-play": `Qui joue la carte pendant les donnes. « Réseau seul » : très rapide (300 000 donnes en une minute). « Bot hybride » :
      bien plus juste, environ 200 fois plus lent (environ 100 000 donnes par heure avec 8 mondes) ; il crée un réseau de prise à part
      et le bot « Hybride (prise apprise sur hybride) », à comparer par un duel.`,
    "bn-partner": `« Un faux humain » : dans chaque donne, chaque équipe = un bot + un faux humain (surtout des joueurs moyens). Le bot
      apprend ce que rapporte une prise quand son partenaire est un humain. Crée le bot « Hybride (prise apprise, partenaire humain) »,
      utilisé automatiquement à une table quand le partenaire du bot est un humain. « Trois faux humains » : le bot est seul avec trois
      faux humains (partenaire et adversaires), comme dans le Conseiller. Crée « Hybride (prise apprise face aux humains) » (essai, pas
      utilisé automatiquement : les faux humains défendent moins bien que de vrais joueurs, il apprend donc à prendre encore plus).`,
    "bn-rules": `Règles des donnes jouées et comptées. « belote.com » : les annonces ne comptent pas pour savoir si le contrat
      est rempli (comme sur belote.com). Donne un réseau de prise à part (prise_belotecom), utilisé automatiquement pour
      analyser les parties de belote.com (bot « Hybride (prise apprise, règles belote.com) »).`,
    "bn-worlds": `Mondes du bot hybride quand c'est lui qui joue la carte. Moins = plus rapide.`,
    "bn-duel": `Donnes de chaque duel de sélection (prise apprise contre règles, et contre la prise actuelle).`,
    "it-rounds": `Un tour = le bot hybride (meilleur réseau + recherche) joue des donnes, un nouveau réseau apprend à l'imiter
      puis progresse par renforcement, et il remplace l'ancien seulement s'il le bat en duel. Le tour suivant part du
      meilleur réseau : le professeur s'améliore avec l'élève. Chaque tour dure plusieurs heures.`,
    "it-size": `Un réseau plus large peut mieux imiter le bot hybride, mais il est plus lent à calculer : 768 ≈ 3 fois, 1024 ≈ 4 fois
      (le bot hybride et la génération ralentissent d'autant). Un réseau neuf repart de zéro : il lui faut beaucoup de données
      (au moins 100 000 donnes par tour).`,
    "it-deals": `Donnes jouées par le bot hybride à chaque tour (environ 12 décisions par donne). C'est l'étape la plus longue.`,
    "it-worlds": `Mondes imaginés par la recherche à chaque décision du professeur. Plus = professeur plus fort mais plus lent.`,
    "it-iterations": `Itérations de renforcement après l'imitation, comme à l'étape 3. 0 conseillé : mesuré, le renforcement
      fait perdre environ 7 points par donne au réseau qui vient d'imiter le bot hybride.`,
    "it-inputs": `Entrées dérivées : 46 nombres de plus donnés au réseau (mes cartes maîtresses, cartes restantes par couleur,
      qui gagne le pli en cours). Le réseau actuel est élargi (il garde tout ce qu'il sait) puis apprend à s'en servir ;
      le duel de sélection dit si le bot hybride y gagne. Une fois adopté, le réseau les garde.`,
    "it-duel": `Donnes du duel « nouveau réseau contre réseau actuel ». Le nouveau n'est adopté que s'il gagne nettement.`,
    "it-selection": `Réseaux seuls : rapide (quelques secondes), mais mesuré le 13/12 : un réseau plus fort seul (+5,9) ne rendait
      pas le bot hybride plus fort (−2,0 ± 2,0). Bots hybrides : chaque réseau joue dans le bot hybride, comme en vrai (environ 5 minutes pour 4 000 donnes sur 15 cœurs).`,
    "bl-epochs": `Passages sur toutes les données. La bonne réponse plafonne vite (vers 10 époques) : au-delà, peu de gain.`,
    "bl-hidden": `Neurones par couche cachée (2 couches). 256 suffit pour ~500 000 situations.`,
    "sp-snapshots": `Chaque adversaire du réseau est soit une ancienne version de lui-même (enregistrée régulièrement
      pendant l'entraînement), soit un faux humain. Les anciennes versions le poussent à progresser contre un jeu qui
      ressemble au sien et l'empêchent d'oublier ce qu'il savait. 0 = jamais ; 1 = toujours (déconseillé : il ne
      rencontrerait plus de jeu « humain »). S'il n'y a pas encore d'ancienne version, un faux humain est utilisé.`,
    "sp-strong": `Quand l'adversaire est un faux humain : probabilité que ce soit un des plus forts (« Règles » ou « Bon
      joueur ») plutôt qu'un profil tiré au hasard parmi tous (dont Débutant, Distrait…). Contre des adversaires faibles,
      le réseau apprend vite à les battre puis n'a plus grand-chose à apprendre : plus d'adversaires forts le poussent
      à mieux jouer. 0 = tirage parmi tous les profils (comportement d'origine) ; 0,7 = 70 % de forts.`,
    "sp-human": `Part des donnes où le partenaire du réseau est un faux humain (profils Règles, Bon, Moyen, Débutant…) au lieu d'une copie
      de lui-même. C'est ce qui lui apprend à jouer avec un partenaire imparfait, comme en ligne. 0 = toujours avec lui-même ;
      1 = toujours avec un faux humain.`,
    "sp-lr": `Comme pour l'imitation, mais en plus prudent : en renforcement, des ajustements trop forts peuvent faire « oublier » ce que le
      réseau savait. Si le gain s'effondre brusquement dans les courbes, diviser par 2 ou 3.`,
    "sp-entropy": `Encourage le réseau à garder un peu d'hésitation pour continuer à essayer d'autres coups. Trop bas : il se fige vite
      sur ses habitudes, même mauvaises. Trop haut : il joue de façon trop aléatoire et progresse mal. 0,01 est classique.`,
    "sp-eval-every": `Toutes les N itérations, le réseau est enregistré et évalué en donnes dupliquées (contre Règles, et avec un partenaire
      moyen). Ce sont les points de la courbe. Plus souvent = courbe plus détaillée mais entraînement plus long.`,
    "sp-eval-deals": `Nombre de donnes de chaque évaluation (chacune jouée dans les deux sens). Avec 200, la marge d'erreur est d'environ
      ± 5 points par donne ; avec 800, environ ± 2,5. Pour comparer finement deux réseaux, préférer l'arène.`,
    "sp-name": `Nom du fichier du réseau produit (models/<nom>.pt). Garder « reseau_rl » remplace le réseau de renforcement actuel (bot
      « Réseau (renforcement) »). Un autre nom crée un réseau à part, avec son propre bot. Une copie datée est toujours gardée dans
      models/versions.`,
  };

  /** Champ de formulaire avec étiquette, aide courte et bulle d'explication. */
  function field(id, label, input, help) {
    const tip = TIPS[id] ? `<span class="tip" tabindex="0" aria-label="Explication">i<span class="tip-text">${esc(TIPS[id].replace(/\s+/g, " "))}</span></span>` : "";
    return `<div class="tf"><span>${label}${tip}</span>${input}${help ? `<small>${esc(help)}</small>` : ""}</div>`;
  }
  const numInput = (id, value, min, max, step) =>
    `<input type="number" id="${id}" value="${value}" min="${min}" max="${max}" step="${step || 1}">`;

  async function renderTraining() {
    trainData = await api("/api/labo/neural");
    const t = trainData;
    const cpu = t.cpu_count;
    const hasRl = t.models.some((m) => m.stem === "reseau_rl");
    const startOptions = [
      ...t.models.filter((m) => !m.belief).map((m) => `<option value="${esc(m.stem)}" ${m.stem === (hasRl ? "reseau_rl" : "reseau") ? "selected" : ""}>${esc(m.label)}</option>`),
      ...t.versions.slice(0, 30).map((m) => `<option value="${esc(m.stem)}">${esc(m.label)}</option>`),
      `<option value="(nouveau)">Nouveau réseau (vide)</option>`,
    ].join("");
    const hw = `Processeur : <b>${esc(t.cpu)}</b> · ` + (t.torch
      ? `${t.cuda ? `carte graphique : <b>${esc(t.gpu)}</b>` : "<b>aucune carte graphique détectée</b> (calcul sur le processeur)"} · PyTorch ${esc(t.torch_version || "")}`
      : `<b>PyTorch n'est pas installé</b> : seule la génération des données est possible (voir le guide).`);
    const coresHelp = `Maximum sur ce PC : ${cpu}${t.cpu_known ? ` (${t.p_cores} cœurs P + ${t.e_cores} cœurs E)` : ""}. Conseillé : ${Math.max(1, cpu - 1)} si le PC ne sert à rien d'autre, ${Math.max(1, cpu - 4)} pour naviguer à côté, ${Math.max(1, Math.floor(cpu / 2))} pour jouer à un jeu en même temps.`;

    content().innerHTML = `
      <h2>Entraîner les réseaux de neurones</h2>
      <p class="explain">${hw}</p>
      ${t.engine_debug ? `<p class="warn-debug">⚠ Le moteur est compilé en mode débogage (sans <code>--release</code>) : tout est environ
        30 fois plus lent. Arrêter le serveur, lancer <code>maturin develop --release</code>, puis relancer.</p>` : ""}
      <div class="calib" id="calib-line"></div>
      <div id="job-panel"></div>
      <div class="train-steps">
        <div class="train-card">
          <h3>1. Générer des données</h3>
          <p class="explain">Le bot PIMC joue et on enregistre ses décisions : c'est la matière de l'imitation. Le plus long : utilise plusieurs cœurs.</p>
          ${field("dg-deals", "Nombre de donnes", numInput("dg-deals", 20000, 10, 2000000, 1000), "Plus il y en a, mieux le réseau imite (rendement décroissant après ~50 000).")}
          ${field("dg-workers", "Cœurs utilisés", numInput("dg-workers", Math.max(1, cpu - 1), 1, cpu), coresHelp)}
          ${field("dg-teacher", "Professeur", `<select id="dg-teacher"><option value="pimc">PIMC</option>
            <option value="hybride" ${t.models.some((m) => !m.belief) ? "" : "disabled"}>Bot hybride (meilleur réseau + recherche)</option></select>`,
            "Le bot dont le réseau va copier les décisions.")}
          ${field("dg-worlds", "Mondes du PIMC", numInput("dg-worlds", 24, 2, 256), "Qualité du professeur : plus = meilleur mais plus lent.")}
          ${field("dg-dataset", "Nom du jeu de données", `<input id="dg-dataset" value="imitation" maxlength="40">`, "Un même nom ajoute les nouvelles donnes aux anciennes.")}
          <div class="est" id="est-datagen"></div>
          <button class="primary" data-start="datagen">Lancer la génération</button>
        </div>
        <div class="train-card">
          <h3>2. Imitation</h3>
          <p class="explain">Le réseau apprend à reproduire les choix du PIMC. Utilise la carte graphique si elle est disponible.</p>
          <div class="tf"><span>Jeux de données<span class="tip" tabindex="0">i<span class="tip-text">${esc(TIPS["tr-datasets"])}</span></span></span><div id="tr-datasets" class="checks">${datasetChecks("train")}</div></div>
          ${field("tr-epochs", "Époques", numInput("tr-epochs", 15, 1, 500), "Nombre de passages sur toutes les données.")}
          ${field("tr-batch", "Taille des lots", numInput("tr-batch", 1024, 64, 16384, 64), "Décisions traitées ensemble à chaque pas.")}
          ${field("tr-lr", "Vitesse d'apprentissage", numInput("tr-lr", 0.001, 0.00001, 0.1, 0.0001), "Trop haute : instable ; trop basse : lent.")}
          ${field("tr-hidden", "Taille du réseau", numInput("tr-hidden", 512, 64, 4096, 64), "Neurones par couche. Plus grand = plus de capacité, plus lent.")}
          ${field("tr-device", "Appareil", `<select id="tr-device"><option value="auto">automatique</option><option value="cuda">carte graphique</option><option value="cpu">processeur</option></select>`, "")}
          ${field("tr-name", "Nom du réseau produit", `<input id="tr-name" value="reseau" maxlength="40">`, "« reseau » remplace le réseau d'imitation actuel ; un autre nom crée un réseau (et un bot) à part.")}
          <div class="est" id="est-train"></div>
          <button class="primary" data-start="train" ${t.torch ? "" : "disabled"}>Lancer l'imitation</button>
        </div>
        <div class="train-card">
          <h3>3. Renforcement</h3>
          <p class="explain">Le réseau progresse en jouant, avec et contre des faux humains et ses anciennes versions.</p>
          ${field("sp-start", "Réseau de départ", `<select id="sp-start">${startOptions}</select>`, "Choisir le dernier réseau de renforcement pour continuer un entraînement.")}
          ${field("sp-iterations", "Itérations", numInput("sp-iterations", 300, 1, 100000, 10), "Chaque itération = jouer un paquet de donnes puis s'ajuster.")}
          ${field("sp-deals", "Donnes par itération", numInput("sp-deals", 512, 32, 8192, 32), "")}
          ${field("sp-workers", "Cœurs utilisés", numInput("sp-workers", Math.max(1, cpu - 1), 1, cpu), coresHelp)}
          ${field("sp-snapshots", "Part d'adversaires « anciennes versions »", numInput("sp-snapshots", 0.4, 0, 1, 0.05), "0,4 = 40 % des adversaires sont d'anciennes versions du réseau.")}
          ${field("sp-strong", "Part d'adversaires forts", numInput("sp-strong", 0, 0, 1, 0.05), "Parmi les autres adversaires : part de « Règles » et « Bon joueur ».")}
          ${field("sp-human", "Part avec partenaire faux humain", numInput("sp-human", 0.5, 0, 1, 0.05), "0,5 = une donne sur deux avec un faux humain comme partenaire.")}
          ${field("sp-lr", "Vitesse d'apprentissage", numInput("sp-lr", 0.0003, 0.000001, 0.01, 0.0001), "")}
          ${field("sp-entropy", "Exploration", numInput("sp-entropy", 0.01, 0, 0.2, 0.005), "Plus haut = le réseau essaie davantage de coups différents.")}
          ${field("sp-eval-every", "Évaluer toutes les … itérations", numInput("sp-eval-every", 10, 1, 10000), "")}
          ${field("sp-eval-deals", "Donnes par évaluation", numInput("sp-eval-deals", 200, 10, 5000, 10), "Plus = évaluation plus précise mais plus longue.")}
          ${field("sp-name", "Nom du réseau produit", `<input id="sp-name" value="reseau_rl" maxlength="40">`, "« reseau_rl » remplace le réseau de renforcement actuel ; un autre nom crée un réseau (et un bot) à part.")}
          <div class="est" id="est-selfplay"></div>
          <button class="primary" data-start="selfplay" ${t.torch ? "" : "disabled"}>Lancer le renforcement</button>
        </div>
        <div class="train-card">
          <h3>4. Réseau de croyance <small class="muted">(phase 6)</small></h3>
          <p class="explain">Apprend qui a probablement chaque carte cachée. Le bot « PIMC + croyance » s'en sert pour imaginer des mondes plus réalistes.</p>
          ${field("bl-generate", "Donnes à jouer (faux humains)", numInput("bl-generate", 20000, 0, 2000000, 1000), "Rapide : pas de PIMC. 0 = n'utiliser que les données existantes.")}
          ${field("bl-workers", "Cœurs utilisés", numInput("bl-workers", Math.max(1, cpu - 1), 1, cpu), coresHelp)}
          <div class="tf"><span>Jeux de données<span class="tip" tabindex="0">i<span class="tip-text">${esc(TIPS["bl-datasets"])}</span></span></span><div id="bl-datasets" class="checks">${datasetChecks("belief")}</div></div>
          ${field("bl-epochs", "Époques", numInput("bl-epochs", 10, 1, 200), "")}
          ${field("bl-hidden", "Taille du réseau", numInput("bl-hidden", 256, 32, 4096, 32), "Neurones par couche.")}
          <div class="est" id="est-belief"></div>
          <button class="primary" data-start="belief" ${t.torch ? "" : "disabled"}>Lancer</button>
        </div>
        <div class="train-card">
          <h3>5. Itération experte <small class="muted">(phase 6)</small></h3>
          <p class="explain">Le bot hybride devient le professeur du réseau, tour après tour (génération, imitation, renforcement facultatif, duel). Les anciens réseaux restent dans les versions.</p>
          ${field("it-rounds", "Tours", numInput("it-rounds", 1, 1, 50), "")}
          ${field("it-deals", "Donnes par tour", numInput("it-deals", 20000, 100, 1000000, 1000), "")}
          ${field("it-worlds", "Mondes de la recherche", numInput("it-worlds", 24, 4, 128, 4), "")}
          ${field("it-epochs", "Époques d'imitation", numInput("it-epochs", 15, 1, 200), "")}
          ${field("it-size", "Taille du réseau", `<select id="it-size"><option value="0">Celle du réseau actuel (il continue)</option>
            <option value="768">768 (réseau neuf)</option><option value="1024">1024 (réseau neuf)</option></select>`, "")}
          ${field("it-inputs", "Entrées du réseau", `<select id="it-inputs"><option value="">Celles du réseau actuel</option>
            <option value="derivees">+ entrées dérivées (essai, GUIDE 6.15)</option></select>`, "")}
          ${field("it-iterations", "Itérations de renforcement", numInput("it-iterations", 0, 0, 100000, 10), "")}
          ${field("it-selection", "Duel de sélection", `<select id="it-selection"><option value="hybride">Bots hybrides (conseillé)</option>
            <option value="reseau">Réseaux seuls (rapide)</option></select>`, "")}
          ${field("it-duel", "Donnes du duel de sélection", numInput("it-duel", 4000, 100, 50000, 100), "")}
          ${field("it-workers", "Cœurs utilisés", numInput("it-workers", Math.max(1, cpu - 1), 1, cpu), coresHelp)}
          <div class="est" id="est-iterate"></div>
          <button class="primary" data-start="iterate" ${t.torch && t.models.some((m) => !m.belief) ? "" : "disabled"}>Lancer</button>
        </div>
        <div class="train-card">
          <h3>6. Réseau de prise <small class="muted">(phase 6.5)</small></h3>
          <p class="explain">Apprend à prendre à partir des vrais résultats des donnes. Crée les bots « Hybride (prise apprise) ».</p>
          ${field("bn-rounds", "Tours", numInput("bn-rounds", 3, 1, 50), "")}
          ${field("bn-deals", "Donnes par tour", numInput("bn-deals", 300000, 1000, 5000000, 10000), "")}
          ${field("bn-play", "Jeu de la carte", `<select id="bn-play"><option value="reseau">Réseau seul (rapide)</option><option value="hybride">Bot hybride (plus juste)</option></select>`, "")}
          ${field("bn-worlds", "Mondes (bot hybride)", numInput("bn-worlds", 8, 2, 64), "")}
          ${field("bn-partner", "Partenaire", `<select id="bn-partner"><option value="bot">Un bot comme lui</option><option value="humain">Un faux humain (modélisation du partenaire)</option><option value="tous">Trois faux humains autour du bot (Conseiller)</option></select>`, "")}
          ${field("bn-rules", "Règles", `<select id="bn-rules"><option value="projet">Celles du projet</option><option value="belote.com">Celles de belote.com (annonces hors contrat)</option></select>`, "")}
          ${field("bn-epochs", "Époques", numInput("bn-epochs", 20, 1, 200), "")}
          ${field("bn-duel", "Donnes des duels de sélection", numInput("bn-duel", 10000, 500, 200000, 500), "")}
          ${field("bn-workers", "Cœurs utilisés", numInput("bn-workers", Math.max(1, cpu - 1), 1, cpu), coresHelp)}
          <div class="est" id="est-bidnet"></div>
          <button class="primary" data-start="bidnet" ${t.torch && t.models.some((m) => !m.belief) ? "" : "disabled"}>Lancer</button>
        </div>
      </div>
      <div id="train-lists"></div>
      <div id="train-charts"></div>`;

    makeCollapsible(content());
    for (const b of content().querySelectorAll("button[data-start]")) b.onclick = () => startJob(b.dataset.start);
    for (const kind of ["datagen", "train", "selfplay", "belief", "iterate", "bidnet"]) {
      const card = content().querySelector(`button[data-start="${kind}"]`).closest(".train-card");
      for (const el of card.querySelectorAll("input, select")) el.addEventListener("input", () => scheduleEstimate(kind));
      scheduleEstimate(kind);
    }
    renderTrainLists();
    renderCalibLine();
    renderJobPanel(t.job);
    await renderTrainCharts();
    pollTraining();
  }

  function paramsFor(kind) {
    const v = (id) => $(id).value;
    if (kind === "belief") return paramsBelief();
    if (kind === "bidnet") return {
      rounds: +v("bn-rounds"), deals: +v("bn-deals"), epochs: +v("bn-epochs"), duel: +v("bn-duel"), workers: +v("bn-workers"),
      play: v("bn-play"), worlds: +v("bn-worlds"), partner: v("bn-partner"), rules: v("bn-rules"),
    };
    if (kind === "iterate") return {
      rounds: +v("it-rounds"), deals: +v("it-deals"), worlds: +v("it-worlds"), epochs: +v("it-epochs"),
      iterations: +v("it-iterations"), duel: +v("it-duel"), workers: +v("it-workers"), size: +v("it-size"),
      selection: v("it-selection"), derived: v("it-inputs") === "derivees",
    };
    if (kind === "datagen") return { deals: +v("dg-deals"), workers: +v("dg-workers"), worlds: +v("dg-worlds"), dataset: v("dg-dataset"), teacher: v("dg-teacher") };
    if (kind === "train") return {
      datasets: [...document.querySelectorAll("#tr-datasets input:checked")].map((x) => x.value),
      epochs: +v("tr-epochs"), batch: +v("tr-batch"), lr: +v("tr-lr"), hidden: +v("tr-hidden"), device: v("tr-device"), name: v("tr-name"),
    };
    return {
      start: v("sp-start"), iterations: +v("sp-iterations"), deals: +v("sp-deals"), human_partner: +v("sp-human"),
      lr: +v("sp-lr"), entropy: +v("sp-entropy"), eval_every: +v("sp-eval-every"), eval_deals: +v("sp-eval-deals"), name: v("sp-name"),
      workers: +v("sp-workers"), snapshots: +v("sp-snapshots"), strong: +v("sp-strong"),
    };
  }

  function paramsBelief() {
    const v = (id) => $(id).value;
    return {
      generate: +v("bl-generate"), workers: +v("bl-workers"), epochs: +v("bl-epochs"), hidden: +v("bl-hidden"),
      datasets: [...document.querySelectorAll("#bl-datasets input:checked")].map((x) => x.value),
    };
  }

  const fr = (v, d) => Number(v).toLocaleString("fr-FR", { maximumFractionDigits: d, minimumFractionDigits: d });

  function renderCalibLine() {
    const el = $("calib-line");
    if (!el || !trainData) return;
    const tm = trainData.timings;
    let text;
    if (tm.source === "calibration") {
      text = `Durées estimées d'après la <b>mesure de ce PC</b> du ${esc(tm.calibrated_at)} : un cœur P va ${fr(tm.speed, 2)} fois
        la vitesse de référence${tm.workers > 1 ? `, et ${tm.workers} processus en même temps valent ${fr(tm.capacity, 1)} cœurs P` : ""}.`;
    } else if (tm.source === "taches") {
      text = `Durées estimées d'après les tâches déjà faites sur ce PC.`;
    } else {
      text = `Durées estimées d'après les <b>composants</b> du PC (précision d'environ ± 40 %).
        La mesure rapide les rend précises.`;
    }
    el.innerHTML = `<span>${text}</span>
      <button id="calib-start" ${trainData.job && trainData.job.running ? "disabled" : ""}>${tm.source === "calibration" ? "Refaire la mesure" : "Mesurer la vitesse de ce PC"} (~45 s)</button>`;
    $("calib-start").onclick = () => startJob("calibrate");
  }

  function scheduleEstimate(kind) {
    clearTimeout(estimateTimers[kind]);
    estimateTimers[kind] = setTimeout(async () => {
      const el = $(`est-${kind}`);
      if (!el) return;
      try {
        const r = await api("/api/labo/neural/estimate", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ kind, params: paramsFor(kind) }) });
        el.innerHTML = `Durée estimée : <b>~${fmtDuration(r.seconds)}</b>${trainData && trainData.timings.source === "composants"
          ? ` <small>(d'après les composants)</small>` : ""}`;
      } catch (e) {
        el.innerHTML = `<span class="verdict-bad">${esc(e.message)}</span>`;
      }
    }, 300);
  }

  async function startJob(kind) {
    try {
      await api("/api/labo/neural/start", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kind, params: kind === "calibrate" ? {} : paramsFor(kind) }) });
      lastJobState = "running";
      pollTraining(true);
    } catch (e) { toast(e.message); }
  }

  /** Ce que fera la reprise, en clair. */
  function resumeText(r) {
    const p = r.params;
    if (r.kind === "datagen") return `encore ${p.deals.toLocaleString("fr-FR")} donnes, ajoutées au jeu « ${p.dataset} »`;
    if (r.kind === "train") return "l'apprentissage repart de la dernière époque terminée";
    if (r.kind === "selfplay") return `encore ${p.iterations} itération(s), à partir du réseau enregistré à l'arrêt`;
    return `encore ${p.rounds - (p.skip || 0)} tour(s) (le tour interrompu reprend sa génération là où elle en était)`;
  }

  const CHART_COLORS = ["#4c9fe0", "#e07a4f", "#5fb37a", "#c38be0", "#e0c14c", "#7fd1d1"];

  /** Courbes suivies pendant la tâche (envoyées par la tâche elle-même, sans la ralentir). */
  function jobCharts(job) {
    const charts = job.charts || {};
    const names = Object.keys(charts);
    if (!names.length) return "";
    return `<div class="job-charts">${names.map((name) => {
      const c = charts[name];
      const fmt = c.fmt === "pct" ? (v) => `${num(100 * v, 1)} %` : c.fmt === "pts" ? (v) => (v >= 0 ? "+" : "") + num(v, 1)
        : c.fmt === "int" ? (v) => Math.round(v).toLocaleString("fr-FR") : (v) => num(v, 3);
      const series = Object.entries(c.series).map(([s, pts], i) => ({ name: s, color: CHART_COLORS[i % CHART_COLORS.length], points: pts }));
      return `<div class="chart-box"><div class="chart-title">${esc(name)}</div>${lineChart(series, { xLabel: c.x || "", yFmt: fmt, zero: c.fmt === "pts" })}</div>`;
    }).join("")}</div>`;
  }

  // Cartes et listes repliables (repliées par défaut) ; on retient celles qu'on a ouvertes.
  const openSections = new Set();
  function makeCollapsible(root) {
    for (const card of root.querySelectorAll(".train-card, .train-lists > div")) {
      if (card.tagName === "DETAILS") continue;
      const title = card.querySelector("h3, h2");
      if (!title) continue;
      const key = title.textContent.trim();
      const det = document.createElement("details");
      det.className = card.className + " collapsible";
      const summary = document.createElement("summary");
      summary.appendChild(title);
      det.appendChild(summary);
      while (card.firstChild) det.appendChild(card.firstChild);
      det.open = openSections.has(key);
      det.addEventListener("toggle", () => { if (det.open) openSections.add(key); else openSections.delete(key); });
      card.replaceWith(det);
    }
  }

  function renderJobPanel(job) {
    const panel = $("job-panel");
    if (!panel) return;
    const running = job && job.running;
    for (const b of content().querySelectorAll("button[data-start]")) {
      b.disabled = running || (b.dataset.start !== "datagen" && trainData && !trainData.torch);
    }
    if ($("calib-start")) $("calib-start").disabled = running;
    if (!job) { panel.innerHTML = ""; return; }
    const pct = job.total ? Math.min(100, (100 * job.done) / job.total) : 0;
    const eta = job.eta !== null && job.eta !== undefined ? job.eta : (job.estimate ? job.estimate - job.since : null);
    const state = running ? "running" : job.state;
    panel.innerHTML = `<div class="job ${state}">
      <div class="job-head"><b>${esc(job.label)}</b> · ${STATE_TEXT[state] || esc(state)}
        ${running ? `<span class="spinner"></span>` : ""}</div>
      <div class="job-phase">${esc(job.phase || "")}</div>
      <div class="track"><div class="fill ${running && !job.total ? "indeterminate" : ""}" style="width:${running && !job.total ? 100 : pct}%"></div></div>
      <div class="job-times">${job.total ? `${Math.round(pct)} % · ` : ""}écoulé ${fmtDuration(running ? job.since : (job.elapsed ?? job.since))}
        ${running ? ` · reste ~${fmtDuration(eta)}` : ""}${job.estimate ? ` · estimé au départ ${fmtDuration(job.estimate)}` : ""}</div>
      ${running ? `<div class="job-buttons"><button id="job-stop" title="La tâche s'arrête à la fin de l'étape en cours ; on peut ensuite la reprendre">Arrêter proprement (pause)</button>
        <button class="ghost" id="job-kill" title="À utiliser seulement si l'arrêt propre ne répond pas">Forcer l'arrêt</button></div>` : ""}
      ${job.resume ? `<div class="job-buttons"><button class="primary" id="job-resume">Reprendre là où elle s'est arrêtée</button>
        <span class="muted" style="font-size:12.5px">${esc(resumeText(job.resume))}</span></div>` : ""}
      ${job.log_tail ? `<details><summary>Voir le message d'erreur</summary><pre>${esc(job.log_tail)}</pre></details>` : ""}
      ${jobCharts(job)}
    </div>`;
    if ($("job-resume")) {
      $("job-resume").onclick = async () => {
        try {
          await api("/api/labo/neural/start", { method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify(job.resume) });
          lastJobState = "running";
          pollTraining(true);
        } catch (e) { toast(e.message); }
      };
    }
    if ($("job-stop")) $("job-stop").onclick = () => api("/api/labo/neural/stop", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    if ($("job-kill")) $("job-kill").onclick = () => api("/api/labo/neural/stop", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ force: true }) });
  }

  function renderTrainLists() {
    const t = trainData;
    const el = $("train-lists");
    if (!el) return;
    const del = (kind, name, what) =>
      `<button class="ghost small del" data-del-kind="${kind}" data-del-name="${esc(name)}" data-what="${esc(what)}">Supprimer</button>`;
    el.innerHTML = `<div class="train-lists">
      <div><h2>Jeux de données</h2>${t.datasets.length ? `<table class="data"><tr><th>Nom</th><th>Décisions (imitation)</th><th>Situations (croyance)</th><th>Fichiers</th><th>Mis à jour</th><th></th></tr>
        ${t.datasets.map((d) => `<tr><td>${esc(d.name)}</td><td>${d.decisions.toLocaleString("fr-FR")}</td><td>${d.situations.toLocaleString("fr-FR")}</td><td>${d.files}</td><td>${esc(d.updated)}</td>
          <td>${del("dataset", d.name, `le jeu de données « ${d.name} »`)}</td></tr>`).join("")}</table>`
        : `<p class="hint">Aucun pour l'instant.</p>`}</div>
      <div><h2>Réseaux</h2>${t.models.length ? `<table class="data"><tr><th>Réseau</th><th>Taille</th><th>Mis à jour</th><th></th></tr>
        ${t.models.map((m) => `<tr><td>${esc(m.label)}</td><td>${m.size_kb.toLocaleString("fr-FR")} Ko</td><td>${esc(m.updated)}</td>
          <td>${del(m.belief ? "belief" : "model", m.stem, m.label)}</td></tr>`).join("")}</table>` : `<p class="hint">Aucun pour l'instant.</p>`}
        ${t.versions.length ? `<details class="versions"><summary>${t.versions.length} version(s) datée(s) (copies gardées à chaque entraînement, dans models/versions)</summary>
          <table class="data"><tr><th>Version</th><th>Taille</th><th></th></tr>
          ${t.versions.map((m) => `<tr><td>${esc(m.label)}</td><td>${m.size_kb.toLocaleString("fr-FR")} Ko</td>
            <td>${del("version", m.stem, m.label)}</td></tr>`).join("")}</table></details>` : ""}
        <p class="explain">Supprimer un réseau le retire aussi des bots. Ses versions datées restent : on peut repartir de l'une d'elles.
          La suppression est définitive (pas de corbeille).</p></div>
    </div>`;
    makeCollapsible(el);
    for (const b of el.querySelectorAll("button[data-del-kind]")) {
      b.onclick = async () => {
        // Premier clic : demande de confirmation ; second clic dans les 5 secondes : suppression.
        if (!b.classList.contains("confirm")) {
          b.classList.add("confirm");
          b.textContent = "Confirmer ?";
          b.title = `Supprimer définitivement ${b.dataset.what}`;
          setTimeout(() => { b.classList.remove("confirm"); b.textContent = "Supprimer"; }, 5000);
          return;
        }
        try {
          await api("/api/labo/neural/delete", { method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ kind: b.dataset.delKind, name: b.dataset.delName }) });
          toast(`Supprimé : ${b.dataset.what}`);
          await renderTraining();
        } catch (e) { toast(e.message); }
      };
    }
  }

  async function renderTrainCharts() {
    const el = $("train-charts");
    if (!el) return;
    const t = await api("/api/labo/training");
    const imi = t.imitation, sp = t.selfplay;
    let html = "";
    if (imi.length) {
      html += `<h2>Dernière imitation</h2>
        <p class="explain">Précision = part des décisions où le réseau choisit la même action que le bot PIMC, sur des situations qu'il
          n'a jamais vues pendant l'apprentissage (${imi[0].samples.toLocaleString("fr-FR")} décisions d'apprentissage${imi[0].run ? `, entraînement du ${esc(imi[0].run)}` : ""}).</p>
        <div class="chart-box">${lineChart([
          { name: "Précision", color: "#4c9fe0", points: imi.map((r) => [r.epoch, 100 * r.val_accuracy]) },
        ], { xLabel: "époque", yFmt: (v) => `${num(v, 0)} %` })}</div>`;
    }
    if (sp.length) {
      const ev = sp.filter((r) => r.eval);
      html += `<h2>Dernier renforcement</h2>
        <p class="explain">Régulièrement, le réseau est évalué en donnes dupliquées : contre deux bots « Règles », et avec un partenaire
          « Joueur moyen » contre deux « Joueurs moyens ». Valeur = points gagnés par donne (au-dessus de 0 : le réseau fait mieux).
          ${sp[0].run ? `Entraînement du ${esc(sp[0].run)}.` : ""}</p>
        ${ev.length ? `<div class="chart-box">${lineChart([
          { name: "Contre Règles", color: "#4c9fe0", points: ev.map((r) => [r.iteration, r.eval.vs_regles.mean]) },
          { name: "Avec partenaire moyen", color: "#e07a4f", points: ev.map((r) => [r.iteration, r.eval.avec_moyen.mean]) },
        ], { xLabel: "itération", yFmt: (v) => (v >= 0 ? "+" : "") + num(v, 1), zero: true })}</div>` : ""}
        <div class="chart-box">${lineChart([
          { name: "Gain moyen à l'entraînement", color: "#4c9fe0", points: sp.map((r) => [r.iteration, 100 * r.reward]) },
        ], { xLabel: "itération", yFmt: (v) => (v >= 0 ? "+" : "") + num(v, 1), zero: true })}</div>`;
    }
    el.innerHTML = html;
  }

  async function pollTraining(immediate) {
    clearTimeout(pollTimer);
    const tick = async () => {
      if (sub !== "entrainement" || currentView !== "labo") return;
      try {
        trainData = await api("/api/labo/neural");
      } catch (e) {
        // Serveur injoignable un moment (PC sorti de veille, réseau…) : on réessaie.
        pollTimer = setTimeout(tick, 3000);
        return;
      }
      const job = trainData.job;
      renderJobPanel(job);
      const state = job ? (job.running ? "running" : job.state) : null;
      if (job && job.running && job.kind === "selfplay") renderTrainCharts();
      if (lastJobState === "running" && state !== "running") {
        // La tâche vient de finir : nouvelles données, nouveaux réseaux, nouvelles courbes.
        renderTrainLists();
        renderTrainCharts();
        if ($("tr-datasets")) $("tr-datasets").innerHTML = datasetChecks("train");
        if ($("bl-datasets")) $("bl-datasets").innerHTML = datasetChecks("belief");
        renderCalibLine();
        for (const kind of ["datagen", "train", "selfplay", "belief", "iterate", "bidnet"]) scheduleEstimate(kind);
      }
      lastJobState = state;
      if (job && job.running) pollTimer = setTimeout(tick, 1500);
    };
    if (immediate) await tick(); else pollTimer = setTimeout(tick, 1500);
  }


  // ---------------------------------------------------------------- duels

  /** « écoulé 3 min · ≈ 1,2 s par donne · reste ≈ 18 min », d'après la vitesse depuis le début. */
  function duelTiming(run) {
    const now = Date.now() / 1000;
    const elapsed = now - run.started;
    const doneNow = run.done - (run.done_at_start || 0); // donnes jouées depuis le (re)démarrage
    if (!doneNow) return `écoulé ${fmtDuration(elapsed)} · première donne en cours…`;
    const per = (run.last - run.started) / doneNow;
    const rest = Math.max(0, per * (run.total - run.done) - (now - run.last));
    const perTxt = per < 1 ? `${Math.round(per * 1000)} ms` : `${per.toLocaleString("fr-FR", { maximumFractionDigits: 1 })} s`;
    return `écoulé ${fmtDuration(elapsed)} · ≈ ${perTxt} par donne · reste ≈ ${fmtDuration(rest)}`;
  }

  async function renderDuels() {
    const d = await api("/api/labo/duels");
    bots = d.bots;
    const options = (sel) => Object.entries(bots).map(([k, v]) => `<option value="${k}" ${k === sel ? "selected" : ""}>${esc(v)}</option>`).join("");
    const prevA = $("duel-a") ? $("duel-a").value : "regles";
    const prevB = $("duel-b") ? $("duel-b").value : "moyen";
    const prevN = $("duel-n") ? $("duel-n").value : "1000";
    const verdict = (x) => {
      if (x.mean_diff - x.margin > 0) return `<span class="verdict-good">${esc(bots[x.bot_a] || x.bot_a)} est meilleur</span>`;
      if (x.mean_diff + x.margin < 0) return `<span class="verdict-bad">${esc(bots[x.bot_b] || x.bot_b)} est meilleur</span>`;
      return `<span class="muted">pas de différence nette</span>`;
    };
    const run = d.running;
    content().innerHTML = `
      <h2>Duels en donnes dupliquées</h2>
      <p class="explain">Chaque donne est jouée deux fois avec le même paquet, en échangeant les équipes : la chance des cartes
        s'annule. Le résultat est l'écart moyen de points par donne (A moins B), avec sa marge d'erreur à 95 %.
        Si la marge contient 0, on ne peut pas départager les deux bots : il faut plus de donnes.</p>
      <div class="duel-form">
        Bot A <select id="duel-a">${options(prevA)}</select>
        contre bot B <select id="duel-b">${options(prevB)}</select>
        sur <input id="duel-n" type="number" min="10" max="20000" step="100" value="${esc(prevN)}"> donnes
        <button class="primary" id="duel-go" ${run ? "disabled" : ""}>Lancer le duel</button>
      </div>
      ${run ? `<div class="duel-progress">Duel en cours : ${esc(bots[run.bot_a])} contre ${esc(bots[run.bot_b])} ·
        ${run.done} / ${run.total} donnes · ${duelTiming(run)}
        ${run.cancelling || run.pausing ? `<span class="muted">· ${run.pausing ? "pause" : "annulation"} à la fin de la donne en cours…</span>`
          : `<button class="ghost small" id="duel-pause">Mettre en pause</button><button class="ghost small" id="duel-cancel">Annuler</button>`}
        <div class="track"><div class="fill" style="width:${(100 * run.done) / run.total}%"></div></div></div>` : ""}
      ${!run && d.paused ? `<div class="duel-progress">Duel en pause : ${esc(bots[d.paused.bot_a] || d.paused.bot_a)} contre
        ${esc(bots[d.paused.bot_b] || d.paused.bot_b)} · ${d.paused.done} / ${d.paused.total} donnes déjà jouées
        <button class="primary small" id="duel-resume">Reprendre</button><button class="ghost small" id="duel-discard">Abandonner</button>
        <div class="track"><div class="fill" style="width:${(100 * d.paused.done) / d.paused.total}%"></div></div></div>` : ""}
      <h2>Historique</h2>
      ${d.history.length ? `<table class="data">
        <tr><th>Date</th><th class="l">Bot A</th><th class="l">Bot B</th><th>Donnes</th><th>A − B par donne</th>
          <th class="l">Conclusion</th><th>Prise A / B</th><th>Réussite A / B</th></tr>
        ${d.history.map((x) => `<tr>
          <td>${date(x.created_at)}</td><td class="l">${esc(bots[x.bot_a] || x.bot_a)}</td><td class="l">${esc(bots[x.bot_b] || x.bot_b)}</td>
          <td>${x.deals}</td><td>${x.mean_diff >= 0 ? "+" : ""}${num(x.mean_diff)} ± ${num(x.margin)}</td>
          <td class="l">${verdict(x)}</td><td>${pct(x.take_a)} / ${pct(x.take_b)}</td><td>${pct(x.made_a)} / ${pct(x.made_b)}</td></tr>`).join("")}
      </table>` : `<p class="hint">Aucun duel pour l'instant.</p>`}`;
    const post = async (path, body) => {
      try {
        await api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
      } catch (e) { toast(e.message); }
      renderDuels();
    };
    if ($("duel-cancel")) $("duel-cancel").onclick = () => post("/api/labo/duels/cancel", { pause: false });
    if ($("duel-pause")) $("duel-pause").onclick = () => post("/api/labo/duels/cancel", { pause: true });
    if ($("duel-resume")) $("duel-resume").onclick = () => post("/api/labo/duels/resume");
    if ($("duel-discard")) $("duel-discard").onclick = () => {
      if (window.confirm("Abandonner le duel en pause ? Les donnes déjà jouées seront perdues.")) post("/api/labo/duels/discard");
    };
    $("duel-go").onclick = async () => {
      try {
        await api("/api/labo/duels", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ a: $("duel-a").value, b: $("duel-b").value, n: parseInt($("duel-n").value, 10) }),
        });
        renderDuels();
      } catch (e) { toast(e.message); }
    };
    if (run) poll(renderDuels, "duels");
  }

  // ---------------------------------------------------------------- relecture des donnes

  const openMatches = new Set();

  /** Résumé « face au bot » : décisions comme lui, presque pareilles, différentes (et leur coût). */
  function bilanText(b) {
    return `${b.followed} décision(s) sur ${b.decisions} comme le bot`
      + (b.equal ? `, ${b.equal} presque pareille(s) (moins d'un point d'écart)` : "")
      + (b.differ ? `, <b>${b.differ} différente(s) : ${Math.round(b.gap)} points espérés perdus selon lui</b>` : "");
  }

  async function renderDeals() {
    const matches = await api(`/api/labo/matches?humains=${humansOnly()}&limit=50`);
    const short = { reussi: "Réussi", dedans: "Dedans", litige: "Litige", capot: "Capot", redistribution: "Redistribution", inachevee: "Inachevée" };
    content().innerHTML = `
      <h2>Revoir les parties</h2>
      <p class="explain">Les 50 dernières parties. Cliquez sur une partie pour voir ses donnes, puis sur une donne pour la revoir pli par
        pli, avec toutes les mains et l'avis du bot « Règles » sur chaque décision (pour les parties du Conseiller : les conseils
        que le bot a donnés).</p>
      <details class="panel-box collapsible" id="scan-card"><summary>Importer une partie de belote.com (vidéo d'écran)</summary>
        <p class="explain">Filmez l'écran pendant que vous jouez (sans aide), puis déposez la vidéo ici : les plis, les cartes
          retournées, vos 5 premières cartes et le premier joueur sont lus automatiquement. Relisez le résultat (vous pouvez le
          corriger), puis importez : la partie apparaît ci-dessous avec l'avis du bot à chacune de vos décisions.
          En direct (fenêtre « Lien avec Windows », même derrière d'autres, pas réduite) : <code>python -m belote_ia.scan --direct --importer</code>.</p>
        <input type="file" id="scan-file" accept="video/*"> <button id="scan-go">Lire la vidéo</button>
        <div id="scan-status" class="muted"></div>
        <div id="scan-result" hidden>
          <div id="scan-notes"></div>
          <textarea id="scan-text" rows="16" spellcheck="false" style="width:100%;font-family:monospace;font-size:12px"></textarea>
          <button id="scan-import">Importer cette partie</button>
        </div>
      </details>
      ${matches.length ? `<div class="matches">${matches.map((m) => `
        <details class="match collapsible" data-match="${m.id}" ${openMatches.has(m.id) ? "open" : ""}>
          <summary><span class="m-date">${date(m.started_at)}</span>
            <span class="m-players"><span class="team-a-text">${esc(m.names[0])} + ${esc(m.names[2])}</span> contre
              <span class="team-b-text">${esc(m.names[1])} + ${esc(m.names[3])}</span></span>
            <span class="m-score"><b>${m.scores[0]} – ${m.scores[1]}</b>${m.winner === null || m.winner === undefined
              ? ` <span class="muted">${m.finished_at ? "" : "· non terminée"}</span>` : ` · équipe ${m.winner ? "B" : "A"} gagne`}</span>
            <span class="muted">${m.deals.length} donne(s)</span>${m.source === "conseiller" ? `<span class="chip">Conseiller</span>` : m.source === "enregistrement" ? `<span class="chip">Enregistrée</span>` : ""}</summary>
          <div class="m-detail muted">Joueurs : ${m.players.map((p, i) => `${esc(m.names[i])} (${esc(p)})`).join(" · ")}</div>
          ${m.bilan && m.bilan.decisions ? `<div class="m-detail">Face au bot : ${bilanText(m.bilan)}</div>` : ""}
          ${m.deals.length ? `<table class="data"><tr><th>Donne</th><th class="l">Preneur</th><th class="l">Résultat</th><th>A</th><th>B</th><th>Score</th>${m.bilan ? `<th title="Points espérés perdus par rapport au choix du bot (écarts d'un point ou plus)">Écart / bot</th>` : ""}</tr>
            ${m.deals.map((d) => `<tr class="click" data-id="${d.id}"><td>${d.number}</td>
              <td class="l">${d.taker === null ? "—" : esc(m.names[d.taker]) + " " + SUITS[d.trump]}</td>
              <td class="l">${short[d.kind]}</td>${d.kind === "inachevee" ? `<td></td><td></td><td></td>` : `<td>${d.points[0]}</td><td>${d.points[1]}</td><td>${d.scores[0]} – ${d.scores[1]}</td>`}${m.bilan ? `<td>${d.bilan && d.bilan.decisions ? (d.bilan.differ ? `−${Math.round(d.bilan.gap)} (${d.bilan.differ} coup${d.bilan.differ > 1 ? "s" : ""})` : "comme le bot") : ""}</td>` : ""}</tr>`).join("")}
          </table>` : `<p class="hint">Aucune donne terminée.</p>`}
        </details>`).join("")}</div>` : `<p class="hint">Aucune partie enregistrée pour l'instant.</p>`}`;
    for (const det of content().querySelectorAll("details.match")) {
      det.addEventListener("toggle", () => { const id = +det.dataset.match; if (det.open) openMatches.add(id); else openMatches.delete(id); });
    }
    for (const tr of content().querySelectorAll("tr.click")) tr.onclick = () => renderReview(+tr.dataset.id);
    setupScan();
  }

  /** Importer une vidéo de belote.com : envoi, lecture (suivie toutes les secondes), relecture, import. */
  function setupScan() {
    const status = $("scan-status");
    const show = (j) => {
      if (j.state === "lecture") status.textContent = `Lecture de ${j.video}… ${j.seconds} s de vidéo lues.`;
      else if (j.state === "erreur") status.textContent = `Erreur : ${j.error}`;
      else if (j.state === "fini") {
        status.textContent = `${j.deals} donne(s) lue(s). Relisez, corrigez si besoin, puis importez.`;
        $("scan-result").hidden = false;
        if (!$("scan-text").value) $("scan-text").value = j.text;
        $("scan-notes").innerHTML = j.notes.length
          ? `<p class="advice">À vérifier :</p><ul>${j.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>` : "";
      }
    };
    const follow = async () => {
      if (!document.body.contains(status)) return;
      const j = await api("/api/scan/etat");
      show(j);
      if (j.state === "lecture") setTimeout(follow, 1000);
    };
    $("scan-go").onclick = async () => {
      const f = $("scan-file").files[0];
      if (!f) { status.textContent = "Choisissez d'abord une vidéo."; return; }
      $("scan-card").open = true; $("scan-text").value = ""; $("scan-result").hidden = true;
      status.textContent = `Envoi de la vidéo (${Math.round(f.size / 1e6)} Mo)…`;
      try {
        await api(`/api/scan/video?name=${encodeURIComponent(f.name)}`, { method: "POST", body: f });
        follow();
      } catch (e) { status.textContent = `Erreur : ${e.message}`; }
    };
    $("scan-import").onclick = async () => {
      status.textContent = "Import et avis du bot (quelques secondes par donne)…";
      try {
        const r = await api("/api/scan/importer", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: $("scan-text").value }) });
        status.textContent = `${r.deals} donne(s) importée(s) (${r.file}).`;
        $("scan-result").hidden = true; $("scan-text").value = "";
        renderDeals();
      } catch (e) { status.textContent = `Import impossible : ${e.message}`; }
    };
    api("/api/scan/etat").then((j) => { if (j.state !== "libre") { $("scan-card").open = true; show(j); if (j.state === "lecture") follow(); } });
  }

  async function renderReview(id) {
    const r = await api(`/api/labo/deal/${id}`);
    const names = r.names;
    const trump = r.trump;
    const teamCls = (s) => (teamOf(s) ? "team-b-text" : "team-a-text");
    const actionText = (a) => (a < 32 ? `${RANKS[rankOf(a)]}${SUITS[suitOf(a)]}` : actionLabel(a) || (a === DECL_YES ? "annonce" : "n'annonce pas"));
    const bidSteps = r.steps.filter((s) => s.phase === "prise1" || s.phase === "prise2");
    const declSteps = r.steps.filter((s) => s.action === DECL_YES || s.action === DECL_NO);
    const plays = r.steps.filter((s) => s.phase === "jeu" && s.action < 32);
    const o = r.outcome;
    const signed = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(Math.round(v));
    // Partie du Conseiller : le conseil du bot à chaque décision de la place 0, et ses notes.
    const conseilText = (s, full) => {
      const c = s.conseil;
      if (!c) return "";
      const notes = full && c.values && c.values.length > 1
        ? ` · notes : ${c.values.slice(0, 4).map(([a, v]) => `${actionText(a)} ${signed(v)}`).join(", ")}` : "";
      const rec = r.conseil && r.conseil.mode === "enregistrement";
      return c.followed ? `<span class="advice ok"> · ${rec ? "comme le bot" : "conseil suivi"}${notes}</span>`
        : `<span class="advice"> · ${rec ? "le bot aurait joué" : "le bot conseillait"} ${actionText(c.best)}${c.gap !== null ? ` (${signed(c.gap)})` : ""}${notes}</span>`;
    };

    // Ce que le bot aurait fait à ma place : chacune de mes décisions avec son avis.
    function bilanHtml() {
      const b = r.bilan;
      if (!b || !b.decisions) return "";
      const when = (x) => (x.trick ? `Pli ${x.trick}` : x.phase === "jeu" ? "Annonce" : x.phase === "prise1" ? "Prise (1er tour)" : "Prise (2e tour)");
      const note = (v) => (v === null || v === undefined ? "" : ` <span class="muted">(${signed(v)})</span>`);
      return `<h2>Ce que le bot aurait fait à ma place</h2>
        <p class="explain">Pour chacune de mes décisions : mon choix, celui du bot et leurs notes (points d'écart espérés pour mon
          équipe à la fin de la donne, selon le bot, calculés sur des donnes imaginées). Un écart de moins d'un point est du hasard :
          les deux choix se valent. ${bilanText(b)}.</p>
        <p class="explain">« Vérifier » rejoue cette donne avec les <b>vraies cartes</b> à partir du coup, une fois avec mon choix et une
          fois avec celui du bot, et fait jouer la suite 24 fois par des bots (de quelques secondes à une minute) : on voit ce que chaque choix
          aurait donné en moyenne dans cette donne-là.</p>
        <table class="data bilan"><tr><th class="l">Moment</th><th class="l">Mon choix</th><th class="l">Le bot</th><th>Écart</th><th></th></tr>
        ${b.rows.map((x) => {
          const same = x.followed, equal = !x.followed && (x.gap || 0) < 1;
          // Enchères : toutes les options et leurs notes, et « Vérifier » même si j'ai fait comme le bot.
          const bid = x.phase !== "jeu";
          const others = bid && x.values.length > 1
            ? `<div class="muted small">notes : ${x.values.map(([a, v]) => `${actionText(a)} ${signed(v)}`).join(" · ")}</div>` : "";
          const options = bid ? x.values.map(([a]) => a) : [x.action, x.best];
          const canVerify = (!same || bid) && options.length > 1 && !(r.conseil && r.conseil.unfinished);
          return `<tr class="${same ? "muted" : equal ? "" : "bilan-diff"}"><td class="l">${when(x)}${others}</td>
            <td class="l">${actionText(x.action)}${note(x.mine)}</td>
            <td class="l">${same ? "pareil" : `${actionText(x.best)}${note(x.bot)}`}</td>
            <td>${same ? "" : equal ? "≈ 0" : `−${Math.round(x.gap)}`}</td>
            <td>${canVerify ? `<button class="ghost small verify" data-step="${x.step}" data-mine="${x.action}" data-options="${options.join(",")}">Vérifier</button>` : ""}</td></tr>
            ${canVerify ? `<tr class="verify-row" id="verify-${x.step}" hidden><td colspan="5" class="l"></td></tr>` : ""}`;
        }).join("")}</table>`;
    }

    let html = `<button class="ghost" id="review-back">← Retour aux parties</button>
      <h2>Donne n° ${r.id}</h2>
      <div class="review-head">
        <span>Donneur : <b class="${teamCls(r.dealer)}">${esc(names[r.dealer])}</b></span>
        <span>Carte retournée : ${cardHtml(r.turned, null, "", true).replace('class="card', 'style="display:inline-block;vertical-align:middle" class="card')}</span>
        ${r.taker !== null ? `<span>Preneur : <b class="${teamCls(r.taker)}">${esc(names[r.taker])}</b> à ${SUITS[trump]} ${SUIT_NAMES[trump]}</span>` : ""}
        <span>Résultat : <b>${OUTCOME_LABELS[o.kind]}</b>${o.kind === "inachevee" ? ` (arrêtée ${r.taker === null ? "pendant la prise" : `après ${o.tricks} pli(s)`})` : ` · A ${o.points[0]} – B ${o.points[1]}`}</span>
      </div>
      ${bilanHtml()}
      <h2>Prise et annonces</h2>
      <div class="bids-review">${bidSteps.map((s) => `<div><b class="${teamCls(s.seat)}">${esc(names[s.seat])}</b> ${actionText(s.action)}
        ${s.advice ? `<span class="advice"> · Règles aurait choisi : ${actionText(s.advice.best)} (écart ${num(s.advice.gap)})</span>` : ""}${conseilText(s, true)}</div>`).join("")}
        ${declSteps.map((s) => `<div><b class="${teamCls(s.seat)}">${esc(names[s.seat])}</b> ${actionText(s.action)}${conseilText(s, true)}</div>`).join("")}
      </div>`;

    // Les mains : les 5 cartes de la prise, puis les cartes reçues ensuite (3, ou 2 + la carte
    // retournée pour le preneur).
    const shownSuit = trump !== null ? trump : suitOf(r.turned);
    html += `<h2>Les mains</h2>${r.conseil ? `<p class="explain">${r.conseil.mode === "enregistrement" ? "Partie enregistrée (jouée ailleurs)" : "Partie du Conseiller"}, bot « ${esc(r.conseil.bot)} ». ${o.kind === "inachevee"
      ? "Donne inachevée : seules les cartes vues sont montrées (pour les autres joueurs : leurs cartes jouées ou montrées en annonce)."
      : o.kind === "redistribution"
      ? "Tout le monde a passé : les cartes des autres joueurs n'ont pas été vues."
      : "Les mains des autres joueurs sont connues (toutes leurs cartes ont été jouées), mais pas lesquelles faisaient partie de leurs 5 premières cartes : cette répartition est reconstituée au hasard."}</p>` : ""}<div class="hands-grid hands-split">
      <span></span><span class="muted">5 premières cartes (pendant la prise)</span><span class="muted">${r.taker !== null ? "Reçues ensuite" : ""}</span>
      ${r.first_hands.map((h, s) => {
        const first = new Set(h);
        const rest = r.taker !== null ? r.starting_hands[s].filter((c) => !first.has(c)) : [];
        return `<b class="${teamCls(s)}">${esc(names[s])}${s === r.taker ? " (preneur)" : ""}</b>
          <div class="cards">${sortHand(h, shownSuit).map((c) => cardHtml(c, trump, "", true)).join("")}</div>
          <div class="cards">${sortHand(rest, shownSuit).map((c) => cardHtml(c, trump, c === r.turned ? "turned-card" : "", true)).join("")}</div>`;
      }).join("")}
    </div>`;
    if (r.taker !== null) {
      const decl = declSummary(r.announced, r.revealed, names, trump);
      if (decl) html += `<h2>Annonces</h2>${decl}`;
      html += `<h2>Les plis</h2>
        <p class="explain">${r.conseil ? (r.conseil.mode === "enregistrement" ? "Dans l'ordre de jeu. En doré : quand ma carte n'est pas celle que le bot aurait jouée, son choix et l'écart de note (en points espérés)." : "Dans l'ordre de jeu. En doré : quand la carte jouée pour le bot n'est pas celle qu'il conseillait, son conseil et l'écart de note (en points espérés).")
          : "Dans l'ordre de jeu. En doré : quand le choix diffère de celui du bot « Règles », sa préférence et l'écart de note (en points espérés). Le bot n'est pas parfait : un écart n'est pas forcément une erreur."}</p>
        <div class="tricks-review">`;
      r.tricks.forEach((t, i) => {
        const pts = t.cards.reduce((sum, [, c]) => sum + cardPoints(c, trump), 0) + (i === 7 ? 10 : 0);
        html += `<div class="trick-row"><div class="meta">Pli ${i + 1}</div>
          ${t.cards.map(([s, c], k) => {
            const step = plays[i * 4 + k];
            const adv = step && step.advice && step.advice.gap >= 1
              ? `<div class="advice">Règles : ${actionText(step.advice.best)} (${num(step.advice.gap)})</div>`
              : step && step.conseil && !step.conseil.followed
                ? `<div class="advice">${r.conseil && r.conseil.mode === "enregistrement" ? "Bot" : "Conseil"} : ${actionText(step.conseil.best)}${step.conseil.gap !== null ? ` (${signed(step.conseil.gap)})` : ""}</div>` : "";
            return `<div class="play ${t.winner === s ? "win" : ""}">${cardHtml(c, trump, "", false)}
              <span class="${teamCls(s)}">${esc(names[s])}</span>${adv}</div>`;
          }).join("")}
          <div class="meta">${t.winner === null || t.winner === undefined ? "Pli en cours" : `Gagné par <b class="${teamCls(t.winner)}">${esc(names[t.winner])}</b><br>${pts} points`}</div></div>`;
      });
      html += `</div>`;
    }
    content().innerHTML = html;
    $("review-back").onclick = () => renderDeals();
    // « Vérifier » : rejouer la donne avec les vraies cartes, mon choix contre celui du bot.
    document.querySelectorAll("button.verify").forEach((btn) => {
      btn.onclick = async () => {
        const step = +btn.dataset.step, mine = +btn.dataset.mine, options = btn.dataset.options.split(",").map(Number);
        const row = $(`verify-${step}`), cell = row.firstElementChild;
        row.hidden = false; btn.disabled = true;
        cell.innerHTML = `<span class="muted">Calcul en cours : la suite de la donne est jouée 24 fois pour chaque choix…</span>`;
        try {
          const v = await api(`/api/labo/deal/${id}/verifier`, { method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ step, options }) });
          const sorted = [...v.options].sort((a, b) => b.mean - a.mean);
          const top = sorted[0];
          const verdict = top.action === mine
            ? "Mon choix était le meilleur dans cette donne."
            : Math.abs(top.vs_mine) <= top.margin
              ? `${actionText(top.action)} aurait fait un peu mieux, mais l'écart avec mon choix n'est pas net (${signed(top.vs_mine)} ± ${Math.round(top.margin)}).`
              : `${actionText(top.action)} aurait rapporté <b>${Math.round(top.vs_mine)} points</b> de plus que mon choix (± ${Math.round(top.margin)}).`;
          cell.innerHTML = `Avec les vraies cartes (suite jouée ${v.runs} fois par le bot « ${esc(v.bot_label)} »), écart moyen de points
            en fin de donne : ${sorted.map((o) => `${actionText(o.action)}${o.action === mine ? " (mon choix)" : ""} <b>${signed(o.mean)}</b>`).join(" · ")}.
            ${verdict}`;
        } catch (e) { cell.textContent = `Vérification impossible : ${e.message}`; btn.disabled = false; }
      };
    });
  }

  // ---------------------------------------------------------------- avancement

  async function renderRoadmap() {
    const rows = await api("/api/labo/roadmap");
    const label = { termine: "terminé", en_cours: "en cours", a_venir: "à venir" };
    const icon = { termine: "✓", en_cours: "●", a_venir: "○" };
    const done = rows.filter((r) => r.status === "termine").length;
    content().innerHTML = `<h2>Avancement du projet</h2>
      <p class="explain">${done} phase(s) terminée(s) sur ${rows.length}. Le détail de chaque étape est dans le guide (docs/GUIDE.md).</p>
      <div class="roadmap-cards">${rows.map((r) => `<div class="rm-card ${r.status}">
        <div class="rm-head"><span class="ph">${esc(r.phase)}</span><b>${esc(r.title)}</b><span class="chip ${r.status}">${label[r.status]}</span></div>
        ${r.result ? `<div class="rm-result">Résultat : <b>${esc(r.result)}</b></div>` : ""}
        <ul>${r.items.map((it) => `<li class="${it.status}"><span class="rm-icon">${icon[it.status]}</span>${esc(it.text)}</li>`).join("")}</ul>
      </div>`).join("")}</div>`;
  }

  for (const b of document.querySelectorAll(".labo-nav .sub")) b.onclick = () => show(b.dataset.sub);
  $("humans-only").onchange = () => show(sub);

  window.labo = { open: () => show(sub) };
})();
