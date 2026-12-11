// Onglet Laboratoire : statistiques des parties enregistrées, duels entre bots,
// relecture des donnes avec l'avis du bot « Règles », avancement du projet.
// Utilise les fonctions communes définies dans app.js (cardHtml, SUITS, esc…).

"use strict";

(function () {
  const OUTCOME_LABELS = {
    reussi: "Contrat réussi", dedans: "Dedans", litige: "Litige", capot: "Capot", redistribution: "Redistribution",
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

  async function show(name) {
    sub = name;
    for (const b of document.querySelectorAll(".labo-nav .sub")) b.classList.toggle("active", b.dataset.sub === name);
    clearTimeout(pollTimer);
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
    }
  }

  // ---------------------------------------------------------------- résumé

  async function renderSummary() {
    const s = await api(`/api/labo/summary?humains=${humansOnly()}`);
    const played = s.deals - (s.outcomes.find((o) => o.kind === "redistribution") || { count: 0 }).count;
    const max = Math.max(1, ...s.outcomes.map((o) => o.count));
    const winsA = s.wins["0"] || 0, winsB = s.wins["1"] || 0;
    content().innerHTML = `
      <h2>Vue d'ensemble</h2>
      <div class="tiles">
        <div class="tile"><div class="v">${s.matches}</div><div class="l">parties commencées (${s.finished} terminées)</div></div>
        <div class="tile"><div class="v">${s.deals}</div><div class="l">donnes enregistrées</div></div>
        <div class="tile"><div class="v">${s.takes_round[0]}</div><div class="l">prises au 1er tour</div></div>
        <div class="tile"><div class="v">${s.takes_round[1]}</div><div class="l">prises au 2e tour</div></div>
        <div class="tile"><div class="v">${winsA} – ${winsB}</div><div class="l">parties gagnées par l'équipe A – B</div></div>
      </div>
      <h2>Résultat des donnes</h2>
      <p class="explain">Sur ${played} donnes jouées (hors redistributions) : part des contrats réussis, des dedans, litiges et capots.</p>
      <div class="bars">${s.outcomes.map((o) => `
        <div class="bar-row" title="${OUTCOME_LABELS[o.kind]} : ${o.count} donnes">
          <span>${OUTCOME_LABELS[o.kind]}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${(100 * o.count) / max}%"></div></div>
          <span class="val">${o.count}${o.kind !== "redistribution" && played ? ` · ${Math.round((100 * o.count) / played)} %` : ""}</span>
        </div>`).join("")}
      </div>`;
  }

  // ---------------------------------------------------------------- joueurs

  async function renderPlayers() {
    const rows = await api(`/api/labo/players?humains=${humansOnly()}`);
    content().innerHTML = `
      <h2>Statistiques par joueur</h2>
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

  async function renderArena() {
    const a = await api("/api/labo/arena");
    const run = a.running;
    const prevDeals = $("arena-deals") ? $("arena-deals").value : "200";
    const signed = (v, abs) => (abs ? num(v, 0) : (v >= 0 ? "+" : "") + num(v, 1));
    content().innerHTML = `
      <h2>Classement Elo des bots</h2>
      <p class="explain">Chaque paire de bots joue un duel en donnes dupliquées. Une donne dupliquée est gagnée par le bot qui y marque le
        plus de points ; le score Elo résume toutes ces victoires. Repère : <b>${esc(a.anchor)} = 1500</b>. 200 points d'écart ≈ le plus fort
        gagne 76 % des donnes. Les résultats de tous les tournois s'additionnent : plus on en lance, plus la marge d'erreur (les traits) diminue.</p>
      <div class="duel-form">
        Lancer un tournoi entre tous les bots, avec
        <select id="arena-deals">${[50, 100, 200, 500, 1000].map((n) => `<option ${String(n) === prevDeals ? "selected" : ""}>${n}</option>`).join("")}</select>
        donnes par paire
        <label style="font-size:13px"><input type="checkbox" id="arena-slow"> inclure PIMC (beaucoup plus lent)</label>
        <label style="font-size:13px"><input type="checkbox" id="arena-versions"> inclure les anciennes versions des réseaux</label>
        <button class="primary" id="arena-go" ${run ? "disabled" : ""}>Lancer</button>
        <button class="ghost" id="arena-clear" ${run ? "disabled" : ""}>Effacer les résultats</button>
        <span class="muted" style="font-size:12.5px">${a.info.runs} tournoi(s) enregistré(s)</span>
      </div>
      ${run ? `<div class="duel-progress">Tournoi en cours : ${run.done} / ${run.total || "…"} duels
        <div class="track"><div class="fill" style="width:${run.total ? (100 * run.done) / run.total : 0}%"></div></div></div>` : ""}
      ${a.elo.length ? `<h2>Bot contre bot</h2>${whiskerChart(a.elo, {
        value: (r) => r.elo, margin: (r) => r.margin, fmt: (v) => num(v, 0), ref: 1500, refLabel: `${a.anchor} (1500)`,
      })}` : `<p class="hint">Aucun tournoi pour l'instant : lancez-en un (200 donnes par paire prennent environ une minute).</p>`}
      ${a.partner.length ? `<h2>Avec un partenaire humain moyen</h2>
        <p class="explain">Chaque bot joue avec un partenaire « ${esc(a.reference)} » contre deux « ${esc(a.reference)} ». Valeur = points gagnés
          par donne par rapport à cette équipe. C'est la mesure qui compte pour jouer avec des humains : un bot fort mais « incompris » de son
          partenaire y perd des points.</p>
        ${whiskerChart(a.partner, { value: (r) => r.mean_diff, margin: (r) => r.margin, fmt: signed, ref: 0, refLabel: "0" })}` : ""}`;
    $("arena-go").onclick = async () => {
      try {
        await api("/api/labo/arena", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ deals: parseInt($("arena-deals").value, 10), with_slow: $("arena-slow").checked, with_versions: $("arena-versions").checked }) });
        renderArena();
      } catch (e) { toast(e.message); }
    };
    $("arena-clear").onclick = async () => {
      if (!window.confirm("Effacer tous les résultats de l'arène ? (À faire quand un bot a été modifié.)")) return;
      try { await api("/api/labo/arena/clear", { method: "POST" }); renderArena(); } catch (e) { toast(e.message); }
    };
    if (run) pollTimer = setTimeout(() => { if (sub === "classement" && currentView === "labo") renderArena(); }, 1000);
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

  async function renderTraining() {
    const t = await api("/api/labo/training");
    const imi = t.imitation, sp = t.selfplay;
    const models = t.models.map((m) => `<li><b>${esc(m.label)}</b> : ${m.exists ? `entraîné le ${esc(m.updated)}` : "pas encore entraîné"}</li>`).join("");
    let html = `<h2>Entraînement des réseaux de neurones</h2>
      <p class="explain">${t.torch ? "" : "<b>PyTorch n'est pas installé</b> : voir le guide (phase 5). "}Les entraînements se lancent dans le terminal
        (commandes dans le guide). Cette page affiche le dernier entraînement de chaque sorte.</p>
      <ul class="explain">${models}</ul>`;
    if (imi.length) {
      html += `<h2>Imitation du bot PIMC</h2>
        <p class="explain">Précision = part des décisions où le réseau choisit la même action que le bot PIMC, sur des situations qu'il
          n'a jamais vues pendant l'apprentissage (${imi[0].samples.toLocaleString("fr-FR")} décisions d'apprentissage${imi[0].run ? `, entraînement du ${esc(imi[0].run)}` : ""}).</p>
        <div class="chart-box">${lineChart([
          { name: "Précision", color: "#4c9fe0", points: imi.map((r) => [r.epoch, 100 * r.val_accuracy]) },
        ], { xLabel: "époque", yFmt: (v) => `${num(v, 0)} %` })}</div>`;
    }
    if (sp.length) {
      const ev = sp.filter((r) => r.eval);
      html += `<h2>Renforcement (self-play)</h2>
        <p class="explain">Régulièrement, le réseau est évalué en donnes dupliquées : contre deux bots « Règles », et avec un partenaire
          « Joueur moyen » contre deux « Joueurs moyens ». Valeur = points gagnés par donne (au-dessus de 0 : le réseau fait mieux).
          ${sp[0].run ? `Entraînement du ${esc(sp[0].run)}.` : ""}</p>
        <div class="chart-box">${lineChart([
          { name: "Contre Règles", color: "#4c9fe0", points: ev.map((r) => [r.iteration, r.eval.vs_regles.mean]) },
          { name: "Avec partenaire moyen", color: "#e07a4f", points: ev.map((r) => [r.iteration, r.eval.avec_moyen.mean]) },
        ], { xLabel: "itération", yFmt: (v) => (v >= 0 ? "+" : "") + num(v, 1), zero: true })}</div>
        <div class="chart-box">${lineChart([
          { name: "Gain moyen à l'entraînement", color: "#4c9fe0", points: sp.map((r) => [r.iteration, 100 * r.reward]) },
        ], { xLabel: "itération", yFmt: (v) => (v >= 0 ? "+" : "") + num(v, 1), zero: true })}</div>`;
    }
    if (!imi.length && !sp.length) html += `<p class="hint">Aucun entraînement enregistré pour l'instant.</p>`;
    content().innerHTML = html;
  }

  // ---------------------------------------------------------------- duels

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
        ${run.done} / ${run.total} donnes
        <div class="track"><div class="fill" style="width:${(100 * run.done) / run.total}%"></div></div></div>` : ""}
      <h2>Historique</h2>
      ${d.history.length ? `<table class="data">
        <tr><th>Date</th><th class="l">Bot A</th><th class="l">Bot B</th><th>Donnes</th><th>A − B par donne</th>
          <th class="l">Conclusion</th><th>Prise A / B</th><th>Réussite A / B</th></tr>
        ${d.history.map((x) => `<tr>
          <td>${date(x.created_at)}</td><td class="l">${esc(bots[x.bot_a] || x.bot_a)}</td><td class="l">${esc(bots[x.bot_b] || x.bot_b)}</td>
          <td>${x.deals}</td><td>${x.mean_diff >= 0 ? "+" : ""}${num(x.mean_diff)} ± ${num(x.margin)}</td>
          <td class="l">${verdict(x)}</td><td>${pct(x.take_a)} / ${pct(x.take_b)}</td><td>${pct(x.made_a)} / ${pct(x.made_b)}</td></tr>`).join("")}
      </table>` : `<p class="hint">Aucun duel pour l'instant.</p>`}`;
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
    if (run) pollTimer = setTimeout(() => { if (sub === "duels" && currentView === "labo") renderDuels(); }, 1000);
  }

  // ---------------------------------------------------------------- relecture des donnes

  async function renderDeals() {
    const rows = await api(`/api/labo/deals?humains=${humansOnly()}&limit=100`);
    content().innerHTML = `
      <h2>Revoir une donne</h2>
      <p class="explain">Les 100 dernières donnes enregistrées. Cliquez sur une donne pour la revoir pli par pli, avec toutes les mains
        et l'avis du bot « Règles » sur chaque décision.</p>
      ${rows.length ? `<table class="data">
        <tr><th>N°</th><th class="l">Date</th><th class="l">Joueurs (A : places 1 et 3 · B : places 2 et 4)</th>
          <th class="l">Preneur</th><th class="l">Résultat</th><th>A</th><th>B</th></tr>
        ${rows.map((r) => `<tr class="click" data-id="${r.id}">
          <td>${r.id}</td><td class="l">${date(r.played_at)}</td><td class="l">${r.names.map(esc).join(", ")}</td>
          <td class="l">${r.taker === null ? "—" : esc(r.names[r.taker]) + " " + SUITS[r.trump]}</td>
          <td class="l">${OUTCOME_LABELS[r.kind]}</td><td>${r.points[0]}</td><td>${r.points[1]}</td></tr>`).join("")}
      </table>` : `<p class="hint">Aucune donne enregistrée pour l'instant.</p>`}`;
    for (const tr of content().querySelectorAll("tr.click")) tr.onclick = () => renderReview(+tr.dataset.id);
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

    let html = `<button class="ghost" id="review-back">← Retour à la liste</button>
      <h2>Donne n° ${r.id}</h2>
      <div class="review-head">
        <span>Donneur : <b class="${teamCls(r.dealer)}">${esc(names[r.dealer])}</b></span>
        <span>Carte retournée : ${cardHtml(r.turned, null, "", true).replace('class="card', 'style="display:inline-block;vertical-align:middle" class="card')}</span>
        ${r.taker !== null ? `<span>Preneur : <b class="${teamCls(r.taker)}">${esc(names[r.taker])}</b> à ${SUITS[trump]} ${SUIT_NAMES[trump]}</span>` : ""}
        <span>Résultat : <b>${OUTCOME_LABELS[o.kind]}</b> · A ${o.points[0]} – B ${o.points[1]}</span>
      </div>
      <h2>Prise et annonces</h2>
      <div class="bids-review">${bidSteps.map((s) => `<div><b class="${teamCls(s.seat)}">${esc(names[s.seat])}</b> ${actionText(s.action)}
        ${s.advice ? `<span class="advice"> · Règles aurait choisi : ${actionText(s.advice.best)} (écart ${num(s.advice.gap)})</span>` : ""}</div>`).join("")}
        ${declSteps.map((s) => `<div><b class="${teamCls(s.seat)}">${esc(names[s.seat])}</b> ${actionText(s.action)}</div>`).join("")}
      </div>`;

    if (r.taker !== null) {
      html += `<h2>Mains au début du jeu</h2><div class="hands-grid">
        ${r.starting_hands.map((h, s) => `<b class="${teamCls(s)}">${esc(names[s])}${s === r.taker ? " (preneur)" : ""}</b>
          <div class="cards">${sortHand(h, trump).map((c) => cardHtml(c, trump, "", true)).join("")}</div>`).join("")}
      </div>`;
      if (r.revealed.length) {
        html += `<p class="explain" style="margin-top:8px">Annonces valides : ${r.revealed.map(([s, k, cards]) =>
          `${esc(names[s])} ${esc(k)} (${cards.map((c) => RANKS[rankOf(c)] + SUITS[suitOf(c)]).join(" ")})`).join(" · ")}</p>`;
      }
      html += `<h2>Les plis</h2>
        <p class="explain">Dans l'ordre de jeu. En doré : quand le choix diffère de celui du bot « Règles », sa préférence et l'écart de note
          (en points espérés). Le bot n'est pas parfait : un écart n'est pas forcément une erreur.</p>
        <div class="tricks-review">`;
      r.tricks.forEach((t, i) => {
        const pts = t.cards.reduce((sum, [, c]) => sum + cardPoints(c, trump), 0) + (i === 7 ? 10 : 0);
        html += `<div class="trick-row"><div class="meta">Pli ${i + 1}</div>
          ${t.cards.map(([s, c], k) => {
            const step = plays[i * 4 + k];
            const adv = step && step.advice && step.advice.gap >= 1
              ? `<div class="advice">Règles : ${actionText(step.advice.best)} (${num(step.advice.gap)})</div>` : "";
            return `<div class="play ${t.winner === s ? "win" : ""}">${cardHtml(c, trump, "", false)}
              <span class="${teamCls(s)}">${esc(names[s])}</span>${adv}</div>`;
          }).join("")}
          <div class="meta">Gagné par <b class="${teamCls(t.winner)}">${esc(names[t.winner])}</b><br>${pts} points</div></div>`;
      });
      html += `</div>`;
    }
    content().innerHTML = html;
    $("review-back").onclick = () => renderDeals();
  }

  // ---------------------------------------------------------------- avancement

  async function renderRoadmap() {
    const rows = await api("/api/labo/roadmap");
    const label = { termine: "terminé", en_cours: "en cours", a_venir: "à venir" };
    content().innerHTML = `<h2>Avancement du projet</h2>
      <ul class="roadmap">${rows.map((r) => `<li><span class="ph">${esc(r.phase)}</span>${esc(r.title)}
        <span class="chip ${r.status}">${label[r.status]}</span></li>`).join("")}</ul>`;
  }

  for (const b of document.querySelectorAll(".labo-nav .sub")) b.onclick = () => show(b.dataset.sub);
  $("humans-only").onchange = () => show(sub);

  window.labo = { open: () => show(sub) };
})();
