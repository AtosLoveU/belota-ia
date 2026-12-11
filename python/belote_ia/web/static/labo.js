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

  /** Champ de formulaire avec étiquette et aide. */
  function field(id, label, input, help) {
    return `<label class="tf" title="${esc(help || "")}"><span>${label}</span>${input}${help ? `<small>${esc(help)}</small>` : ""}</label>`;
  }
  const numInput = (id, value, min, max, step) =>
    `<input type="number" id="${id}" value="${value}" min="${min}" max="${max}" step="${step || 1}">`;

  async function renderTraining() {
    trainData = await api("/api/labo/neural");
    const t = trainData;
    const cpu = t.cpu_count;
    const hasRl = t.models.some((m) => m.stem === "reseau_rl");
    const startOptions = [
      ...t.models.map((m) => `<option value="${esc(m.stem)}" ${m.stem === (hasRl ? "reseau_rl" : "reseau") ? "selected" : ""}>${esc(m.label)}</option>`),
      ...t.versions.slice(0, 30).map((m) => `<option value="${esc(m.stem)}">${esc(m.label)}</option>`),
      `<option value="(nouveau)">Nouveau réseau (vide)</option>`,
    ].join("");
    const hw = `Processeur : <b>${esc(t.cpu)}</b> · ` + (t.torch
      ? `${t.cuda ? `carte graphique : <b>${esc(t.gpu)}</b>` : "<b>aucune carte graphique détectée</b> (calcul sur le processeur)"} · PyTorch ${esc(t.torch_version || "")}`
      : `<b>PyTorch n'est pas installé</b> : seule la génération des données est possible (voir le guide).`);
    const coresHelp = t.cpu_known
      ? `Ce PC : ${t.p_cores} cœurs P (rapides) + ${t.e_cores} cœurs E (plus lents) = ${cpu} fils. Au-delà de ${t.p_cores + t.e_cores}, chaque fil en plus n'apporte qu'environ 20 %. Pour jouer en même temps, laisser 2 ou 3 fils libres.`
      : "Moins de cœurs = PC plus utilisable pendant ce temps, mais plus lent.";

    content().innerHTML = `
      <h2>Entraîner les réseaux de neurones</h2>
      <p class="explain">${hw}</p>
      <div class="calib" id="calib-line"></div>
      <div id="job-panel"></div>
      <div class="train-steps">
        <div class="train-card">
          <h3>1. Générer des données</h3>
          <p class="explain">Le bot PIMC joue et on enregistre ses décisions : c'est la matière de l'imitation. Le plus long : utilise plusieurs cœurs.</p>
          ${field("dg-deals", "Nombre de donnes", numInput("dg-deals", 20000, 10, 2000000, 1000), "Plus il y en a, mieux le réseau imite (rendement décroissant après ~50 000).")}
          ${field("dg-workers", "Cœurs utilisés", numInput("dg-workers", Math.max(1, cpu - 1), 1, cpu), coresHelp)}
          ${field("dg-worlds", "Mondes du PIMC", numInput("dg-worlds", 24, 2, 256), "Qualité du professeur : plus = meilleur mais plus lent.")}
          ${field("dg-dataset", "Nom du jeu de données", `<input id="dg-dataset" value="imitation" maxlength="40">`, "Un même nom ajoute les nouvelles donnes aux anciennes.")}
          <div class="est" id="est-datagen"></div>
          <button class="primary" data-start="datagen">Lancer la génération</button>
        </div>
        <div class="train-card">
          <h3>2. Imitation</h3>
          <p class="explain">Le réseau apprend à reproduire les choix du PIMC. Utilise la carte graphique si elle est disponible.</p>
          <div class="tf"><span>Jeux de données</span><div id="tr-datasets" class="checks">${t.datasets.map((d) =>
            `<label><input type="checkbox" value="${esc(d.name)}" checked> ${esc(d.name)} <small>(${d.decisions.toLocaleString("fr-FR")} décisions)</small></label>`).join("") || `<small>Aucun : lancer d'abord l'étape 1.</small>`}</div></div>
          ${field("tr-epochs", "Époques", numInput("tr-epochs", 15, 1, 500), "Nombre de passages sur toutes les données.")}
          ${field("tr-batch", "Taille des lots", numInput("tr-batch", 1024, 64, 16384, 64), "Décisions traitées ensemble à chaque pas.")}
          ${field("tr-lr", "Vitesse d'apprentissage", numInput("tr-lr", 0.001, 0.00001, 0.1, 0.0001), "Trop haute : instable ; trop basse : lent.")}
          ${field("tr-hidden", "Taille du réseau", numInput("tr-hidden", 512, 64, 4096, 64), "Neurones par couche. Plus grand = plus de capacité, plus lent.")}
          ${field("tr-device", "Appareil", `<select id="tr-device"><option value="auto">automatique</option><option value="cuda">carte graphique</option><option value="cpu">processeur</option></select>`, "")}
          ${field("tr-name", "Nom du réseau produit", `<input id="tr-name" value="reseau" maxlength="40">`, "« reseau » = Réseau (imitation). Un autre nom crée un nouveau bot.")}
          <div class="est" id="est-train"></div>
          <button class="primary" data-start="train" ${t.torch ? "" : "disabled"}>Lancer l'imitation</button>
        </div>
        <div class="train-card">
          <h3>3. Renforcement</h3>
          <p class="explain">Le réseau progresse en jouant, avec et contre des faux humains et ses anciennes versions.</p>
          ${field("sp-start", "Réseau de départ", `<select id="sp-start">${startOptions}</select>`, "Choisir le dernier réseau de renforcement pour continuer un entraînement.")}
          ${field("sp-iterations", "Itérations", numInput("sp-iterations", 300, 1, 100000, 10), "Chaque itération = jouer un paquet de donnes puis s'ajuster.")}
          ${field("sp-deals", "Donnes par itération", numInput("sp-deals", 512, 32, 8192, 32), "")}
          ${field("sp-human", "Part avec partenaire faux humain", numInput("sp-human", 0.5, 0, 1, 0.05), "0,5 = une donne sur deux avec un faux humain comme partenaire.")}
          ${field("sp-lr", "Vitesse d'apprentissage", numInput("sp-lr", 0.0003, 0.000001, 0.01, 0.0001), "")}
          ${field("sp-entropy", "Exploration", numInput("sp-entropy", 0.01, 0, 0.2, 0.005), "Plus haut = le réseau essaie davantage de coups différents.")}
          ${field("sp-eval-every", "Évaluer toutes les … itérations", numInput("sp-eval-every", 10, 1, 10000), "")}
          ${field("sp-eval-deals", "Donnes par évaluation", numInput("sp-eval-deals", 200, 10, 5000, 10), "Plus = évaluation plus précise mais plus longue.")}
          ${field("sp-name", "Nom du réseau produit", `<input id="sp-name" value="reseau_rl" maxlength="40">`, "« reseau_rl » = Réseau (renforcement).")}
          <div class="est" id="est-selfplay"></div>
          <button class="primary" data-start="selfplay" ${t.torch ? "" : "disabled"}>Lancer le renforcement</button>
        </div>
      </div>
      <div id="train-lists"></div>
      <div id="train-charts"></div>`;

    for (const b of content().querySelectorAll("button[data-start]")) b.onclick = () => startJob(b.dataset.start);
    for (const kind of ["datagen", "train", "selfplay"]) {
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
    if (kind === "datagen") return { deals: +v("dg-deals"), workers: +v("dg-workers"), worlds: +v("dg-worlds"), dataset: v("dg-dataset") };
    if (kind === "train") return {
      datasets: [...document.querySelectorAll("#tr-datasets input:checked")].map((x) => x.value),
      epochs: +v("tr-epochs"), batch: +v("tr-batch"), lr: +v("tr-lr"), hidden: +v("tr-hidden"), device: v("tr-device"), name: v("tr-name"),
    };
    return {
      start: v("sp-start"), iterations: +v("sp-iterations"), deals: +v("sp-deals"), human_partner: +v("sp-human"),
      lr: +v("sp-lr"), entropy: +v("sp-entropy"), eval_every: +v("sp-eval-every"), eval_deals: +v("sp-eval-deals"), name: v("sp-name"),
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
      <div class="job-times">${job.total ? `${Math.round(pct)} % · ` : ""}écoulé ${fmtDuration(job.elapsed ?? job.since)}
        ${running ? ` · reste ~${fmtDuration(eta)}` : ""}${job.estimate ? ` · estimé au départ ${fmtDuration(job.estimate)}` : ""}</div>
      ${running ? `<div class="job-buttons"><button id="job-stop">Arrêter proprement</button>
        <button class="ghost" id="job-kill" title="À utiliser seulement si l'arrêt propre ne répond pas">Forcer l'arrêt</button></div>` : ""}
      ${job.log_tail ? `<details><summary>Voir le message d'erreur</summary><pre>${esc(job.log_tail)}</pre></details>` : ""}
    </div>`;
    if ($("job-stop")) $("job-stop").onclick = () => api("/api/labo/neural/stop", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    if ($("job-kill")) $("job-kill").onclick = () => api("/api/labo/neural/stop", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ force: true }) });
  }

  function renderTrainLists() {
    const t = trainData;
    const el = $("train-lists");
    if (!el) return;
    el.innerHTML = `<div class="train-lists">
      <div><h2>Jeux de données</h2>${t.datasets.length ? `<table class="data"><tr><th>Nom</th><th>Décisions</th><th>Fichiers</th><th>Mis à jour</th></tr>
        ${t.datasets.map((d) => `<tr><td>${esc(d.name)}</td><td>${d.decisions.toLocaleString("fr-FR")}</td><td>${d.files}</td><td>${esc(d.updated)}</td></tr>`).join("")}</table>`
        : `<p class="hint">Aucun pour l'instant.</p>`}</div>
      <div><h2>Réseaux</h2>${t.models.length ? `<table class="data"><tr><th>Réseau</th><th>Mis à jour</th></tr>
        ${t.models.map((m) => `<tr><td>${esc(m.label)}</td><td>${esc(m.updated)}</td></tr>`).join("")}</table>
        <p class="explain">${t.versions.length} version(s) datée(s) gardée(s) dans models/versions.</p>` : `<p class="hint">Aucun pour l'instant.</p>`}</div>
    </div>`;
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
      } catch (e) { return; }
      const job = trainData.job;
      renderJobPanel(job);
      const state = job ? (job.running ? "running" : job.state) : null;
      if (job && job.running && job.kind === "selfplay") renderTrainCharts();
      if (lastJobState === "running" && state !== "running") {
        // La tâche vient de finir : nouvelles données, nouveaux réseaux, nouvelles courbes.
        renderTrainLists();
        renderTrainCharts();
        const dsBox = $("tr-datasets");
        if (dsBox) dsBox.innerHTML = trainData.datasets.map((d) =>
          `<label><input type="checkbox" value="${esc(d.name)}" checked> ${esc(d.name)} <small>(${d.decisions.toLocaleString("fr-FR")} décisions)</small></label>`).join("");
        renderCalibLine();
        for (const kind of ["datagen", "train", "selfplay"]) scheduleEstimate(kind);
      }
      lastJobState = state;
      if (job && job.running) pollTimer = setTimeout(tick, 1500);
    };
    if (immediate) await tick(); else pollTimer = setTimeout(tick, 1500);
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
