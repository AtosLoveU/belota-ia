// Le conseiller : faire jouer un bot dans une vraie partie. On renseigne ce que le bot voit
// (ses cartes, la carte retournée, ce que font les autres) ; il dit ce qu'il joue.
// Tout l'état est ici, dans la page : à chaque changement, le serveur rejoue la donne et répond.
(() => {
  const $ = (id) => document.getElementById(id);
  const root = () => $("conseil");
  const NAMES = ["Le bot", "Adversaire (joue après le bot)", "Partenaire", "Adversaire (joue avant le bot)"];
  const SHORT = ["Bot", "Adv. après", "Partenaire", "Adv. avant"];
  const TEAM = (s) => (s % 2 === 0 ? "team-a-text" : "team-b-text");

  let bots = null;
  let st = null;      // ce qui a été renseigné
  let view = null;    // réponse du serveur
  let error = "";
  let picking = [];   // cartes en cours de sélection (5 premières, cartes reçues, cartes montrées)
  let showFor = null; // joueur dont on renseigne les cartes montrées en annonce
  let prefs = { bot: "hybride_apprise", dealer: 3, margin: 0, variant: "belote.com" }; // donneur 3 : le bot parle en premier
  // Règles de la partie : écarts aux règles du projet (voir variantes.py).
  const VARIANTS = {
    "belote.com": { label: "belote.com", rules: { declarations_count_for_contract: false, tie_nobody_scores: true },
      title: "Les annonces ne comptent pas pour réussir le contrat ; à égalité d'annonces, personne ne marque" },
    projet: { label: "du projet", rules: {}, title: "Les annonces comptent pour réussir le contrat" },
  };
  const TARGET = 501;
  // La partie en cours : score (équipe du bot, adversaires), points en litige, donnes jouées.
  let match = null;
  const newMatch = () => ({ scores: [0, 0], pot: 0, deals: [], winner: null, id: null });
  // Conseils donnés pendant la donne ({n° de l'action: {action, values}}) et enregistrement de la
  // donne finie (pour la revoir dans Laboratoire › Revoir les parties).
  let advices = {};
  // Enregistrement de chaque donne ({key, deal_id} ; key = ses actions), rangé avec la donne : une
  // donne recommencée garde le sien, et son dernier état est enregistré même après.
  const savedOf = new WeakMap();
  let saveError = "";
  // Ordre des couleurs dans la grille : trèfle, cœur, pique, carreau.
  const PICK_ORDER = [3, 1, 0, 2];
  // Le moteur veut le donneur ; on demande plutôt le 1er joueur à parler (celui qui suit le donneur).
  const firstOf = (dealer) => (dealer + 1) % 4;

  function fresh() {
    st = { bot: prefs.bot, dealer: prefs.dealer, margin: prefs.margin, rules: { ...VARIANTS[prefs.variant].rules },
      hand5: [], turned: null, rest: [], actions: [], shown: {},
      scores: match ? [...match.scores] : [0, 0], pot: match ? match.pot : 0 };
    view = null; error = ""; picking = []; showFor = null;
    advices = {}; saveError = "";
  }

  /** Enregistre la donne, au fil de la saisie : terminée, ou inachevée dès que le bot a pris une
   * décision (pour la revoir même si on la recommence avant la fin). Chaque enregistrement remplace
   * le précédent de la même donne. Les enregistrements passent l'un après l'autre (file d'attente). */
  let saving = Promise.resolve();
  function save() {
    const cur = st;
    const m = match; // (la partie peut changer avant que l'enregistrement passe)
    const o = view.outcome;
    if (!o && !(savedOf.has(cur) || cur.actions.some(([s]) => s === 0))) return; // rien d'intéressant à revoir
    const next = o ? after(o) : { scores: null, winner: null };
    const kept = Object.fromEntries(Object.entries(advices).filter(([n]) => +n < cur.actions.length));
    const body = { state: JSON.parse(JSON.stringify(cur)), advices: kept, number: match.deals.length + 1,
      scores: next.scores, winner: next.winner };
    const key = JSON.stringify([cur.actions, cur.rest, cur.shown]);
    saving = saving.then(async () => {
      const saved = savedOf.get(cur);
      if (saved && saved.key === key) return; // déjà enregistrée dans cet état
      try {
        const r = await api("/api/conseil/enregistrer", { ...body, match_id: m.id, deal_id: saved ? saved.deal_id : null });
        m.id = r.match_id;
        savedOf.set(cur, { key, deal_id: r.deal_id });
        if (cur === st) saveError = "";
      } catch (e) { if (cur === st) saveError = e.message; }
      if (o) draw();
    });
  }

  async function api(path, body) {
    const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
    if (!r.ok) {
      let msg = r.statusText;
      try { msg = (await r.json()).detail || msg; } catch (e) { /* réponse non JSON */ }
      throw new Error(msg);
    }
    return r.json();
  }

  async function refresh() {
    if (st.hand5.length === 5 && st.turned !== null) {
      try { view = await api("/api/conseil", st); error = ""; } catch (e) { error = e.message; }
      if (view && !error && view.advice) advices[st.actions.length] = { action: view.advice.action, values: view.advice.values };
    } else {
      view = null;
    }
    draw();
    if (view && !error) save();
  }

  /** Toutes les cartes déjà connues (qu'on ne peut plus choisir pour un autre joueur). */
  function seenCards() {
    const s = new Set([...st.hand5, ...st.rest]);
    if (st.turned !== null) s.add(st.turned);
    for (const [, a] of st.actions) if (a < 32) s.add(a);
    for (const cards of Object.values(st.shown)) for (const c of cards) s.add(c);
    return s;
  }

  /** Main triée : l'atout d'abord, puis trèfle, cœur, pique, carreau. */
  function handSort(cards, trump) {
    const order = trump === null || trump === undefined ? PICK_ORDER : [trump, ...PICK_ORDER.filter((x) => x !== trump)];
    return order.flatMap((su) => sortHand(cards.filter((c) => suitOf(c) === su), trump));
  }

  function picker(disabled, selected, trump) {
    let html = `<div class="cs-picker">`;
    for (const s of PICK_ORDER) {
      html += `<div class="cs-suit">${[...Array(8).keys()].map((r) => {
        const c = s * 8 + r;
        const cls = [disabled.has(c) ? "cs-off" : "cs-pick", selected.includes(c) ? "cs-selected" : ""].join(" ");
        return cardHtml(c, trump, cls);
      }).join("")}</div>`;
    }
    return html + `</div>`;
  }

  const signed = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(Math.round(v));
  /** Les notes du bot : écart de points espéré pour son équipe, pour chaque choix (les 5 meilleurs). */
  function valuesHtml(values, chosen) {
    if (!values || values.length < 2) return "";
    const mine = values.find(([a]) => a === chosen);
    const natural = mine && mine[1] < values[0][1]
      ? `<br>Moins d'un point d'écart : c'est du hasard, le bot joue la carte la plus naturelle.` : "";
    return `<div class="cs-values muted" title="Écart de points espéré pour l'équipe du bot à la fin de la donne, selon le bot">Notes du bot :
      ${values.slice(0, 5).map(([a, v]) => `${esc(actionName(a))} <b>${signed(v)}</b>`).join(" · ")}${natural}</div>`;
  }

  const actionName = (a) => (a >= 32 ? { 32: "passe", 33: "prend", 34: "prend à ♠", 35: "prend à ♥", 36: "prend à ♦", 37: "prend à ♣", 38: "annonce", 39: "n'annonce pas" }[a]
    : RANKS[rankOf(a)] + SUITS[suitOf(a)]);

  function historyHtml() {
    if (!st.actions.length) return "";
    return `<div class="cs-history"><b>Déroulé</b><ol>${st.actions.map(([s, a]) =>
      `<li><span class="${TEAM(s)}">${esc(SHORT[s])}</span> : ${esc(actionName(a))}</li>`).join("")}</ol></div>`;
  }

  function trickHtml() {
    if (!view || view.phase !== "jeu") return "";
    const trump = view.trump;
    const cards = (view.current_trick && view.current_trick.cards) || [];
    const rows = cards.map(([p, c]) => `<div class="cs-played"><span class="${TEAM(p)}">${esc(SHORT[p])}</span>${cardHtml(c, trump, "", true)}</div>`).join("");
    const done = (view.tricks || []).length;
    return `<div class="cs-trick"><b>Pli ${done + 1} / 8</b>${rows || `<span class="muted"> · pas encore de carte</span>`}</div>`;
  }

  function draw() {
    if (!bots) return;
    const trump = view ? view.trump : null;
    let step = "";
    const seen = seenCards();

    if (st.hand5.length < 5) {
      step = `<h3>1. Les 5 premières cartes du bot</h3><p class="explain">Cliquez ses 5 cartes (${st.hand5.length} / 5).</p>
        ${picker(new Set(), st.hand5, null)}`;
    } else if (st.turned === null) {
      step = `<h3>2. La carte retournée</h3>${picker(new Set(st.hand5), [], null)}`;
    } else if (error) {
      step = `<div class="cs-error">${esc(error)}</div>`;
    } else if (!view) {
      step = `<p class="muted">…</p>`;
    } else if (view.outcome) {
      const o = view.outcome;
      const next = after(o);
      step = `<h3>Donne terminée</h3><p>${{ reussi: "Contrat réussi", dedans: "Dedans", litige: "Litige (points mis en attente)", capot: "Capot", redistribution: "Tout le monde a passé : on redistribue" }[o.kind] || o.kind}
        · équipe du bot <b>+${o.points[0]}</b>, adversaires <b>+${o.points[1]}</b></p>
        <p>Score de la partie après cette donne : <b>${next.scores[0]}</b> – <b>${next.scores[1]}</b>${next.pot ? ` · ${next.pot} points en litige` : ""}</p>
        <p class="muted">${saveError ? `Donne non enregistrée : ${esc(saveError)}` : savedOf.has(st) && savedOf.get(st).key === JSON.stringify([st.actions, st.rest, st.shown]) ? "Donne enregistrée : à revoir dans Laboratoire › Revoir les parties, avec les conseils du bot." : "Enregistrement…"}</p>
        ${next.winner !== null ? `<p class="cs-advice">${next.winner === 0 ? "L'équipe du bot gagne la partie !" : "Les adversaires gagnent la partie."}</p>
          <div class="cs-buttons"><button class="primary" id="cs-new-match">Nouvelle partie</button></div>`
          : `<div class="cs-buttons"><button class="primary" id="cs-next">Donne suivante</button>
             <span class="muted">${esc(NAMES[(st.dealer + 2) % 4])} commencera</span></div>`}`;
    } else if (showFor !== null) {
      // Ses propres cartes restent cliquables : celles qu'il a déjà jouées (annonce renseignée en
      // retard), la carte retournée s'il a pris, et celles déjà montrées.
      const his = new Set([...(st.shown[showFor] || []), ...st.actions.filter(([s, a]) => s === showFor && a < 32).map(([, a]) => a)]);
      if (view && view.taker === showFor && st.turned !== null) his.add(st.turned);
      step = `<h3>Cartes montrées en annonce par ${esc(NAMES[showFor])}</h3>
        <p class="explain">Cliquez les cartes de son annonce (tierce, cinquante…), puis validez. Ses cartes déjà jouées
          peuvent être choisies aussi.</p>
        ${picker(new Set([...seen].filter((c) => !his.has(c))), picking, trump)}
        <div class="cs-buttons"><button class="primary" id="cs-show-ok">Valider</button><button class="ghost" id="cs-show-cancel">Annuler</button></div>`;
    } else if (view.need_rest) {
      const n = view.rest_count;
      step = `<h3>3. Les cartes reçues par le bot</h3><p class="explain">${view.taker === 0 ? "Le bot a pris : il reçoit la carte retournée et" : "Il reçoit"}
        ${n} autres cartes. Cliquez-les (${picking.length} / ${n}).</p>${picker(seen, picking, trump)}`;
    } else if (view.to_play === 0) {
      const adv = view.advice;
      const others = view.legal.filter((a) => a !== adv.action);
      step = `<h3>À vous de jouer pour le bot</h3>
        <div class="cs-advice">Le bot ${view.phase === "jeu" && adv.action < 32 ? "joue" : ""} <b>${esc(adv.action < 32 ? RANKS[rankOf(adv.action)] + SUITS[suitOf(adv.action)] : adv.name)}</b>
          ${adv.action < 32 ? cardHtml(adv.action, trump) : ""}</div>
        ${valuesHtml(adv.values, adv.action)}
        <div class="cs-buttons"><button class="primary" data-act="${adv.action}">C'est fait</button>
          ${others.length ? `<span class="muted">Il a fait autre chose :</span>${others.map((a) => `<button class="ghost small" data-act="${a}">${esc(actionName(a))}</button>`).join("")}` : ""}</div>`;
    } else if (view.phase !== "jeu") {
      step = `<h3>Enchère de ${esc(NAMES[view.to_play])}</h3>
        <div class="cs-buttons">${view.legal.map((a) => `<button class="${a === 32 ? "ghost" : "primary"}" data-act="${a}">${esc(actionName(a))}</button>`).join("")}</div>`;
    } else {
      // Cartes déjà connues de ce joueur et pas encore jouées : ses cartes montrées en annonce, et
      // la carte retournée s'il a pris. Elles restent cliquables pour lui.
      const p = view.to_play;
      const his = new Set(st.shown[p] || []);
      if (view.taker === p && st.turned !== null) his.add(st.turned);
      const played = new Set(st.actions.filter(([, a]) => a < 32).map(([, a]) => a));
      step = `<h3>Carte jouée par <span class="${TEAM(p)}">${esc(NAMES[p])}</span></h3>
        ${picker(new Set([...seen].filter((c) => !his.has(c) || played.has(c))), [], trump)}`;
    }

    // Main du bot : seulement ce qu'on sait vraiment (avant la saisie des cartes reçues, la donne
    // reconstruite en contient d'inventées).
    const handNow = view && !error && !view.need_rest ? view.hand
      : st.hand5.concat(view && view.need_rest && view.taker === 0 ? [st.turned] : []);
    root().innerHTML = `
      <div class="cs-top">
        <h2>Conseiller</h2>
        <label>Bot <select id="cs-bot">${bots.map((b) => `<option value="${esc(b.key)}" ${b.key === st.bot ? "selected" : ""}>${esc(b.label)}</option>`).join("")}</select></label>
        <label>1er joueur <select id="cs-dealer" title="Le joueur qui parle en premier aux enchères (et joue la première carte)">${NAMES.map((n, i) =>
          `<option value="${i}" ${i === firstOf(st.dealer) ? "selected" : ""}>${esc(n)}</option>`).join("")}</select></label>
        <label title="${esc(VARIANTS[prefs.variant].title)}">Règles
          <select id="cs-rules">${Object.entries(VARIANTS).map(([k, v]) => `<option value="${k}" ${k === prefs.variant ? "selected" : ""}>${esc(v.label)}</option>`).join("")}</select></label>
        <label title="Points d'avance exigés pour prendre plutôt que passer (bots à prise apprise). 0 : le bot prend dès que prendre vaut mieux en moyenne ; plus haut : il prend moins souvent. Réglage mesuré sur vos parties enregistrées : GUIDE 6.20.">Prudence à la prise
          <select id="cs-margin">${[0, 10, 20, 30].map((m) => `<option value="${m}" ${m === (st.margin || 0) ? "selected" : ""}>${m ? `${m} points` : "aucune"}</option>`).join("")}</select></label>
        <button class="ghost" id="cs-undo">↶ Annuler la dernière saisie</button>
        <button class="ghost" id="cs-new" title="Recommencer la donne en cours (le score de la partie ne change pas)">Recommencer la donne</button>
        <button class="ghost" id="cs-restart" title="Remettre le score à 0">Nouvelle partie</button>
      </div>
      <div class="cs-score">Partie en ${TARGET} · donne ${match.deals.length + 1} · <span class="team-a-text">équipe du bot ${match.scores[0]}</span>
        – <span class="team-b-text">adversaires ${match.scores[1]}</span>${match.pot ? ` · ${match.pot} points en litige` : ""}
        ${match.deals.length ? `<span class="muted"> · ${match.deals.map((d, i) => `d${i + 1} : ${d.points[0]}–${d.points[1]}`).join(", ")}</span>` : ""}
        ${savedOf.has(st) && !(view && view.outcome) ? `<span class="muted" title="Même si vous la recommencez avant la fin, elle reste dans Laboratoire › Revoir les parties (« Inachevée »)."> · donne enregistrée au fil de la saisie</span>` : ""}</div>
      <p class="explain">Le bot joue une vraie partie : renseignez ce qu'il voit, il dit ce qu'il fait. Places dans l'ordre du jeu :
        le bot, puis l'adversaire qui joue après lui, son partenaire, et l'adversaire qui joue avant lui.
        ${st.actions.length ? "" : "Le bot et le 1er joueur (celui qui parle en premier) se choisissent avant la première enchère."}</p>
      <div class="cs-main">
        <div class="cs-step">${step}</div>
        <div class="cs-side">
          ${handNow.length ? `<div><b>Main du bot</b><div class="cs-hand">${handSort(handNow, trump).map((c) => cardHtml(c, trump, "", true)).join("")}</div></div>` : ""}
          ${st.turned !== null ? `<div><b>Carte retournée</b> ${cardHtml(st.turned, trump, "", true)}
            ${view && view.taker !== null && view.taker !== undefined ? `<span class="muted">· preneur : ${esc(NAMES[view.taker])}, atout ${SUITS[view.trump]}</span>` : ""}</div>` : ""}
          ${trickHtml()}
          ${view && view.phase === "jeu" && !view.need_rest ? `<div class="cs-buttons"><span class="muted">Annonce d'un autre joueur :</span>
            ${[1, 2, 3].map((p) => `<button class="ghost small" data-show="${p}">${esc(SHORT[p])}${st.shown[p] ? " ✓" : ""}</button>`).join("")}</div>` : ""}
          ${historyHtml()}
        </div>
      </div>`;

    $("cs-bot").onchange = (e) => { prefs.bot = st.bot = e.target.value; refresh(); };
    $("cs-margin").onchange = (e) => { prefs.margin = st.margin = +e.target.value; refresh(); };
    $("cs-rules").onchange = (e) => { prefs.variant = e.target.value; st.rules = { ...VARIANTS[prefs.variant].rules }; refresh(); };
    $("cs-dealer").onchange = (e) => { prefs.dealer = st.dealer = (+e.target.value + 3) % 4; refresh(); };
    $("cs-dealer").disabled = st.actions.length > 0;
    $("cs-new").onclick = () => { fresh(); draw(); };
    if ($("cs-next")) $("cs-next").onclick = nextDeal;
    $("cs-restart").onclick = () => {
      if (!match.deals.length || window.confirm("Recommencer une nouvelle partie (score à 0) ?")) { match = newMatch(); fresh(); draw(); }
    };
    if ($("cs-new-match")) $("cs-new-match").onclick = () => { match = newMatch(); fresh(); draw(); };
    $("cs-undo").onclick = undo;
    for (const el of root().querySelectorAll(".cs-step .card.cs-pick")) el.onclick = () => pick(+el.dataset.card);
    for (const el of root().querySelectorAll("[data-act]")) el.onclick = () => act(+el.dataset.act);
    for (const el of root().querySelectorAll("[data-show]")) el.onclick = () => { showFor = +el.dataset.show; picking = [...(st.shown[showFor] || [])]; draw(); };
    if ($("cs-show-ok")) $("cs-show-ok").onclick = () => {
      if (picking.length) st.shown[showFor] = [...picking]; else delete st.shown[showFor];
      showFor = null; picking = []; refresh();
    };
    if ($("cs-show-cancel")) $("cs-show-cancel").onclick = () => { showFor = null; picking = []; draw(); };
  }

  /** Score de la partie après une donne (mêmes règles que le moteur : litige reporté, 501). */
  function after(o) {
    const scores = [match.scores[0] + o.points[0], match.scores[1] + o.points[1]];
    let pot = match.pot;
    if (o.kind === "litige") pot += o.litige_points || 0;
    else if (o.kind !== "redistribution" && o.points[0] !== o.points[1]) {
      scores[o.points[0] > o.points[1] ? 0 : 1] += pot;
      pot = 0;
    }
    const [a, b] = scores;
    const winner = (a >= TARGET || b >= TARGET) && a !== b ? (a > b ? 0 : 1) : null;
    return { scores, pot, winner };
  }

  /** Donne suivante : le score est mis à jour, et le joueur suivant commence. */
  function nextDeal() {
    const o = view.outcome;
    const next = after(o);
    match.deals.push({ points: o.points, kind: o.kind });
    match.scores = next.scores; match.pot = next.pot; match.winner = next.winner;
    prefs.dealer = (st.dealer + 1) % 4;
    fresh();
    draw();
  }

  function toggle(list, c) {
    const i = list.indexOf(c);
    if (i >= 0) list.splice(i, 1); else list.push(c);
  }

  function pick(c) {
    if (st.hand5.length < 5) {
      toggle(st.hand5, c);
      if (st.hand5.length === 5) refresh(); else draw();
    } else if (st.turned === null) {
      st.turned = c; refresh();
    } else if (showFor !== null) {
      toggle(picking, c); draw();
    } else if (view && view.need_rest) {
      toggle(picking, c);
      if (picking.length === view.rest_count) { st.rest = [...picking]; picking = []; refresh(); } else draw();
    } else if (view && view.phase === "jeu" && view.to_play !== 0) {
      act(c);
    }
  }

  function act(a) {
    st.actions.push([view.to_play, a]);
    refresh();
  }

  /** Annule la dernière saisie : action, cartes reçues, carte retournée, puis les 5 cartes. */
  function undo() {
    error = "";
    if (showFor !== null) { showFor = null; picking = []; }
    else if (picking.length) picking = [];
    else if (st.actions.length) {
      const [, a] = st.actions[st.actions.length - 1];
      const taking = a === 33 || (a >= 34 && a <= 37);
      // Les cartes reçues ont été saisies juste après la prise : on les retire avec elle.
      if (taking && st.rest.length) st.rest = [];
      else st.actions.pop();
    } else if (st.rest.length) st.rest = [];
    else if (st.turned !== null) st.turned = null;
    else st.hand5.pop();
    refresh();
  }

  window.conseil = {
    open: async () => {
      if (!bots) {
        try { bots = await api("/api/conseil/bots"); } catch (e) { bots = []; }
        if (!bots.some((b) => b.key === prefs.bot)) prefs.bot = bots.length ? bots[0].key : "regles";
        match = newMatch();
        fresh();
      }
      draw();
    },
  };
})();
