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
  let prefs = { bot: "hybride_apprise", dealer: 3 }; // donneur 3 : le bot parle en premier
  // Le moteur veut le donneur ; on demande plutôt le 1er joueur à parler (celui qui suit le donneur).
  const firstOf = (dealer) => (dealer + 1) % 4;

  function fresh() {
    st = { bot: prefs.bot, dealer: prefs.dealer, hand5: [], turned: null, rest: [], actions: [], shown: {},
      scores: prefs.scores || [0, 0], pot: 0 };
    view = null; error = ""; picking = []; showFor = null;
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
    } else {
      view = null;
    }
    draw();
  }

  /** Toutes les cartes déjà connues (qu'on ne peut plus choisir pour un autre joueur). */
  function seenCards() {
    const s = new Set([...st.hand5, ...st.rest]);
    if (st.turned !== null) s.add(st.turned);
    for (const [, a] of st.actions) if (a < 32) s.add(a);
    for (const cards of Object.values(st.shown)) for (const c of cards) s.add(c);
    return s;
  }

  function picker(disabled, selected, trump) {
    let html = `<div class="cs-picker">`;
    for (let s = 0; s < 4; s++) {
      html += `<div class="cs-suit">${[...Array(8).keys()].map((r) => {
        const c = s * 8 + r;
        const cls = [disabled.has(c) ? "cs-off" : "cs-pick", selected.includes(c) ? "cs-selected" : ""].join(" ");
        return cardHtml(c, trump, cls);
      }).join("")}</div>`;
    }
    return html + `</div>`;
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
      step = `<h3>Donne terminée</h3><p>${{ reussi: "Contrat réussi", dedans: "Dedans", litige: "Litige", capot: "Capot", redistribution: "Tout le monde a passé : on redistribue" }[o.kind] || o.kind}
        · équipe du bot <b>${o.points[0]}</b>, adversaires <b>${o.points[1]}</b></p>`;
    } else if (showFor !== null) {
      step = `<h3>Cartes montrées en annonce par ${esc(NAMES[showFor])}</h3>
        <p class="explain">Cliquez les cartes de son annonce (tierce, cinquante…), puis validez.</p>
        ${picker(new Set([...seen].filter((c) => !(st.shown[showFor] || []).includes(c))), picking, trump)}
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
        <label title="Score de la partie avant cette donne (utile au bot « prise selon le score »)">Score bot
          <input type="number" id="cs-s0" min="0" max="2000" step="10" value="${st.scores[0]}" style="width:70px"></label>
        <label>adversaires <input type="number" id="cs-s1" min="0" max="2000" step="10" value="${st.scores[1]}" style="width:70px"></label>
        <label>litige <input type="number" id="cs-pot" min="0" max="500" step="10" value="${st.pot}" style="width:60px"></label>
        <button class="ghost" id="cs-undo">↶ Annuler la dernière saisie</button>
        <button class="ghost" id="cs-new">Nouvelle donne</button>
      </div>
      <p class="explain">Le bot joue une vraie partie : renseignez ce qu'il voit, il dit ce qu'il fait. Places dans l'ordre du jeu :
        le bot, puis l'adversaire qui joue après lui, son partenaire, et l'adversaire qui joue avant lui.
        ${st.actions.length ? "" : "Le bot et le 1er joueur (celui qui parle en premier) se choisissent avant la première enchère."}</p>
      <div class="cs-main">
        <div class="cs-step">${step}</div>
        <div class="cs-side">
          ${handNow.length ? `<div><b>Main du bot</b><div class="cs-hand">${sortHand(handNow, trump).map((c) => cardHtml(c, trump, "", true)).join("")}</div></div>` : ""}
          ${st.turned !== null ? `<div><b>Carte retournée</b> ${cardHtml(st.turned, trump, "", true)}
            ${view && view.taker !== null && view.taker !== undefined ? `<span class="muted">· preneur : ${esc(NAMES[view.taker])}, atout ${SUITS[view.trump]}</span>` : ""}</div>` : ""}
          ${trickHtml()}
          ${view && view.phase === "jeu" && !view.need_rest ? `<div class="cs-buttons"><span class="muted">Annonce d'un autre joueur :</span>
            ${[1, 2, 3].map((p) => `<button class="ghost small" data-show="${p}">${esc(SHORT[p])}${st.shown[p] ? " ✓" : ""}</button>`).join("")}</div>` : ""}
          ${historyHtml()}
        </div>
      </div>`;

    $("cs-bot").onchange = (e) => { prefs.bot = st.bot = e.target.value; refresh(); };
    $("cs-dealer").onchange = (e) => { prefs.dealer = st.dealer = (+e.target.value + 3) % 4; refresh(); };
    $("cs-dealer").disabled = st.actions.length > 0;
    $("cs-new").onclick = () => { fresh(); draw(); };
    const scoreChange = () => {
      st.scores = [Math.max(0, +$("cs-s0").value || 0), Math.max(0, +$("cs-s1").value || 0)];
      st.pot = Math.max(0, +$("cs-pot").value || 0);
      prefs.scores = st.scores;
      refresh();
    };
    for (const id of ["cs-s0", "cs-s1", "cs-pot"]) $(id).onchange = scoreChange;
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
        fresh();
      }
      draw();
    },
  };
})();
