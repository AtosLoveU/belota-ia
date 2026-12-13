// Interface de jeu Belota.
// Le serveur envoie l'état (ce que voit notre place) par WebSocket ; on l'affiche, et on
// renvoie nos actions (numéros de 0 à 39, comme dans le moteur).

"use strict";

const RANKS = ["7", "8", "9", "10", "V", "D", "R", "A"];
const SUITS = ["♠", "♥", "♦", "♣"];
const SUIT_NAMES = ["pique", "cœur", "carreau", "trèfle"];
const TRUMP_STRENGTH = [0, 1, 6, 4, 7, 2, 3, 5]; // par hauteur : 7 8 9 10 V D R A
const PLAIN_STRENGTH = [0, 1, 2, 6, 3, 4, 5, 7];
const TRUMP_POINTS = [0, 0, 14, 10, 20, 3, 4, 11];
const PLAIN_POINTS = [0, 0, 0, 10, 2, 3, 4, 11];
const PASS = 32, TAKE = 33, TAKE_SUIT = 34, DECL_YES = 38, DECL_NO = 39;
// Position à l'écran selon l'écart avec notre place. On joue dans le sens inverse des
// aiguilles d'une montre : le joueur suivant est à notre droite.
const POS = ["bottom", "right", "top", "left"];
const KIND_LABELS = {
  reussi: "Contrat réussi",
  dedans: "Dedans !",
  litige: "Litige",
  capot: "Capot !",
  redistribution: "Tout le monde a passé : on redistribue",
};

let ws = null;
let lobby = null;
let state = null;
let wantSetup = false;
let watching = false;
let triedRejoin = false;
let overlayHiddenFor = null;
let currentView = "jouer";
let lastEventId = null;
const eventQueue = [];
let bannerTimer = null;

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const suitOf = (c) => Math.floor(c / 8);
const rankOf = (c) => c % 8;
const isRed = (s) => s === 1 || s === 2;
const teamOf = (seat) => seat % 2;
const teamName = (t) => (t === 0 ? "A" : "B");
const has = (v) => v !== null && v !== undefined;
const cardPoints = (c, trump) => (suitOf(c) === trump ? TRUMP_POINTS : PLAIN_POINTS)[rankOf(c)];

function storage(key, value) {
  try {
    if (value === undefined) return sessionStorage.getItem(key);
    if (value === null) sessionStorage.removeItem(key);
    else sessionStorage.setItem(key, value);
  } catch (e) { /* stockage indisponible : on s'en passe */ }
  return null;
}

// ------------------------------------------------------------------ connexion

function connect() {
  const proto = location.protocol === "https:" ? "wss://" : "ws://";
  ws = new WebSocket(proto + location.host + "/ws");
  ws.onmessage = (e) => onMessage(JSON.parse(e.data));
  ws.onclose = () => setTimeout(connect, 1000);
}

function send(msg) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
}

function onMessage(msg) {
  if (msg.type === "lobby") {
    lobby = msg;
    if (has(lobby.you)) storage("seat", String(lobby.you));
    // Après un rechargement de la page, on reprend sa place si elle est libre.
    if (!triedRejoin && lobby.table && !has(lobby.you)) {
      triedRejoin = true;
      const s = storage("seat");
      const seat = s !== null ? lobby.table.seats[+s] : null;
      if (seat && seat.kind === "humain" && !seat.taken) send({ type: "join", seat: +s });
    }
    if (!lobby.table) state = null;
  } else if (msg.type === "state") {
    state = msg;
  } else if (msg.type === "error") {
    toast(msg.message);
  }
  render();
}

function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.classList.remove("hidden");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.add("hidden"), 3000);
}

// ------------------------------------------------------------------ cartes

function cardHtml(c, trump, extra = "", small = false) {
  const s = suitOf(c), r = rankOf(c);
  const face = r >= 4 && r <= 6; // valet, dame, roi
  const center = face ? `<div class="face">${RANKS[r]}</div>` : `<div class="pip">${SUITS[s]}</div>`;
  const cls = ["card", isRed(s) ? "red" : "", small ? "small" : "", s === trump ? "trump" : "", extra].join(" ");
  return `<div class="${cls}" data-card="${c}"><div class="corner">${RANKS[r]}<span>${SUITS[s]}</span></div>${center}</div>`;
}

/** Lettre de l'avatar : « Bot 2 » → « 2 », « Moi » → « M ». */
function initial(name) {
  const words = String(name || "?").trim().split(/\s+/);
  const last = words[words.length - 1];
  return (/^\d+$/.test(last) ? last : words[0].charAt(0)).toUpperCase();
}

function suitOrder(trump) {
  const base = [0, 1, 3, 2]; // alterne noir / rouge
  return has(trump) ? [trump, ...base.filter((s) => s !== trump)] : base;
}

function sortHand(cards, trump) {
  const order = suitOrder(trump);
  const strength = (c) => (suitOf(c) === trump ? TRUMP_STRENGTH : PLAIN_STRENGTH)[rankOf(c)];
  return [...cards].sort((a, b) => order.indexOf(suitOf(a)) - order.indexOf(suitOf(b)) || strength(b) - strength(a));
}

function actionLabel(a) {
  if (a === PASS) return "passe";
  if (a === TAKE) return "prend";
  if (a >= TAKE_SUIT && a < TAKE_SUIT + 4) return "prend à " + SUITS[a - TAKE_SUIT];
  return "";
}

function declarationPoints(kind) {
  if (kind === "tierce") return 20;
  if (kind === "cinquante") return 50;
  if (kind === "cent") return 100;
  if (kind === "carré de V") return 200;
  if (kind === "carré de 9") return 150;
  if (kind.startsWith("carré")) return 100;
  return 0;
}

/** Quelles annonces comptent : l'équipe qui les remporte, et celles qui ne comptent pas.
 *  announced[place] = annonces faites ; revealed = [place, type, cartes] de l'équipe gagnante. */
function declSummary(announced, revealed, names, trump, withCards = true) {
  if (!announced || !announced.some((a) => a.length)) return "";
  const who = (s) => `<b class="${teamOf(s) ? "team-b-text" : "team-a-text"}">${esc(names[s])}</b>`;
  let html;
  if (revealed.length) {
    const team = teamOf(revealed[0][0]);
    html = `<div class="decl-win">L'équipe <b class="${team ? "team-b-text" : "team-a-text"}">${teamName(team)}</b> remporte les annonces</div>` +
      revealed.map(([s, kind, cards]) => `<div class="item">${who(s)} : ${esc(kind)} (${declarationPoints(kind)} pts)
        ${withCards ? `<div class="cards">${cards.map((c) => cardHtml(c, trump, "", true)).join("")}</div>` : ""}</div>`).join("");
    const lost = announced.map((k, s) => [s, k]).filter(([s, k]) => k.length && teamOf(s) !== team);
    if (lost.length) {
      html += `<div class="decl-lost">Ne compte${lost.length > 1 ? "nt" : ""} pas : ${lost.map(([s, k]) => `${who(s)} ${esc(k.join(", "))}`).join(" · ")}</div>`;
    }
  } else {
    html = `<div class="decl-win">Aucune annonce ne compte</div><div class="decl-lost">${announced.map((k, s) => [s, k])
      .filter(([, k]) => k.length).map(([s, k]) => `${who(s)} ${esc(k.join(", "))}`).join(" · ")} (égalité)</div>`;
  }
  return `<div class="decl-summary">${html}</div>`;
}

/** Score de la manche en cours, calculé à partir de ce qui est visible. */
function roundScore(deal) {
  const trump = deal.trump;
  const r = { cards: [0, 0], decl: [0, 0], belote: [0, 0], tricks: [0, 0], total: [0, 0], objective: null, takerTeam: null };
  if (!has(trump)) return r;
  deal.tricks.forEach((t, i) => {
    const team = teamOf(t.winner);
    r.tricks[team]++;
    r.cards[team] += t.cards.reduce((sum, [, c]) => sum + cardPoints(c, trump), 0);
    if (i === 7) r.cards[team] += 10; // 10 de der
  });
  for (const [s, kind] of deal.revealed) r.decl[teamOf(s)] += declarationPoints(kind);
  if (deal.belote) r.belote[teamOf(deal.belote[0])] = 20;
  for (const t of [0, 1]) r.total[t] = r.cards[t] + r.decl[t] + r.belote[t];
  r.takerTeam = teamOf(deal.taker);
  const all = 162 + r.decl[0] + r.decl[1] + r.belote[0] + r.belote[1];
  r.objective = Math.floor(all / 2) + 1;
  return r;
}

// ------------------------------------------------------------------ écrans

function show(id) {
  for (const s of ["setup", "lobby", "game", "labo", "conseil"]) $(s).classList.toggle("hidden", s !== id);
}

function render() {
  // En haut à droite : les boutons de la partie n'ont pas de sens dans le Laboratoire.
  for (const id of ["btn-help", "btn-new"]) $(id).classList.toggle("hidden", currentView !== "jouer");
  if (currentView === "labo" || currentView === "conseil") {
    show(currentView);
    $("overlay").classList.add("hidden");
    for (const id of ["btn-sheet", "btn-stop", "scoreboard"]) $(id).classList.add("hidden");
    return;
  }
  if (!lobby) return;
  const table = lobby.table;
  const seated = has(lobby.you);
  const hasHumans = table && table.seats.some((s) => s.kind === "humain");
  const freeHuman = table && table.seats.some((s) => s.kind === "humain" && !s.taken);

  if (wantSetup || !table) {
    show("setup");
    if (!table) $("overlay").classList.add("hidden"); // partie arrêtée : plus de résultat à afficher
    renderSetup();
    $("btn-cancel").classList.toggle("hidden", !table);
    $("scoreboard").classList.add("hidden");
    $("btn-sheet").classList.add("hidden");
    $("btn-stop").classList.add("hidden");
    return;
  }
  if (!seated && !watching && hasHumans && freeHuman) {
    show("lobby");
    renderLobby();
    return;
  }
  if (!state) return;
  show("game");
  renderGame();
}

let setupBuilt = false;
function renderSetup() {
  if (setupBuilt) return;
  setupBuilt = true;
  const rows = $("seat-rows");
  rows.innerHTML = "";
  const botOptions = Object.entries(lobby.bots).map(([k, v]) => `<option value="bot:${k}">Bot · ${esc(v)}</option>`).join("");
  for (let i = 0; i < 4; i++) {
    const team = teamOf(i);
    const row = document.createElement("div");
    row.className = "seat-row";
    row.innerHTML = `<span>Place ${i + 1}</span>
      <span class="team ${team ? "team-b-text" : "team-a-text"}">Équipe ${teamName(team)}</span>
      <select data-seat="${i}" class="seat-kind"><option value="humain">Humain</option>${botOptions}</select>
      <input data-seat="${i}" class="seat-name" maxlength="20" placeholder="Nom (facultatif)">`;
    rows.appendChild(row);
    row.querySelector(".seat-kind").value = i === 0 ? "humain" : "bot:regles";
    row.querySelector(".seat-name").value = i === 0 ? "Moi" : "";
    row.querySelector(".seat-kind").onchange = (e) => {
      const nameInput = row.querySelector(".seat-name");
      if (e.target.value !== "humain" && nameInput.value === "Moi") nameInput.value = "";
    };
  }
  const speed = $("speed");
  speed.innerHTML = lobby.speeds.map((s) => `<option value="${s}">${s}</option>`).join("");
  speed.value = lobby.speed;
  const desc = lobby.bot_descriptions || {};
  $("bot-help").innerHTML = Object.entries(lobby.bots)
    .map(([k, v]) => `<b>${esc(v)}</b><span>${esc(desc[k] || "")}</span>`).join("");
}

function createTable() {
  const seats = [];
  for (let i = 0; i < 4; i++) {
    const kind = document.querySelector(`.seat-kind[data-seat="${i}"]`).value;
    const name = document.querySelector(`.seat-name[data-seat="${i}"]`).value.trim();
    seats.push(kind === "humain" ? { kind: "humain", name } : { kind: "bot", bot: kind.slice(4), name });
  }
  const target = parseInt($("target").value, 10) || 501;
  watching = !seats.some((s) => s.kind === "humain");
  wantSetup = false;
  overlayHiddenFor = null;
  send({ type: "new_table", seats, target_score: target, speed: $("speed").value });
}

function renderLobby() {
  const box = $("lobby-seats");
  box.innerHTML = "";
  lobby.table.seats.forEach((s, i) => {
    const b = document.createElement("button");
    const free = s.kind === "humain" && !s.taken;
    b.disabled = !free;
    b.innerHTML = `<b>Place ${i + 1}</b> · ${esc(s.name)}<br><small class="${teamOf(i) ? "team-b-text" : "team-a-text"}">Équipe ${teamName(teamOf(i))}</small>
      <small> · ${s.kind === "bot" ? "bot" : s.taken ? "occupée" : "libre"}</small>`;
    b.onclick = () => { watching = false; send({ type: "join", seat: i }); };
    box.appendChild(b);
  });
}

// ------------------------------------------------------------------ table

function renderGame() {
  const st = state;
  const deal = st.deal;
  const seats = st.config.seats;
  const me = st.you;
  const viewer = has(me) ? me : 0;
  const rel = (seat) => POS[(seat - viewer + 4) % 4];
  const myTurn = has(me) && deal.to_play === me && !st.waiting_next;
  const trump = deal.trump;

  renderScoreboard(st);

  // Prises du tour en cours (pour les bulles)
  let roundBids = [];
  if (deal.phase === "prise1") roundBids = deal.bids;
  else if (deal.phase === "prise2") roundBids = deal.bids.slice(4);
  const lastBid = {};
  for (const [s, a] of roundBids) lastBid[s] = a;

  // Places
  for (const zone of document.querySelectorAll(".seat-zone")) zone.innerHTML = "";
  seats.forEach((s, seat) => {
    const zone = document.querySelector(`.seat-zone[data-pos="${rel(seat)}"]`);
    const isMe = seat === me;
    let relation = "";
    if (has(me)) relation = isMe ? "Vous" : teamOf(seat) === teamOf(me) ? "Partenaire" : "Adversaire";
    const kind = s.kind === "bot" ? `bot ${esc(lobby.bots[s.bot] || s.bot)}` : "humain";
    const badges = [];
    if (deal.dealer === seat) badges.push(`<span class="badge dealer">donneur</span>`);
    if (deal.taker === seat) badges.push(`<span class="badge taker">a pris ${SUITS[trump]}</span>`);
    if (deal.announced[seat].length) badges.push(`<span class="badge decl">annonce : ${esc(deal.announced[seat].join(", "))}</span>`);
    if (deal.belote && deal.belote[0] === seat) badges.push(`<span class="badge belote">${deal.belote[1] === 1 ? "belote" : "rebelote"}</span>`);
    const turn = deal.to_play === seat && !st.waiting_next;
    let cards = "";
    if (!isMe) {
      cards = st.all_hands
        ? `<div class="mini-hand">${sortHand(st.all_hands[seat], trump).map((c) => cardHtml(c, trump, "", true)).join("")}</div>`
        : `<div class="backs">${'<div class="back"></div>'.repeat(st.hand_counts[seat])}</div>`;
    }
    const bid = lastBid[seat];
    const bubble = has(bid) ? `<div class="bubble ${bid === PASS ? "" : "take"}">${actionLabel(bid)}</div>` : "";
    const content = `<div class="player team-${teamOf(seat) ? "b" : "a"} ${turn ? "turn" : ""}">
        <div class="avatar">${esc(initial(s.name))}</div>
        <div><div class="name">${esc(s.name)}</div><div class="role">${relation ? relation + " · " : ""}${kind}</div></div>
      </div>
      ${badges.length ? `<div class="badges">${badges.join("")}</div>` : ""}
      ${bubble}`;
    // Les cartes de dos sont placées vers le centre de la table.
    zone.innerHTML = rel(seat) === "bottom" ? cards + content : content + cards;
  });

  // Centre : carte retournée pendant la prise, sinon le pli en cours (ou le dernier, grisé)
  const center = $("center");
  center.classList.remove("done");
  if (deal.phase === "prise1" || deal.phase === "prise2") {
    const label = deal.phase === "prise1"
      ? `Carte retournée · atout proposé : ${SUITS[suitOf(deal.turned)]} ${SUIT_NAMES[suitOf(deal.turned)]}`
      : "2e tour : chacun peut choisir une autre couleur";
    center.innerHTML = `<div class="turned">${cardHtml(deal.turned, null)}<div class="label">${label}</div></div>`;
  } else {
    let trick = deal.current_trick;
    if (!trick.cards.length && deal.tricks.length) {
      trick = deal.tricks[deal.tricks.length - 1];
      center.classList.add("done");
    }
    center.innerHTML = (has(trump) ? `<div class="trump-mark ${isRed(trump) ? "team-b-text" : ""}">${SUITS[trump]}</div>` : "") +
      trick.cards.map(([s, c]) => `<div class="slot ${trick.winner === s ? "win" : ""}" data-pos="${rel(s)}">
        ${cardHtml(c, trump)}<div class="who">${esc(seats[s].name)}</div></div>`).join("");
  }

  handleEvents(st);
  renderHand(st, myTurn);
  renderActions(st, myTurn);
  renderStatus(st, myTurn);
  renderSide(st);
  renderLog(st.log);
  renderOverlay(st);
  $("speed-live").value = st.speed;
}

// ------------------------------------------------------------------ prises et annonces mises en avant

function handleEvents(st) {
  const evs = st.events || [];
  const maxId = evs.length ? evs[evs.length - 1].id : 0;
  // Première réception, ou nouvelle partie (les numéros repartent de zéro) : rien à rejouer.
  if (lastEventId === null || maxId < lastEventId) {
    lastEventId = maxId;
    return;
  }
  for (const e of evs) {
    if (e.id > lastEventId) eventQueue.push(e);
  }
  lastEventId = maxId;
  if (!bannerTimer) nextBanner();
}

function nextBanner() {
  const el = $("event-banner");
  const e = eventQueue.shift();
  if (!e || !state) {
    el.classList.add("hidden");
    bannerTimer = null;
    return;
  }
  const seats = state.config.seats;
  const trump = state.deal.trump;
  const nameOf = (s) => `<span class="${teamOf(s) ? "team-b-text" : "team-a-text"}">${esc(seats[s].name)}</span>`;
  let html = "";
  let duration = 2300;
  if (e.kind === "take") {
    html = `<div class="big ${isRed(e.trump) ? "red" : ""}">${SUITS[e.trump]}</div>
      <div class="title">${nameOf(e.seat)} prend à ${SUIT_NAMES[e.trump]}</div>`;
  } else if (e.kind === "announce") {
    html = `<div class="title">${nameOf(e.seat)} annonce : ${esc(e.kinds.join(", "))}</div>`;
    duration = 1800;
  } else if (e.kind === "reveal") {
    html = `<div class="title">Annonces</div>` +
      declSummary(e.announced || e.items.map(() => []), e.items, seats.map((s) => s.name), trump);
    duration = 3800;
  }
  el.innerHTML = html;
  el.classList.remove("hidden");
  bannerTimer = setTimeout(nextBanner, duration);
}

function renderScoreboard(st) {
  const seats = st.config.seats;
  const sb = $("scoreboard");
  sb.classList.remove("hidden");
  const names = (t) => seats.filter((_, i) => teamOf(i) === t).map((s) => `<strong>${esc(s.name)}</strong>`).join(" + ");
  const mine = (t) => has(st.you) && teamOf(st.you) === t ? " · vous" : "";
  sb.innerHTML = `
    <div class="team-score a"><b>${st.match.scores[0]}</b><div class="who"><span class="lbl">Équipe A${mine(0)}</span><span class="names">${names(0)}</span></div></div>
    <div class="team-score b"><b>${st.match.scores[1]}</b><div class="who"><span class="lbl">Équipe B${mine(1)}</span><span class="names">${names(1)}</span></div></div>
    <div class="target">partie en<br><b>${st.config.target_score}</b>${st.match.litige_pot ? `<br>litige : ${st.match.litige_pot}` : ""}</div>`;
  $("btn-sheet").classList.remove("hidden");
  $("btn-stop").classList.remove("hidden");
}

function renderHand(st, myTurn) {
  const deal = st.deal;
  const me = st.you;
  const hand = $("hand");
  const choosingCard = myTurn && deal.phase === "jeu" && !deal.legal_actions.includes(DECL_YES);
  hand.classList.toggle("my-turn", choosingCard);
  if (!has(me)) {
    hand.innerHTML = `<p class="hint">${st.all_hands ? "Partie entre bots : toutes les mains sont visibles." : "Vous regardez la partie."}</p>`;
    return;
  }
  const legal = new Set(deal.legal_actions);
  // Pendant la prise, les cartes de la couleur proposée (1er tour) ou des autres couleurs
  // (2e tour) sont en jaune, comme des atouts.
  const turnedSuit = has(deal.turned) ? suitOf(deal.turned) : null;
  let shown = deal.trump;
  let candidate = () => false;
  if (deal.phase === "prise1") shown = turnedSuit;
  else if (deal.phase === "prise2") candidate = (c) => suitOf(c) !== turnedSuit;
  const sorted = sortHand(deal.hand, shown);
  let html = "";
  sorted.forEach((c, i) => {
    if (i > 0 && suitOf(c) !== suitOf(sorted[i - 1])) html += `<div class="gap"></div>`;
    html += cardHtml(c, shown, [choosingCard && legal.has(c) ? "playable" : "", candidate(c) ? "trump" : ""].join(" "));
  });
  hand.innerHTML = html;
  for (const el of hand.querySelectorAll(".card.playable")) {
    el.onclick = () => send({ type: "action", action: +el.dataset.card });
  }
}

function renderStatus(st, myTurn) {
  const deal = st.deal;
  const seats = st.config.seats;
  const el = $("status");
  const who = has(deal.to_play) ? esc(seats[deal.to_play].name) : "";
  const dealNo = st.match.deals_played + (st.waiting_next ? 0 : 1);
  let step = `Donne ${dealNo}`;
  let text = "";
  if (st.waiting_next) {
    text = st.match.winner !== null && st.match.winner !== undefined ? "Partie terminée !" : "Donne terminée : voir le résultat.";
  } else if (deal.phase === "prise1") {
    step += " · prise, 1er tour";
    text = myTurn ? `<b>À vous :</b> prenez-vous à ${SUITS[suitOf(deal.turned)]} ${SUIT_NAMES[suitOf(deal.turned)]} ?` : `<span class="spinner"></span>${who} décide s'il prend…`;
  } else if (deal.phase === "prise2") {
    step += " · prise, 2e tour";
    text = myTurn ? "<b>À vous :</b> choisissez une autre couleur d'atout, ou passez." : `<span class="spinner"></span>${who} décide s'il prend dans une autre couleur…`;
  } else if (deal.phase === "jeu") {
    step += ` · pli ${Math.min(deal.tricks.length + 1, 8)}/8`;
    if (myTurn && deal.legal_actions.includes(DECL_YES)) text = "<b>À vous :</b> annoncez-vous vos combinaisons ?";
    else if (myTurn) text = "<b>À vous de jouer :</b> cliquez sur une carte mise en avant.";
    else text = `<span class="spinner"></span>${who} réfléchit…`;
  }
  el.innerHTML = `<span class="step">${step}</span>${text}`;
  el.classList.toggle("mine", myTurn);
}

function renderSide(st) {
  const deal = st.deal;
  const seats = st.config.seats;
  const trump = deal.trump;

  // Contrat
  const cb = $("contract-box");
  if (has(trump)) {
    cb.innerHTML = `<h3>Contrat</h3><div class="contract">
      <div class="big-suit ${isRed(trump) ? "red" : ""}">${SUITS[trump]}</div>
      <div class="text">Atout <b>${SUIT_NAMES[trump]}</b><br>
        Preneur : <b class="${teamOf(deal.taker) ? "team-b-text" : "team-a-text"}">${esc(seats[deal.taker].name)}</b>
        (équipe ${teamName(teamOf(deal.taker))})</div></div>`;
  } else {
    cb.innerHTML = `<h3>Contrat</h3><div class="muted">Prise en cours · carte retournée
      ${has(deal.turned) ? cardHtml(deal.turned, null, "", true).replace('class="card', 'style="display:inline-block;vertical-align:middle;margin-left:6px" class="card') : ""}</div>`;
  }

  // Score de la manche
  const rb = $("round-box");
  if (has(trump)) {
    const r = roundScore(deal);
    const t = r.takerTeam;
    const pct = (x) => Math.min(100, (100 * x) / (162 + r.decl[0] + r.decl[1] + r.belote[0] + r.belote[1]));
    rb.innerHTML = `<h3>Manche en cours</h3>
      <table class="round-table">
        <tr><th></th><th class="team-a-text">A</th><th class="team-b-text">B</th></tr>
        <tr><td>Plis</td><td>${r.tricks[0]}</td><td>${r.tricks[1]}</td></tr>
        <tr><td>Points des cartes</td><td>${r.cards[0]}</td><td>${r.cards[1]}</td></tr>
        <tr><td>Annonces</td><td>${r.decl[0]}</td><td>${r.decl[1]}</td></tr>
        <tr><td>Belote</td><td>${r.belote[0]}</td><td>${r.belote[1]}</td></tr>
        <tr class="total"><td>Total</td><td>${r.total[0]}</td><td>${r.total[1]}</td></tr>
      </table>
      <div class="objective">Objectif du preneur (équipe ${teamName(t)}) : <b>${r.objective}</b> points
        · ${r.total[t] >= r.objective ? '<span style="color:var(--ok)">atteint</span>' : `encore ${r.objective - r.total[t]}`}</div>
      <div class="progress"><div class="a" style="width:${pct(r.total[0])}%"></div><div class="b" style="width:${pct(r.total[1])}%"></div></div>
      ${deal.tricks.length ? `<div class="valid-decl">${declSummary(deal.announced, deal.revealed, seats.map((s) => s.name), trump)}</div>` : ""}`;
  } else {
    rb.innerHTML = `<h3>Manche en cours</h3><div class="muted">Le score de la manche s'affichera après la prise.</div>`;
  }

  // Pli précédent
  const lb = $("lasttrick-box");
  const done = deal.tricks;
  if (done.length) {
    const t = done[done.length - 1];
    const pts = t.cards.reduce((sum, [, c]) => sum + cardPoints(c, trump), 0) + (done.length === 8 ? 10 : 0);
    lb.innerHTML = `<h3>Pli précédent (n° ${done.length}) · ${esc(seats[t.winner].name)} gagne ${pts} pts</h3>
      <div class="last-trick">${t.cards.map(([s, c]) => `<div class="item ${t.winner === s ? "win" : ""}">
        ${cardHtml(c, trump)}<span class="n">${esc(seats[s].name)}</span></div>`).join("")}</div>`;
  } else {
    lb.innerHTML = `<h3>Pli précédent</h3><div class="muted">Aucun pli joué pour l'instant.</div>`;
  }
}

function renderActions(st, myTurn) {
  const deal = st.deal;
  const box = $("actions");
  const btn = (label, action, cls = "") => `<button class="${cls}" data-action="${action}">${label}</button>`;
  let html = "";
  if (st.waiting_next) {
    const over = has(st.match.winner);
    html = `<button id="act-result">Voir le résultat</button>` +
      (has(st.you) && !over ? `<button class="primary" id="act-next">Donne suivante</button>` : "");
  } else if (myTurn && deal.phase === "prise1") {
    html = btn(`Prendre à ${SUITS[suitOf(deal.turned)]}`, TAKE, "primary") + btn("Passer", PASS);
  } else if (myTurn && deal.phase === "prise2") {
    html = deal.legal_actions.filter((a) => a !== PASS)
      .map((a) => btn(`${SUITS[a - TAKE_SUIT]} ${SUIT_NAMES[a - TAKE_SUIT]}`, a, "suit-btn " + (isRed(a - TAKE_SUIT) ? "red" : ""))).join("") +
      btn("Passer", PASS);
  } else if (myTurn && deal.legal_actions.includes(DECL_YES)) {
    const decl = deal.my_declarations.map(([k, p, cards]) => `${k} (${p} pts) : ${cards.map((c) => RANKS[rankOf(c)] + SUITS[suitOf(c)]).join(" ")}`).join(" · ");
    html = `<span class="label">Vos annonces : <b>${esc(decl)}</b></span>` + btn("Annoncer", DECL_YES, "primary") + btn("Ne pas annoncer", DECL_NO);
  }
  box.innerHTML = html;
  if ($("act-result")) $("act-result").onclick = () => { overlayHiddenFor = null; render(); };
  if ($("act-next")) $("act-next").onclick = () => send({ type: "next_deal" });
  for (const b of box.querySelectorAll("button[data-action]")) {
    b.onclick = () => send({ type: "action", action: +b.dataset.action });
  }
}

function renderLog(lines) {
  const log = $("log");
  log.innerHTML = lines.map((l) => `<li class="${l.startsWith("—") ? "sep" : ""}">${esc(l)}</li>`).join("");
  log.scrollTop = log.scrollHeight;
}

function renderOverlay(st) {
  const ov = $("overlay");
  const key = st.match.deals_played;
  if (!st.waiting_next || !st.outcome || overlayHiddenFor === key) {
    ov.classList.add("hidden");
    return;
  }
  const o = st.outcome;
  const seats = st.config.seats;
  const over = has(st.match.winner);
  let html = `<h2>${KIND_LABELS[o.kind]}</h2>`;
  if (o.kind !== "redistribution") {
    const taker = st.deal.taker;
    const good = o.contract_made;
    html += `<div class="result-kind ${good ? "good" : "bad"}">${esc(seats[taker].name)} (équipe ${teamName(o.taker_team)})
      a pris à ${SUITS[st.deal.trump]} ${SUIT_NAMES[st.deal.trump]} · contrat ${good ? "rempli" : "non rempli"}
      ${o.kind !== "capot" ? `(${o.contract_totals[o.taker_team]} contre ${o.contract_totals[1 - o.taker_team]})` : ""}</div>
      <table>
        <tr><th></th><th class="team-a-text">Équipe A</th><th class="team-b-text">Équipe B</th></tr>
        <tr><td>Points des cartes</td><td>${o.card_points[0]}</td><td>${o.card_points[1]}</td></tr>
        <tr><td>Annonces</td><td>${o.declaration_points[0]}</td><td>${o.declaration_points[1]}</td></tr>
        <tr><td>Belote</td><td>${o.belote_points[0]}</td><td>${o.belote_points[1]}</td></tr>
        <tr class="total"><td>Marqué sur la donne</td><td>${o.points[0]}</td><td>${o.points[1]}</td></tr>
        <tr><td>Score de la partie</td><td>${st.match.scores[0]}</td><td>${st.match.scores[1]}</td></tr>
      </table>`;
    if (o.kind === "dedans") html += `<p class="hint">Le preneur n'a pas fait plus que la défense : la défense marque tout.</p>`;
    if (o.kind === "litige") html += `<p class="hint">${o.litige_points} points en attente : ils iront à l'équipe qui gagnera la prochaine donne.</p>`;
  }
  const buttons = [`<button class="ghost" id="ov-hide">Voir la table</button>`];
  if (over) {
    html += `<h2 class="${st.match.winner ? "team-b-text" : "team-a-text"}">L'équipe ${teamName(st.match.winner)} gagne la partie !</h2>`;
    buttons.push(`<button class="ghost" id="ov-config">Changer les joueurs</button>`, `<button class="primary" id="ov-replay">Rejouer</button>`);
  } else if (has(st.you)) {
    buttons.push(`<button class="primary" id="ov-next">Donne suivante</button>`);
  } else {
    html += `<p class="hint">Donne suivante dans un instant…</p>`;
  }
  $("overlay-box").innerHTML = html + `<div class="buttons">${buttons.join("")}</div>`;
  ov.classList.remove("hidden");
  $("ov-hide").onclick = () => { overlayHiddenFor = key; ov.classList.add("hidden"); };
  if ($("ov-next")) $("ov-next").onclick = () => send({ type: "next_deal" });
  if ($("ov-replay")) $("ov-replay").onclick = () => send({ type: "replay" });
  if ($("ov-config")) $("ov-config").onclick = () => { wantSetup = true; setupBuilt = false; render(); };
}

function renderSheet() {
  if (!state) return;
  const seats = state.config.seats;
  const short = { reussi: "Réussi", dedans: "Dedans", litige: "Litige", capot: "Capot", redistribution: "Redistribution" };
  const rows = state.match.results.map((r) => `<tr>
      <td>${r.number}</td>
      <td>${r.taker === null ? "—" : esc(seats[r.taker].name) + " " + SUITS[r.trump]}</td>
      <td>${short[r.kind]}</td>
      <td>${r.points[0]}</td><td>${r.points[1]}</td><td>${r.scores[0]} – ${r.scores[1]}</td></tr>`).join("");
  $("sheet-box").innerHTML = `<h2>Feuille de score</h2>
    <table><tr><th>Donne</th><th>Preneur</th><th>Résultat</th><th class="team-a-text">A</th><th class="team-b-text">B</th><th>Total</th></tr>
    ${rows || `<tr><td colspan="6">Aucune donne terminée</td></tr>`}</table>
    <div class="buttons"><button id="sheet-close">Fermer</button></div>`;
  $("sheet").classList.remove("hidden");
  $("sheet-close").onclick = () => $("sheet").classList.add("hidden");
}

// ------------------------------------------------------------------ boutons fixes

for (const tab of document.querySelectorAll(".tab")) {
  tab.onclick = () => {
    currentView = tab.dataset.view;
    for (const t of document.querySelectorAll(".tab")) t.classList.toggle("active", t === tab);
    if (currentView === "labo" && window.labo) window.labo.open();
    if (currentView === "conseil" && window.conseil) window.conseil.open();
    render();
  };
}
$("btn-create").onclick = createTable;
$("btn-cancel").onclick = () => { wantSetup = false; render(); };
$("btn-new").onclick = () => {
  currentView = "jouer";
  for (const t of document.querySelectorAll(".tab")) t.classList.toggle("active", t.dataset.view === "jouer");
  wantSetup = true; setupBuilt = false; render();
};
$("btn-watch").onclick = () => { watching = true; send({ type: "join", seat: null }); render(); };
$("btn-sheet").onclick = renderSheet;
$("btn-stop").onclick = () => {
  if (window.confirm("Arrêter la partie en cours ? (Les donnes déjà terminées restent enregistrées.)")) send({ type: "stop" });
};
$("btn-help").onclick = () => $("help").classList.remove("hidden");
$("help-close").onclick = () => $("help").classList.add("hidden");
$("speed-live").innerHTML = ["lent", "normal", "rapide", "instantane"].map((s) => `<option value="${s}">${s}</option>`).join("");
$("speed-live").onchange = (e) => send({ type: "speed", speed: e.target.value });

connect();
