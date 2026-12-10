// Interface de jeu Belota.
// Le serveur envoie l'état (ce que voit notre place) par WebSocket ; on l'affiche, et on
// renvoie nos actions (numéros de 0 à 39, comme dans le moteur).

"use strict";

const RANKS = ["7", "8", "9", "10", "V", "D", "R", "A"];
const SUITS = ["♠", "♥", "♦", "♣"];
const SUIT_NAMES = ["pique", "cœur", "carreau", "trèfle"];
const TRUMP_STRENGTH = [0, 1, 6, 4, 7, 2, 3, 5]; // par hauteur : 7 8 9 10 V D R A
const PLAIN_STRENGTH = [0, 1, 2, 6, 3, 4, 5, 7];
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

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const suitOf = (c) => Math.floor(c / 8);
const rankOf = (c) => c % 8;
const isRed = (s) => s === 1 || s === 2;
const teamOf = (seat) => seat % 2;
const teamName = (t) => (t === 0 ? "A" : "B");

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
    if (lobby.you !== null && lobby.you !== undefined) storage("seat", String(lobby.you));
    // Après un rechargement de la page, on reprend sa place si elle est libre.
    if (!triedRejoin && lobby.table && (lobby.you === null || lobby.you === undefined)) {
      triedRejoin = true;
      const s = storage("seat");
      if (s !== null && lobby.table.seats[+s] && lobby.table.seats[+s].kind === "humain" && !lobby.table.seats[+s].taken) {
        send({ type: "join", seat: +s });
      }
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

function cardHtml(c, extra = "", small = false) {
  const s = suitOf(c), r = rankOf(c);
  return `<div class="card ${isRed(s) ? "red" : ""} ${small ? "small" : ""} ${extra}" data-card="${c}">
    <div class="corner">${RANKS[r]}<span>${SUITS[s]}</span></div><div class="pip">${SUITS[s]}</div></div>`;
}

function sortHand(cards, trump) {
  const base = [0, 1, 3, 2]; // alterne noir / rouge
  const order = trump === null || trump === undefined ? base : [trump, ...base.filter((s) => s !== trump)];
  const strength = (c) => (suitOf(c) === trump ? TRUMP_STRENGTH : PLAIN_STRENGTH)[rankOf(c)];
  return [...cards].sort((a, b) => order.indexOf(suitOf(a)) - order.indexOf(suitOf(b)) || strength(b) - strength(a));
}

function actionLabel(a) {
  if (a === PASS) return "passe";
  if (a === TAKE) return "prend";
  if (a >= TAKE_SUIT && a < TAKE_SUIT + 4) return "prend à " + SUITS[a - TAKE_SUIT];
  return "";
}

// ------------------------------------------------------------------ écrans

function show(id) {
  for (const s of ["setup", "lobby", "game"]) $(s).classList.toggle("hidden", s !== id);
}

function render() {
  if (!lobby) return;
  const table = lobby.table;
  const seated = lobby.you !== null && lobby.you !== undefined;
  const hasHumans = table && table.seats.some((s) => s.kind === "humain");
  const freeHuman = table && table.seats.some((s) => s.kind === "humain" && !s.taken);

  if (wantSetup || !table) {
    show("setup");
    renderSetup();
    $("btn-cancel").classList.toggle("hidden", !table);
    $("scoreboard").classList.add("hidden");
    $("btn-sheet").classList.add("hidden");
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
      <span class="team team-${team ? "b" : "a"}">Équipe ${teamName(team)}</span>
      <select data-seat="${i}" class="seat-kind"><option value="humain">Humain</option>${botOptions}</select>
      <input data-seat="${i}" class="seat-name" maxlength="20" placeholder="Nom">`;
    rows.appendChild(row);
    row.querySelector(".seat-kind").value = i === 0 ? "humain" : "bot:aleatoire";
    row.querySelector(".seat-name").value = i === 0 ? "Moi" : "";
    row.querySelector(".seat-kind").onchange = (e) => {
      const nameInput = row.querySelector(".seat-name");
      if (e.target.value !== "humain" && nameInput.value === "Moi") nameInput.value = "";
    };
  }
  const speed = $("speed");
  speed.innerHTML = lobby.speeds.map((s) => `<option value="${s}">${s}</option>`).join("");
  speed.value = lobby.speed;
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
    b.innerHTML = `<b>Place ${i + 1}</b> · ${esc(s.name)}<br><small class="team-${teamOf(i) ? "b" : "a"}">Équipe ${teamName(teamOf(i))}</small>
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
  const viewer = me === null || me === undefined ? 0 : me;
  const rel = (seat) => POS[(seat - viewer + 4) % 4];
  const finished = deal.phase === "terminee";
  const myTurn = me !== null && me !== undefined && deal.to_play === me && !st.waiting_next;

  // Tableau des scores
  const sb = $("scoreboard");
  sb.classList.remove("hidden");
  const names = (t) => seats.filter((_, i) => teamOf(i) === t).map((s) => esc(s.name)).join(" + ");
  sb.innerHTML = `
    <div class="score a"><small>Équipe A</small><b>${st.match.scores[0]}</b><small>${names(0)}</small></div>
    <div class="score b"><small>Équipe B</small><b>${st.match.scores[1]}</b><small>${names(1)}</small></div>
    <small class="hint">en ${st.config.target_score}${st.match.litige_pot ? ` · litige en attente : ${st.match.litige_pot}` : ""}</small>`;
  $("btn-sheet").classList.remove("hidden");

  // Prises du tour en cours (pour les bulles)
  let roundBids = [];
  if (deal.phase === "prise1") roundBids = deal.bids;
  else if (deal.phase === "prise2") roundBids = deal.bids.slice(4);
  const lastBid = {};
  for (const [s, a] of roundBids) lastBid[s] = actionLabel(a);

  // Places
  for (const zone of document.querySelectorAll(".seat-zone")) zone.innerHTML = "";
  seats.forEach((s, seat) => {
    const zone = document.querySelector(`.seat-zone[data-pos="${rel(seat)}"]`);
    const badges = [];
    if (deal.dealer === seat) badges.push(`<span class="badge dealer">donneur</span>`);
    if (deal.taker === seat) badges.push(`<span class="badge taker">preneur ${SUITS[deal.trump]}</span>`);
    if (deal.announced[seat].length) badges.push(`<span class="badge decl">${esc(deal.announced[seat].join(", "))}</span>`);
    if (deal.belote && deal.belote[0] === seat) badges.push(`<span class="badge belote">${deal.belote[1] === 1 ? "belote" : "rebelote"}</span>`);
    const isMe = seat === me;
    const turn = deal.to_play === seat && !st.waiting_next;
    let cards = "";
    if (!isMe) {
      if (st.all_hands) {
        cards = `<div class="mini-hand">${sortHand(st.all_hands[seat], deal.trump).map((c) => cardHtml(c, "", true)).join("")}</div>`;
      } else {
        cards = `<div class="backs">${"<div class=\"back\"></div>".repeat(st.hand_counts[seat])}</div>`;
      }
    }
    const kind = s.kind === "bot" ? `bot · ${esc((lobby.bots[s.bot] || s.bot))}` : isMe ? "vous" : "humain";
    zone.innerHTML = `<div class="player ${turn ? "turn" : ""}">
        <div class="name team-${teamOf(seat) ? "b" : "a"}">${esc(s.name)}</div>
        <div class="meta">${kind}</div>
        <div class="badges">${badges.join("")}</div>
      </div>
      ${lastBid[seat] ? `<div class="bubble">${lastBid[seat]}</div>` : ""}
      ${cards}`;
  });

  // Centre : carte retournée pendant la prise, sinon le pli
  const center = $("center");
  center.classList.remove("done");
  if (deal.phase === "prise1" || deal.phase === "prise2") {
    center.innerHTML = `<div class="turned">${cardHtml(deal.turned)}<small>carte retournée</small></div>`;
  } else {
    let trick = deal.current_trick;
    if (!trick.cards.length && st.last_trick) {
      trick = st.last_trick;
      center.classList.add("done");
    }
    center.innerHTML = trick.cards
      .map(([s, c]) => `<div class="slot ${trick.winner === s ? "win" : ""}" data-pos="${rel(s)}">${cardHtml(c)}</div>`)
      .join("");
  }

  // Infos de la donne
  const tricksWon = [0, 0];
  for (const t of deal.tricks) tricksWon[teamOf(t.winner)]++;
  let info = `Donne ${st.match.deals_played + (finished ? 0 : 1)} · donneur : ${esc(seats[deal.dealer].name)}`;
  if (deal.trump !== null && deal.trump !== undefined) {
    info += `<br>Atout : <span class="trump ${isRed(deal.trump) ? "team-b" : ""}">${SUITS[deal.trump]}</span> ${SUIT_NAMES[deal.trump]}
      · preneur : ${esc(seats[deal.taker].name)}<br>Plis : A ${tricksWon[0]} – B ${tricksWon[1]}`;
  }
  $("deal-info").innerHTML = info;

  // Main
  const hand = $("hand");
  hand.classList.toggle("my-turn", myTurn && deal.phase === "jeu" && !deal.legal_actions.includes(DECL_YES));
  if (me === null || me === undefined) {
    hand.innerHTML = `<p class="hint">${st.all_hands ? "Partie entre bots : toutes les mains sont visibles." : "Vous regardez la partie."}</p>`;
  } else {
    const legal = new Set(deal.legal_actions);
    hand.innerHTML = sortHand(deal.hand, deal.trump)
      .map((c) => cardHtml(c, `${myTurn && legal.has(c) ? "playable" : ""} ${suitOf(c) === deal.trump ? "trump" : ""}`))
      .join("");
    for (const el of hand.querySelectorAll(".card.playable")) {
      el.onclick = () => send({ type: "action", action: +el.dataset.card });
    }
  }

  renderActions(st, myTurn);
  renderLog(st.log);
  renderOverlay(st);
  $("speed-live").value = st.speed;
}

function renderActions(st, myTurn) {
  const deal = st.deal;
  const box = $("actions");
  const btn = (label, action, cls = "") => `<button class="${cls}" data-action="${action}">${label}</button>`;
  let html = "";
  if (st.waiting_next) {
    const seated = st.you !== null && st.you !== undefined;
    const over = st.match.winner !== null && st.match.winner !== undefined;
    html = `<button id="act-result">Voir le résultat</button>` +
      (seated && !over ? `<button class="primary" id="act-next">Donne suivante</button>` : "");
  } else if (myTurn && deal.phase === "prise1") {
    html = `<span class="label">Prendre à ${SUITS[suitOf(deal.turned)]} ?</span>` + btn("Prendre", TAKE, "primary") + btn("Passer", PASS);
  } else if (myTurn && deal.phase === "prise2") {
    html = `<span class="label">Choisir l'atout :</span>` +
      deal.legal_actions.filter((a) => a !== PASS)
        .map((a) => btn(SUITS[a - TAKE_SUIT], a, "suit-btn " + (isRed(a - TAKE_SUIT) ? "red" : ""))).join("") +
      btn("Passer", PASS);
  } else if (myTurn && deal.legal_actions.includes(DECL_YES)) {
    const decl = deal.my_declarations.map(([k, p, cards]) => `${k} (${p}) : ${cards.map((c) => RANKS[rankOf(c)] + SUITS[suitOf(c)]).join(" ")}`).join(" · ");
    html = `<span class="label">Vos annonces : ${esc(decl)}</span>` + btn("Annoncer", DECL_YES, "primary") + btn("Ne pas annoncer", DECL_NO);
  } else if (myTurn) {
    html = `<span class="label">À vous de jouer</span>`;
  } else if (deal.to_play !== null && deal.to_play !== undefined) {
    html = `<span class="label">${esc(st.config.seats[deal.to_play].name)} réfléchit…</span>`;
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
  const me = st.you;
  const over = st.match.winner !== null && st.match.winner !== undefined;
  let html = `<h2>${KIND_LABELS[o.kind]}</h2>`;
  if (o.kind !== "redistribution") {
    const taker = st.deal.taker;
    const good = o.contract_made;
    html += `<div class="result-kind ${good ? "good" : "bad"}">Preneur : ${esc(seats[taker].name)} (équipe ${teamName(o.taker_team)}),
      atout ${SUITS[st.deal.trump]} · contrat ${good ? "rempli" : "non rempli"}
      ${o.kind !== "capot" ? `(${o.contract_totals[o.taker_team]} contre ${o.contract_totals[1 - o.taker_team]})` : ""}</div>
      <table>
        <tr><th></th><th class="team-a">Équipe A</th><th class="team-b">Équipe B</th></tr>
        <tr><td>Points des cartes</td><td>${o.card_points[0]}</td><td>${o.card_points[1]}</td></tr>
        <tr><td>Annonces</td><td>${o.declaration_points[0]}</td><td>${o.declaration_points[1]}</td></tr>
        <tr><td>Belote</td><td>${o.belote_points[0]}</td><td>${o.belote_points[1]}</td></tr>
        <tr class="total"><td>Marqué sur la donne</td><td>${o.points[0]}</td><td>${o.points[1]}</td></tr>
        <tr><td>Score de la partie</td><td>${st.match.scores[0]}</td><td>${st.match.scores[1]}</td></tr>
      </table>`;
    if (o.kind === "litige") html += `<p class="hint">${o.litige_points} points en attente : ils iront à l'équipe qui gagnera la prochaine donne.</p>`;
  }
  const buttons = [`<button class="ghost" id="ov-hide">Voir la table</button>`];
  if (over) {
    html += `<h2 class="team-${st.match.winner ? "b" : "a"}">L'équipe ${teamName(st.match.winner)} gagne la partie !</h2>`;
    buttons.push(`<button class="ghost" id="ov-config">Changer les joueurs</button>`, `<button class="primary" id="ov-replay">Rejouer</button>`);
  } else if (me !== null && me !== undefined) {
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
  const rows = state.match.results.map((r) => `<tr>
      <td>${r.number}</td>
      <td>${r.taker === null ? "—" : esc(seats[r.taker].name) + " " + SUITS[r.trump]}</td>
      <td>${KIND_LABELS[r.kind].replace(/ !$/, "").replace("Tout le monde a passé : on redistribue", "Redistribution")}</td>
      <td>${r.points[0]}</td><td>${r.points[1]}</td><td>${r.scores[0]} – ${r.scores[1]}</td></tr>`).join("");
  $("sheet-box").innerHTML = `<h2>Feuille de score</h2>
    <table><tr><th>Donne</th><th>Preneur</th><th>Résultat</th><th class="team-a">A</th><th class="team-b">B</th><th>Total</th></tr>
    ${rows || `<tr><td colspan="6">Aucune donne terminée</td></tr>`}</table>
    <div class="buttons"><button id="sheet-close">Fermer</button></div>`;
  $("sheet").classList.remove("hidden");
  $("sheet-close").onclick = () => $("sheet").classList.add("hidden");
}

// ------------------------------------------------------------------ boutons fixes

$("btn-create").onclick = createTable;
$("btn-cancel").onclick = () => { wantSetup = false; render(); };
$("btn-new").onclick = () => { wantSetup = true; setupBuilt = false; render(); };
$("btn-watch").onclick = () => { watching = true; send({ type: "join", seat: null }); render(); };
$("btn-sheet").onclick = renderSheet;
$("speed-live").innerHTML = ["lent", "normal", "rapide", "instantane"].map((s) => `<option value="${s}">${s}</option>`).join("");
$("speed-live").onchange = (e) => send({ type: "speed", speed: e.target.value });

connect();
