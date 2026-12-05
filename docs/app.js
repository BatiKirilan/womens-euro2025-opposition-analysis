"use strict";

// ---------- language ----------
let lang = "en";

function t(key, vars = {}) {
  const s = I18N[lang][key] ?? I18N.en[key] ?? key;
  return typeof s === "string" ? s.replace(/\{(\w+)\}/g, (_, k) => vars[k] ?? "") : s;
}
const tt = (group, key) => (I18N[lang][group] || {})[key] ?? I18N.en[group][key] ?? key;

function detectLang() {
  const saved = localStorage.getItem("lang");
  return saved && I18N[saved] ? saved : "en";
}

function applyStatic() {
  document.documentElement.lang = lang;
  document.title = t("pageTitle");
  document.querySelectorAll("[data-i18n]").forEach((n) => (n.textContent = t(n.dataset.i18n)));
  document.querySelectorAll("[data-i18n-aria]").forEach((n) => n.setAttribute("aria-label", t(n.dataset.i18nAria)));
  document.querySelectorAll(".langs button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
}

// ---------- helpers ----------
const NS = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);

function svgEl(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function el(tag, attrs = {}, text) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
function cssVar(name) {
  return getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(name).trim();
}
const num = (v, d = 0) =>
  Number(v).toLocaleString(LOCALES[lang], { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (v, d = 0) =>
  Number(v).toLocaleString(LOCALES[lang], { style: "percent", minimumFractionDigits: d, maximumFractionDigits: d });
const signed = (v, d = 1) => (v > 0 ? "+" : v < 0 ? "−" : "") + num(Math.abs(v), d);
const shortTeam = (s) => s.replace(" Women's", "").replace(/^WNT /, "").replace(/ W$/, "");

// Interpolate between two hex colours (for the sequential option-value ramp).
function mix(a, b, f) {
  const p = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const [x, y] = [p(a), p(b)];
  return "#" + x.map((v, i) => Math.round(v + (y[i] - v) * f).toString(16).padStart(2, "0")).join("");
}

// ---------- tooltip ----------
const tip = $("tooltip");
function showTip(evt, value, ...lines) {
  tip.replaceChildren(el("b", {}, value));
  for (const l of lines) {
    tip.appendChild(el("span", {}, l));
    tip.appendChild(document.createElement("br"));
  }
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let x = evt.clientX + 14;
  let y = evt.clientY + 14;
  if (x + r.width > window.innerWidth - 8) x = evt.clientX - r.width - 14;
  if (y + r.height > window.innerHeight - 8) y = evt.clientY - r.height - 14;
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}
const hideTip = () => (tip.hidden = true);
// Mouse: follow the pointer. Touch and pen: tap to show, tap anywhere else to hide.
function hoverable(node, fn) {
  node.addEventListener("pointermove", (e) => e.pointerType === "mouse" && fn(e));
  node.addEventListener("pointerleave", (e) => e.pointerType === "mouse" && hideTip());
  node.addEventListener("click", (e) => {
    e.stopPropagation();
    fn(e);
  });
}
document.addEventListener("click", hideTip);
window.addEventListener("scroll", hideTip, { passive: true });

// ---------- tables ----------
function renderTable(table, columns, rows, { selected, onRowClick, sortKey, sortDir = -1 } = {}) {
  let key = sortKey;
  let dir = sortDir;
  const draw = () => {
    const data = key ? [...rows].sort((a, b) => (a[key] > b[key] ? 1 : a[key] < b[key] ? -1 : 0) * dir) : rows;
    table.replaceChildren();
    const hr = el("tr");
    for (const c of columns) {
      const th = el("th", { scope: "col" }, c.label);
      if (table.classList.contains("sortable")) {
        if (c.key === key) th.setAttribute("aria-sort", dir === 1 ? "ascending" : "descending");
        th.addEventListener("click", () => {
          dir = c.key === key ? -dir : c.text ? 1 : -1;
          key = c.key;
          draw();
        });
      }
      hr.appendChild(th);
    }
    const thead = el("thead");
    thead.appendChild(hr);
    const tbody = el("tbody");
    for (const r of data) {
      const tr = el("tr");
      if (selected && selected(r)) tr.className = "sel";
      if (onRowClick) {
        tr.style.cursor = "pointer";
        tr.addEventListener("click", () => onRowClick(r));
      }
      for (const c of columns) tr.appendChild(el("td", {}, c.fmt ? c.fmt(r[c.key], r) : r[c.key]));
      tbody.appendChild(tr);
    }
    table.append(thead, tbody);
  };
  draw();
}

// ---------- tabs ----------
const TABS = ["report", "decisions", "method"];
function initTabs(onShow) {
  const buttons = document.querySelectorAll(".tabs button");
  const show = (name) => {
    buttons.forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
    document.querySelectorAll(".tab").forEach((s) => (s.hidden = s.id !== "tab-" + name));
    history.replaceState(null, "", "#" + name);
    onShow(name);
  };
  buttons.forEach((b) => b.addEventListener("click", () => show(b.dataset.tab)));
  const initial = location.hash.slice(1);
  show(TABS.includes(initial) ? initial : "report");
  return show;
}

// ---------- pitch (StatsBomb coordinates: x 0-120, y 0-80) ----------
function pitch(container, x0 = 0, x1 = 120, y0 = 0, y1 = 80) {
  const pad = 2;
  const box = [x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad];
  const svg = svgEl("svg", { viewBox: box.join(" "), role: "img" });
  const g = svgEl("g", { class: "pitch-line" }, svg);
  const line = (a, b, c, d) => svgEl("line", { x1: a, y1: b, x2: c, y2: d }, g);
  const rect = (x, y, w, h) => svgEl("rect", { x, y, width: w, height: h }, g);
  rect(0, 0, 120, 80);
  line(60, 0, 60, 80);
  svgEl("circle", { cx: 60, cy: 40, r: 10 }, g);
  for (const [bx, sx] of [[0, 1], [120, -1]]) {
    rect(Math.min(bx, bx + sx * 18), 18, 18, 44);
    rect(Math.min(bx, bx + sx * 6), 30, 6, 20);
    rect(Math.min(bx, bx - sx * 2), 36, 2, 8);
  }
  const clip = svgEl("clipPath", { id: "clip" + Math.random().toString(36).slice(2) }, svg);
  svgEl("rect", { x: box[0], y: box[1], width: box[2], height: box[3] }, clip);
  g.setAttribute("clip-path", `url(#${clip.id})`);
  container.replaceChildren(svg);
  return svg;
}

// Viewport around a set of points: at least 54 x 36 m, same aspect as the pitch, inside it.
function frameBox(points) {
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  let w = Math.max(54, Math.max(...xs) - Math.min(...xs) + 16);
  let h = Math.max(36, Math.max(...ys) - Math.min(...ys) + 12);
  if (w / h > 1.5) h = w / 1.5; else w = h * 1.5;
  w = Math.min(w, 120);
  h = Math.min(h, 80);
  const cx = (Math.max(...xs) + Math.min(...xs)) / 2;
  const cy = (Math.max(...ys) + Math.min(...ys)) / 2;
  const x0 = Math.min(Math.max(cx - w / 2, 0), 120 - w);
  const y0 = Math.min(Math.max(cy - h / 2, 0), 80 - h);
  return [x0, x0 + w, y0, y0 + h];
}

// =====================================================================
// Opposition report
// =====================================================================
const GROUPS = {
  poss: ["possession", "passes_per_poss", "xg_for", "shots_for", "box_entries", "crosses", "through_balls", "goal_kick_short", "pressured_completion", "own_third_losses"],
  def: ["ppda", "def_height", "high_recoveries", "counterpress", "xg_against", "shots_against"],
  trans: ["sp_xg_for", "sp_xg_against", "counter_xg_for", "counter_xg_against", "cross_xg_against"],
  dq: ["decision_score"],
};
const PCT = new Set(["possession", "pressured_completion", "goal_kick_short"]);
const XG = new Set(["xg_for", "xg_against", "sp_xg_for", "sp_xg_against", "counter_xg_for", "counter_xg_against", "cross_xg_against"]);
const fmtMetric = (k, v) => (v === null || v === undefined ? "–" : PCT.has(k) ? pct(v) : XG.has(k) ? num(v, 2) : k === "decision_score" ? signed(v) : num(v, 1));

let DATA;
let currentTeam;

function initReport() {
  const sel = $("team-select");
  const names = Object.keys(DATA.teams).sort((a, b) => shortTeam(a).localeCompare(shortTeam(b)));
  sel.replaceChildren(...names.map((n) => el("option", { value: n }, shortTeam(n))));
  const saved = localStorage.getItem("team");
  currentTeam = names.includes(saved) ? saved : "Spain Women's";
  sel.value = currentTeam;
  sel.addEventListener("change", () => {
    currentTeam = sel.value;
    localStorage.setItem("team", currentTeam);
    drawReport();
  });
}

function ruleText(item) {
  const vars = { r: item.rank, n: DATA.n_teams };
  const k = item.metric;
  if (item.rule === "main_route") {
    vars.lane = tt("lanesRule", item.lane);
    vars.p = pct(item.value);
  } else if (PCT.has(k)) {
    vars.p = pct(item.value);
  } else {
    vars.v = XG.has(k) ? num(item.value, 2) : num(item.value, 1);
  }
  return t("rules")[item.rule] ? t("rules")[item.rule].replace(/\{(\w+)\}/g, (_, x) => vars[x] ?? "") : item.rule;
}

function drawPlan(list, items) {
  list.replaceChildren();
  if (!items.length) {
    const li = el("li", { class: "empty" }, t("planEmpty"));
    list.appendChild(li);
    return;
  }
  items.forEach((it, i) => {
    const li = el("li");
    li.append(el("span", { class: "ic" }, String(i + 1)), el("span", {}, ruleText(it)));
    list.appendChild(li);
  });
}

function drawReport() {
  const team = DATA.teams[currentTeam];
  $("team-name").textContent = shortTeam(currentTeam);
  const f = team.formation[0];
  $("team-meta").textContent = [t("matchesPlayed", { n: team.matches.length }), f ? t("usualShape", { f: f.formation }) : ""].filter(Boolean).join(" · ");
  const res = $("team-results");
  res.replaceChildren();
  for (const m of team.matches) {
    const li = el("li");
    const r = m.gf > m.ga ? "w" : m.gf < m.ga ? "l" : "d";
    li.append(el("span", { class: "res " + r }, tt("wdl", r)));
    li.append(el("b", {}, `${m.gf}–${m.ga}`), document.createTextNode(` ${shortTeam(m.opponent)} · ${tt("stages", m.stage)}`));
    res.appendChild(li);
  }
  drawPlan($("plan-exploit"), team.plan.exploit);
  drawPlan($("plan-beware"), team.plan.beware);
  drawLanes(team);
  drawLosses(team);
  drawConceded(team);
  drawMetrics(team);
  drawPlayers(team);
}

function drawLanes(team) {
  const lanes = ["left", "centre", "right"].map((k) => [k, team.metrics["final_third_" + k] || 0]);
  const total = lanes.reduce((s, [, v]) => s + v, 0) || 1;
  const main = lanes.reduce((a, b) => (b[1] > a[1] ? b : a))[0];
  $("lanes").replaceChildren(
    ...lanes.map(([k, v]) => {
      const d = el("div", { class: "lane" + (k === main ? " main" : "") });
      d.append(el("div", { class: "v" }, pct(v / total)), el("div", { class: "k" }, `${tt("lanes", k)} · ${num(v, 1)}/90`));
      return d;
    })
  );
}

// ---------- interactive maps ----------
const cleanName = (n) => (n || "").replace(/\s+/g, " ").trim();
const LOSS_KINDS = ["pass", "dispossessed", "miscontrol"];
const SHOT_KINDS = [["open", "--text-secondary"], ["set", "--home"], ["counter", "--away"], ["pen", "--good"]];
const mapState = { team: null, lossPlayer: "", lossKind: -1, side: "against", kinds: new Set([0, 1, 2, 3]), goals: false };

function resetMapState(team) {
  if (mapState.team === team) return;
  Object.assign(mapState, { team, lossPlayer: "", lossKind: -1, side: "against", kinds: new Set([0, 1, 2, 3]), goals: false });
}

// A point = visible mark + larger invisible hit area, grouped so hover/tap highlights it.
function point(svg, x, y, r, attrs, tipFn) {
  const g = svgEl("g", { class: "pt" }, svg);
  svgEl("circle", { cx: x, cy: y, r, class: "vis", ...attrs }, g);
  svgEl("circle", { cx: x, cy: y, r: Math.max(r, 2.2), fill: "transparent" }, g);
  hoverable(g, tipFn);
  return g;
}

function chip(label, pressed, onClick, color) {
  const b = el("button", { type: "button", class: "chip", "aria-pressed": String(pressed) });
  if (color) {
    const sw = el("i", { class: "sw" });
    sw.style.background = cssVar(color);
    b.appendChild(sw);
  }
  b.appendChild(document.createTextNode(label));
  b.addEventListener("click", (e) => {
    e.stopPropagation();
    onClick();
  });
  return b;
}

function drawLosses(team) {
  resetMapState(currentTeam);
  const sel = $("loss-player");
  const counts = {};
  for (const l of team.losses) counts[cleanName(l[2])] = (counts[cleanName(l[2])] || 0) + 1;
  const players = Object.keys(counts).sort((a, b) => counts[b] - counts[a]);
  sel.replaceChildren(el("option", { value: "" }, t("allPlayers")), ...players.map((p) => el("option", { value: p }, `${p} (${counts[p]})`)));
  sel.value = mapState.lossPlayer;
  sel.onchange = () => {
    mapState.lossPlayer = sel.value;
    drawLosses(team);
  };
  $("loss-kinds").replaceChildren(
    chip(t("allTypes"), mapState.lossKind < 0, () => { mapState.lossKind = -1; drawLosses(team); }),
    ...LOSS_KINDS.map((k, i) => chip(tt("lossKinds", k), mapState.lossKind === i, () => { mapState.lossKind = i; drawLosses(team); }))
  );

  const svg = pitch($("loss-map"), 0, 60);
  const c = cssVar("--bad");
  const match = (l) => (!mapState.lossPlayer || cleanName(l[2]) === mapState.lossPlayer) && (mapState.lossKind < 0 || l[4] === mapState.lossKind);
  const shown = team.losses.filter(match);
  const focused = mapState.lossPlayer || mapState.lossKind >= 0;
  // Context first (faded), then the filtered points on top.
  if (focused) for (const l of team.losses) if (!match(l)) svgEl("circle", { cx: l[0], cy: l[1], r: 0.7, fill: cssVar("--context"), "fill-opacity": 0.35 }, svg);
  for (const l of shown) {
    point(svg, l[0], l[1], 0.95, { fill: c, "fill-opacity": 0.7 }, (e) =>
      showTip(e, cleanName(l[2]), `${tt("lossKinds", LOSS_KINDS[l[4]])} · ${l[3] + 1}'`, `vs ${shortTeam(l[5])}`));
  }
  const ownThird = shown.filter((l) => l[0] < 40).length;
  $("loss-sum").textContent = t("lossSum", { n: shown.length, m: team.matches.length, o: ownThird });
}

function drawConceded(team) {
  resetMapState(currentTeam);
  const st = mapState;
  document.querySelectorAll("#shot-side button").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.side === st.side));
    b.onclick = (e) => { e.stopPropagation(); st.side = b.dataset.side; drawConceded(team); };
  });
  $("shot-title").textContent = t(st.side === "against" ? "concededTitle" : "createdTitle");
  const g = $("goals-only");
  g.setAttribute("aria-pressed", String(st.goals));
  g.onclick = (e) => { e.stopPropagation(); st.goals = !st.goals; drawConceded(team); };
  $("shot-kinds").replaceChildren(
    ...SHOT_KINDS.map(([k, col], i) => chip(tt("shotKinds", k), st.kinds.has(i), () => {
      if (st.kinds.has(i) && st.kinds.size > 1) st.kinds.delete(i); else st.kinds.add(i);
      drawConceded(team);
    }, col))
  );

  const svg = pitch($("conceded-map"), 60, 120);
  const all = st.side === "against" ? team.shots_against : team.shots_for;
  const shown = all.filter((s) => st.kinds.has(s[4]) && (!st.goals || s[3])).sort((a, b) => b[2] - a[2]);
  for (const s of shown) {
    const col = cssVar(SHOT_KINDS[s[4]][1]);
    point(svg, s[0], s[1], Math.max(0.7, Math.sqrt(s[2]) * 4.2),
      { fill: s[3] ? col : "none", "fill-opacity": s[3] ? 0.85 : 0, stroke: col, "stroke-width": 0.35 },
      (e) => showTip(e, `${cleanName(s[5])}${s[3] ? " ⚽" : ""}`, `xG ${num(s[2], 2)} · ${tt("shotKinds", SHOT_KINDS[s[4]][0])}${s[8] ? " · " + t("header") : ""}`, `${s[6] + 1}' · ${st.side === "against" ? "" : "vs "}${shortTeam(s[7])}`));
  }
  const xg = shown.reduce((a, s) => a + s[2], 0);
  const goals = shown.filter((s) => s[3]).length;
  $("shot-sum").textContent = t("shotSum", { n: shown.length, xg: num(xg, 1), g: goals, m: team.matches.length });
}

function drawMetrics(team) {
  const box = $("metrics");
  box.replaceChildren();
  const all = Object.values(DATA.teams);
  for (const [g, keys] of Object.entries(GROUPS)) {
    box.appendChild(el("h3", {}, tt("groups", g)));
    for (const k of keys) {
      const vals = all.map((x) => x.metrics[k]).filter((v) => v !== null && v !== undefined);
      const lo = Math.min(...vals);
      const hi = Math.max(...vals);
      const pos = (v) => (hi > lo ? ((v - lo) / (hi - lo)) * 100 : 50);
      const row = el("div", { class: "mrow" });
      const strip = el("div", { class: "strip" });
      for (const v of vals) {
        const i = el("i");
        i.style.left = pos(v) + "%";
        strip.appendChild(i);
      }
      const me = team.metrics[k];
      if (me !== null && me !== undefined) {
        const b = el("b");
        b.style.left = pos(me) + "%";
        strip.appendChild(b);
      }
      row.append(el("span", { class: "lab" }, tt("metrics", k)), el("span", { class: "val" }, fmtMetric(k, me)), strip, el("span", { class: "rk" }, "#" + team.ranks[k]));
      box.appendChild(row);
    }
  }
}

function drawPlayers(team) {
  renderTable($("key-table"), [
    { key: "player", label: t("colPlayer") },
    { key: "position", label: t("colPos"), fmt: (v) => v || "" },
    { key: "goals", label: t("colGoals") },
    { key: "xg", label: t("colXg"), fmt: (v) => num(v, 2) },
    { key: "xa", label: t("colXa"), fmt: (v) => num(v, 2) },
  ], team.key_players);
  renderTable($("prog-table"), [
    { key: "player", label: t("colPlayer") },
    { key: "passes", label: t("colProgP") },
    { key: "carries", label: t("colProgC") },
  ], team.progressors);
  const dm = team.decision_makers;
  const rows = dm.length > 5 ? [...dm.slice(0, 3), ...dm.slice(-2)] : dm;
  renderTable($("dm-table"), [
    { key: "player", label: t("colPlayer") },
    { key: "passes", label: t("colPasses") },
    { key: "dq", label: t("colDq"), fmt: (v) => signed(v) },
  ], rows, { onRowClick: (r) => openExamples(r.player) });
}

// =====================================================================
// Decision quality
// =====================================================================
let exPlayer;
let exKind = "good";
let exIndex = 0;
let showTab;

function initDecisions() {
  const sel = $("ex-player");
  const players = [...new Set(DATA.examples.map((e) => e.player))];
  const byTeam = {};
  for (const p of players) {
    const team = DATA.examples.find((e) => e.player === p).team;
    (byTeam[team] ||= []).push(p);
  }
  sel.replaceChildren();
  for (const team of Object.keys(byTeam).sort((a, b) => shortTeam(a).localeCompare(shortTeam(b)))) {
    const og = el("optgroup", { label: shortTeam(team) });
    for (const p of byTeam[team].sort()) og.appendChild(el("option", { value: p }, p));
    sel.appendChild(og);
  }
  exPlayer = DATA.decision_table[0].player;
  sel.value = exPlayer;
  sel.addEventListener("change", () => {
    exPlayer = sel.value;
    exIndex = 0;
    drawExample();
  });
  document.querySelectorAll(".chip[data-kind]").forEach((c) =>
    c.addEventListener("click", () => {
      exKind = c.dataset.kind;
      exIndex = 0;
      drawExample();
    })
  );
  $("ex-prev").addEventListener("click", () => step(-1));
  $("ex-next").addEventListener("click", () => step(1));
}

function exList() {
  return DATA.examples.filter((e) => e.player === exPlayer && e.kind === exKind);
}
function step(d) {
  const n = exList().length;
  if (!n) return;
  exIndex = (exIndex + d + n) % n;
  drawExample();
}
function openExamples(player) {
  exPlayer = player;
  exIndex = 0;
  $("ex-player").value = player;
  showTab("decisions");
}

function drawExample() {
  document.querySelectorAll(".chip[data-kind]").forEach((c) => c.setAttribute("aria-pressed", String(c.dataset.kind === exKind)));
  const list = exList();
  const box = $("ex-pitch");
  if (!list.length) {
    box.replaceChildren(el("p", { class: "note" }, t("exNone")));
    $("ex-label").textContent = "";
    return;
  }
  const ex = list[exIndex];
  $("ex-label").textContent = t("exLabel", { team: shortTeam(ex.team), minute: ex.minute + 1, i: exIndex + 1, n: list.length });

  const leg = $("ex-legend");
  leg.replaceChildren();
  const item = (cls, label, style = {}) => {
    const s = el("span");
    const sw = el("i", { class: "sw " + cls });
    Object.assign(sw.style, style);
    s.append(sw, document.createTextNode(label));
    leg.appendChild(s);
  };
  item("", t("legendPasser"), { background: cssVar("--text-primary"), borderRadius: "50%" });
  item("opp", t("legendOpp"));
  item("ramp-ev", t("legendEv"));
  item("", t("legendChosen"), { border: `2px solid ${cssVar("--text-primary")}`, borderRadius: "50%", background: "none" });
  leg.appendChild(el("span", {}, "★ " + t("legendBest")));

  const pts = [ex.passer, ...ex.options, ...ex.opponents];
  const [bx0, bx1, by0, by1] = frameBox(pts);
  const svg = pitch(box, bx0, bx1, by0, by1);
  const k = (bx1 - bx0) / 120; // marker scale follows the zoom
  const evs = ex.options.map((o) => o[3]);
  const lo = Math.min(...evs);
  const hi = Math.max(...evs);
  const best = evs.indexOf(hi);
  const cLo = cssVar("--ev-lo");
  const cHi = cssVar("--ev-hi");
  const ink = cssVar("--text-primary");
  const chosen = ex.options.findIndex((o) => o[4]);
  // pass lines: chosen (solid) and best (dashed) when different
  const drawLine = (o, dash) =>
    svgEl("line", { x1: ex.passer[0], y1: ex.passer[1], x2: o[0], y2: o[1], stroke: ink, "stroke-width": 0.45, "stroke-dasharray": dash, "stroke-opacity": 0.8 }, svg);
  if (chosen >= 0) drawLine(ex.options[chosen], null);
  if (best !== chosen) drawLine(ex.options[best], "1.2 1");

  for (const [x, y] of ex.opponents) svgEl("circle", { cx: x, cy: y, r: 1.25 * k + 0.35, fill: cssVar("--away"), stroke: cssVar("--surface-1"), "stroke-width": 0.3 }, svg);
  ex.options.forEach((o, i) => {
    const f = hi > lo ? (o[3] - lo) / (hi - lo) : 1;
    svgEl("circle", { cx: o[0], cy: o[1], r: 1.6 * k + 0.45, fill: mix(cLo, cHi, f), stroke: cssVar("--surface-1"), "stroke-width": 0.3 }, svg);
    if (i === chosen) svgEl("circle", { cx: o[0], cy: o[1], r: 2.6 * k + 0.7, fill: "none", stroke: ink, "stroke-width": 0.35 }, svg);
    if (i === best) {
      const s = svgEl("text", { x: o[0], y: o[1] - 2.6 * k - 0.9, "text-anchor": "middle", fill: ink, style: `font-size:${3.2 * k + 0.8}px` }, svg);
      s.textContent = "★";
    }
    const hit = svgEl("circle", { cx: o[0], cy: o[1], r: 3.2 * k + 0.8, fill: "transparent" }, svg);
    hoverable(hit, (e) => showTip(e, t("tipOption") + (i === chosen ? " · " + t("legendChosen") : "") + (i === best ? " · ★" : ""), t("tipP", { p: pct(o[2]) }), t("tipEv", { v: num(o[3], 2) })));
  });
  svgEl("circle", { cx: ex.passer[0], cy: ex.passer[1], r: 1.7 * k + 0.45, fill: ink, stroke: cssVar("--surface-1"), "stroke-width": 0.35 }, svg);
}

function drawDecisionTable() {
  renderTable($("dq-table"), [
    { key: "player", label: t("colPlayer"), text: true },
    { key: "team", label: t("colTeam"), text: true, fmt: (v) => shortTeam(v) },
    { key: "passes", label: t("colPasses") },
    { key: "score_oe", label: t("colDq"), fmt: (v) => signed(v) },
    { key: "picked_best", label: t("colBest"), fmt: (v) => pct(v) },
    { key: "top3", label: t("colTop3"), fmt: (v) => pct(v) },
    { key: "completion", label: t("colComp"), fmt: (v) => pct(v) },
    { key: "under_pressure", label: t("colPress"), fmt: (v) => pct(v) },
  ], DATA.decision_table, { sortKey: "score_oe", selected: (r) => r.player === exPlayer, onRowClick: (r) => {
    openExamples(r.player);
    drawDecisionTable();
    window.scrollTo({ top: 0, behavior: "smooth" });
  } });
}

// =====================================================================
// Method
// =====================================================================
function drawMethod() {
  const m = DATA.model;
  const tiles = [
    [t("kAuc"), num(m.auc, 3), t("kAucD", { b: num(m.baseline_auc, 3) })],
    [t("kBrier"), num(m.brier, 3), t("kBrierD")],
    [t("kPasses"), num(m.euro_passes_scored), t("kPassesD")],
    [t("kRel"), num(m.split_half_r, 2), t("kRelD", { n: m.split_half_players })],
  ];
  $("model-kpis").replaceChildren(
    ...tiles.map(([k, v, d]) => {
      const e = el("div", { class: "tile" });
      e.append(el("div", { class: "k" }, k), el("div", { class: "v" }, v), el("div", { class: "d" }, d));
      return e;
    })
  );

  // calibration
  const W = 420, H = 300, L = 44, B = 34, R = 10, T = 10;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
  const sx = (v) => L + v * (W - L - R);
  const sy = (v) => H - B - v * (H - B - T);
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    svgEl("line", { x1: sx(0), x2: sx(1), y1: sy(v), y2: sy(v), class: "gridline" }, svg);
    svgEl("text", { x: L - 6, y: sy(v) + 4, "text-anchor": "end" }, svg).textContent = pct(v);
    svgEl("text", { x: sx(v), y: H - B + 16, "text-anchor": "middle" }, svg).textContent = pct(v);
  }
  svgEl("line", { x1: sx(0), y1: sy(0), x2: sx(1), y2: sy(1), stroke: cssVar("--context"), "stroke-dasharray": "4 3" }, svg);
  const pts = m.calibration;
  svgEl("polyline", { points: pts.map(([a, b]) => `${sx(a)},${sy(b)}`).join(" "), fill: "none", stroke: cssVar("--home"), "stroke-width": 2 }, svg);
  for (const [a, b] of pts) {
    const c = svgEl("circle", { cx: sx(a), cy: sy(b), r: 4.5, fill: cssVar("--home"), stroke: cssVar("--surface-1"), "stroke-width": 2 }, svg);
    hoverable(c, (e) => showTip(e, pct(b, 1), `${t("calX")}: ${pct(a, 1)}`));
  }
  svgEl("text", { x: (L + W - R) / 2, y: H - 2, "text-anchor": "middle" }, svg).textContent = t("calX");
  const yl = svgEl("text", { x: 12, y: (H - B) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(H - B) / 2})` }, svg);
  yl.textContent = t("calY");
  $("cal-chart").replaceChildren(svg);

  // value surface
  const grid = DATA.value_grid;
  const ny = grid.length, nx = grid[0].length;
  const vsvg = pitch($("value-map"));
  const flat = grid.flat().filter((v) => v > 0);
  const max = Math.max(...flat);
  const min = Math.min(...flat);
  const f = (v) => Math.log(Math.max(v, min) / min) / Math.log(max / min); // log scale: 0.3% .. 25%
  const cLo = cssVar("--ev-lo"), cHi = cssVar("--ev-hi");
  const g = svgEl("g", {}, null);
  grid.forEach((row, j) =>
    row.forEach((v, i) => {
      const r = svgEl("rect", { x: (i * 120) / nx, y: (j * 80) / ny, width: 120 / nx + 0.05, height: 80 / ny + 0.05, fill: mix(cLo, cHi, f(v)) }, g);
      hoverable(r, (e) => showTip(e, num(v, 1) + "%"));
    })
  );
  vsvg.insertBefore(g, vsvg.firstChild);
}

// =====================================================================
function drawAll(tab) {
  if (tab === "report") drawReport();
  if (tab === "decisions") {
    drawExample();
    drawDecisionTable();
  }
  if (tab === "method") drawMethod();
}

lang = detectLang();
applyStatic();
fetch("data.json?v=3")
  .then((r) => r.json())
  .then((data) => {
    DATA = data;
    initReport();
    initDecisions();
    let active = "report";
    showTab = initTabs((name) => {
      active = name;
      drawAll(name);
    });
    document.querySelectorAll(".langs button").forEach((b) =>
      b.addEventListener("click", () => {
        lang = b.dataset.lang;
        localStorage.setItem("lang", lang);
        applyStatic();
        drawAll(active);
      })
    );
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => drawAll(active));
  });
