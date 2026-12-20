// The story page. Data: data/story.json (written by scripts/site/build_site.py from the release audit-2026-hasdeo
// and reference/), chips/chips.json (scripts/site/make_point_chips.py) and layers.json (the plain release list).

const REPO = "https://github.com/Alternateacc-1/deforestation-monitor-india";
const STYLE = "https://tiles.openfreemap.org/styles/positron";
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
const $ = (id) => document.getElementById(id);

// What each group (stratum) of the validation sample means, from docs/PREREGISTRATION.md (2026-12-11).
const STRATA = {
  "1a": { name: "Both models mapped change", map: "Forest, then not forest: mapped change, by the U-Net and by LightGBM.", side: "loss" },
  "1b": { name: "Only the U-Net mapped change", map: "Forest, then not forest: mapped change by the U-Net; LightGBM did not map change here.", side: "loss" },
  "2": { name: "Forest both winters", map: "Forest in both winters.", side: "forest" },
  "3": { name: "Score fell, not mapped", map: "Forest, then not forest, but not mapped as change (below the change rule).", side: "fell" },
  "4": { name: "Everything else", map: "Not forest in the first winter.", side: "other" },
};
const ORDER = ["1a", "1b", "2", "3", "4"]; // integer-like keys would otherwise come first
const WORD = { forest: "forest", "non-forest": "not forest", unsure: "unsure" };
const RESULT = {
  loss: "forest loss",
  "not loss": "no forest loss",
  undecided: "undecided: an unsure answer leaves it open",
};
const WINTERS = ["Dec 2024-Jan 2025", "Dec 2025-Jan 2026"];

function personSide(p) {
  if (p.result === "undecided") return "unsure";
  if (p.result === "loss") return "loss";
  return p.person[0] === "forest" && p.person[1] === "forest" ? "forest" : "other";
}

function markClass(p) {
  return `mark l-${STRATA[p.stratum].side} r-${personSide(p)}`;
}

function markLabel(p) {
  const s = STRATA[p.stratum];
  return `Place ${p.id}. Map: ${s.name}. Me: ${p.person.map((a) => WORD[a]).join(", then ")}.`;
}

// ---------- projection shared by the sketch and the marks ----------

const merc = ([lon, lat]) => [((lon + 180) / 360), (1 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / Math.PI) / 2];

function ringOf(geom) {
  return geom.type === "Polygon" ? geom.coordinates[0] : geom.coordinates[0][0];
}

function bounds(geom) {
  const ring = ringOf(geom);
  const lons = ring.map((c) => c[0]);
  const lats = ring.map((c) => c[1]);
  return [[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]];
}

function sketchProjection(box, w, h, pad) {
  const [x0, y1] = merc(box[0]);
  const [x1, y0] = merc(box[1]);
  const k = Math.min((w - 2 * pad) / (x1 - x0), (h - 2 * pad) / (y1 - y0));
  const ox = (w - k * (x1 - x0)) / 2;
  const oy = (h - k * (y1 - y0)) / 2;
  return (c) => {
    const [x, y] = merc(c);
    return [ox + k * (x - x0), oy + k * (y - y0)];
  };
}

// ---------- state ----------

const state = { story: null, map: null, project: null, filter: "all", selected: null, flown: false, tallyMarks: {}, plateMarks: {} };

function plateSize() {
  const r = $("plate").querySelector(".plate-frame").getBoundingClientRect();
  return [r.width, r.height];
}

function drawSketch() {
  const { story } = state;
  const [w, h] = plateSize();
  const box = bounds(story.area);
  const project = sketchProjection(box, w, h, Math.min(w, h) * 0.08);
  if (!state.map) state.project = project;
  const svg = $("sketch");
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const path = (ring) => "M" + ring.map((c) => project(c).map((v) => v.toFixed(1)).join(",")).join("L") + "Z";
  const first = !svg.dataset.drawn && !reduceMotion.matches;
  const square = path(ringOf(story.area));
  const patches = story.patches
    .map((f) => (f.geometry.type === "Polygon" ? [f.geometry.coordinates] : f.geometry.coordinates).map((poly) => path(poly[0])).join(""))
    .join("");
  svg.innerHTML = `<path class="square${first ? " draw" : ""}" d="${square}"/><path class="patch${first ? " draw" : ""}" d="${patches}"/>`;
  const sq = svg.querySelector(".square");
  sq.style.setProperty("--len", sq.getTotalLength());
  svg.dataset.drawn = "1";
}

function placeMarks() {
  if (!state.project) return;
  for (const p of state.story.points) {
    const [x, y] = state.project([p.lon, p.lat]);
    state.plateMarks[p.id].style.transform = `translate(${x}px, ${y}px)`;
  }
}

// ---------- the tally ----------

function inFilter(p) {
  return state.filter === "all" || p.stratum === state.filter;
}

function buildTally() {
  const { story } = state;
  const tally = $("tally");
  const marks = $("marks");
  for (const key of ORDER) {
    const s = STRATA[key];
    const group = document.createElement("div");
    group.className = "tally-group";
    group.dataset.stratum = key;
    group.innerHTML = `<h3>${s.name}</h3><div class="row"></div>`;
    for (const p of story.points.filter((q) => q.stratum === key)) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = markClass(p);
      b.setAttribute("aria-label", markLabel(p));
      b.setAttribute("aria-pressed", "false");
      b.addEventListener("click", () => select(p.id));
      group.querySelector(".row").append(b);
      state.tallyMarks[p.id] = b;
      const m = document.createElement("span");
      m.className = markClass(p);
      m.hidden = true;
      m.addEventListener("click", () => select(p.id));
      marks.append(m);
      state.plateMarks[p.id] = m;
    }
    tally.append(group);
  }
  const filters = $("filters");
  const options = [["all", "All", story.points.length], ...ORDER.map((k) => [k, STRATA[k].name, story.counts[k].points])];
  for (const [key, name, n] of options) {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.filter = key;
    b.setAttribute("aria-pressed", String(key === "all"));
    b.innerHTML = `${name}<span class="n">${n}</span>`;
    b.addEventListener("click", () => setFilter(key));
    filters.append(b);
  }
  setFilter("all");
}

function summaryText() {
  const { counts } = state.story;
  const keys = state.filter === "all" ? Object.keys(counts) : [state.filter];
  const c = keys.reduce((a, k) => ({ points: a.points + counts[k].points, decided: a.decided + counts[k].decided, loss: a.loss + counts[k].loss, undecided: a.undecided + counts[k].undecided }), { points: 0, decided: 0, loss: 0, undecided: 0 });
  const where = state.filter === "all" ? `Of all ${c.points} places` : `${STRATA[state.filter].name}: of these ${c.points} places`;
  const unsure = c.undecided ? ` ${c.undecided} I could not decide.` : "";
  return `${where}, I could decide ${c.decided}. I found forest loss at ${c.loss} of them.${unsure}`;
}

function setFilter(key) {
  state.filter = key;
  for (const b of $("filters").children) b.setAttribute("aria-pressed", String(b.dataset.filter === key));
  for (const g of $("tally").children) g.classList.toggle("dim", key !== "all" && g.dataset.stratum !== key);
  for (const p of state.story.points) state.plateMarks[p.id].classList.toggle("dim", !inFilter(p));
  $("summary").textContent = summaryText();
}

function select(id) {
  const p = state.story.points.find((q) => q.id === id);
  if (state.selected) {
    state.tallyMarks[state.selected].setAttribute("aria-pressed", "false");
    state.plateMarks[state.selected].classList.remove("on");
    if (!state.flown) state.plateMarks[state.selected].hidden = true;
  }
  state.selected = id;
  state.tallyMarks[id].setAttribute("aria-pressed", "true");
  const m = state.plateMarks[id];
  m.classList.add("on");
  m.hidden = false;
  placeMarks();
  const s = STRATA[p.stratum];
  const card = $("card");
  card.hidden = false;
  card.innerHTML = `<h3><span class="${markClass(p)}" aria-hidden="true"></span>Place ${p.id}</h3>
    <dl><dt>Group</dt><dd>${s.name}</dd>
    <dt>The map said</dt><dd>${s.map}</dd>
    <dt>I said</dt><dd>${WINTERS[0]}: ${WORD[p.person[0]]}<br>${WINTERS[1]}: ${WORD[p.person[1]]}</dd>
    <dt>Result</dt><dd>${RESULT[p.result]}</dd></dl>`;
  if (state.map) {
    const go = { center: [p.lon, p.lat], zoom: 14 };
    reduceMotion.matches ? state.map.jumpTo(go) : state.map.flyTo({ ...go, duration: 1600 });
  }
}

// The signature move: the marks leave the tally and land on their places on the map, and come back.
function fly() {
  const toMap = !state.flown;
  const frame = $("plate").querySelector(".plate-frame").getBoundingClientRect();
  if (state.map && toMap) state.map.fitBounds(bounds(state.story.area), { padding: 40, duration: 0 });
  placeMarks();
  const finish = () => {
    state.flown = toMap;
    $("tally").classList.toggle("flown", toMap);
    for (const p of state.story.points) state.plateMarks[p.id].hidden = !toMap && p.id !== state.selected;
    $("fly").textContent = toMap ? "Back to the tally" : "Put them on the map";
    $("fly").setAttribute("aria-pressed", String(toMap));
  };
  if (reduceMotion.matches) return finish();
  for (const p of state.story.points) state.plateMarks[p.id].hidden = true;
  const starts = state.story.points.map((p) => state.tallyMarks[p.id].getBoundingClientRect()); // reads, then writes
  const runs = state.story.points.map((p, i) => {
    const t = starts[i];
    const [x, y] = state.project([p.lon, p.lat]);
    const a = [t.left + t.width / 2, t.top + t.height / 2];
    const b = [frame.left + x, frame.top + y];
    const [from, to] = toMap ? [a, b] : [b, a];
    const f = document.createElement("span");
    f.className = `${markClass(p)} flyer`;
    f.style.cssText = `left:${from[0] - 8}px;top:${from[1] - 8}px;width:16px;height:16px`;
    document.body.append(f);
    const lift = -40 - (i % 7) * 6;
    const anim = f.animate(
      [
        { transform: "translate(0,0) scale(1)" },
        { transform: `translate(${(to[0] - from[0]) / 2}px,${(to[1] - from[1]) / 2 + lift}px) scale(1.2)`, offset: 0.5 },
        { transform: `translate(${to[0] - from[0]}px,${to[1] - from[1]}px) scale(0.9)` },
      ],
      { duration: 1100, delay: i * 12, easing: "cubic-bezier(0.16, 1, 0.3, 1)", fill: "forwards" },
    );
    return anim.finished.then(() => f.remove());
  });
  Promise.all(runs).then(finish);
}

// ---------- the map (vector tiles only; the sketch stays if it cannot load) ----------

async function baseStyle() {
  const style = await (await fetch(STYLE)).json();
  // vector only: drop raster sources and any layer that uses them
  const raster = Object.keys(style.sources).filter((k) => style.sources[k].type.startsWith("raster"));
  for (const k of raster) delete style.sources[k];
  // no sprite either (its icons are a PNG): keep text labels, drop icon-only symbols
  delete style.sprite;
  style.layers = style.layers.filter(
    (l) => !raster.includes(l.source) && !["raster", "hillshade"].includes(l.type) && !(l.layout && l.layout["icon-image"] && !l.layout["text-field"]),
  );
  for (const l of style.layers) if (l.layout) delete l.layout["icon-image"];
  const paint = { background: ["background-color", "#f3f5f1"], park: ["fill-color", "#e4ebe3"], water: ["fill-color", "#c8d5d8"], landcover_wood: ["fill-color", "#dfe8de"] };
  for (const l of style.layers) {
    if (paint[l.id]) l.paint = { ...l.paint, [paint[l.id][0]]: paint[l.id][1] };
  }
  return style;
}

async function loadMap() {
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = "vendor/maplibre-gl-6.23.0/maplibre-gl.css";
  const css = new Promise((ok) => link.addEventListener("load", ok, { once: true }));
  document.head.append(link);
  const [{ Map }, style] = await Promise.all([import("./vendor/maplibre-gl-6.23.0/maplibre-gl.mjs"), baseStyle(), css]);
  const map = new Map({
    container: "map",
    style,
    bounds: bounds(state.story.area),
    fitBoundsOptions: { padding: 40 },
    cooperativeGestures: true,
    attributionControl: false,
    dragRotate: false,
    pitchWithRotate: false,
  });
  map.on("load", () => {
    map.addSource("area", { type: "geojson", data: { type: "Feature", geometry: state.story.area, properties: {} } });
    map.addSource("patches", { type: "geojson", data: { type: "FeatureCollection", features: state.story.patches } });
    map.addLayer({ id: "area", type: "line", source: "area", paint: { "line-color": "#1e2b25", "line-width": 1.4 } });
    map.addLayer({ id: "patches", type: "fill", source: "patches", paint: { "fill-color": "#b07a12", "fill-opacity": 0.85 } });
    map.addLayer({ id: "patch-edge", type: "line", source: "patches", paint: { "line-color": "#7a520a", "line-width": 1 } });
    map.on("click", "patches", (e) => showPatch(e.features[0].properties));
    map.on("mouseenter", "patches", () => (map.getCanvas().style.cursor = "pointer"));
    map.on("mouseleave", "patches", () => (map.getCanvas().style.cursor = ""));
    state.map = map;
    state.project = (c) => {
      const pt = map.project(c);
      return [pt.x, pt.y];
    };
    map.on("move", placeMarks);
    placeMarks();
    state.opening.then(() => {
      $("map").classList.add("ready");
      $("sketch").classList.add("gone");
    });
  });
}

function showPatch(props) {
  const panel = $("patch");
  const n = Number(props.id.split("-").pop());
  panel.hidden = false;
  panel.innerHTML = `<button class="close" type="button" aria-label="Close"><svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><path d="M2 2l10 10M12 2L2 12" stroke="currentColor" stroke-width="1.6"/></svg></button>
    <h3>Patch ${n}: ${props.area_ha} ha</h3>
    <div class="wipe" style="width:100%">
      <img width="64" height="64" src="data/story/chips/${props.chip_after}" alt="The patch in Dec 2025-Jan 2026, outlined in yellow">
      <img id="patch-before" width="64" height="64" src="data/story/chips/${props.chip_before}" alt="The patch in Dec 2024-Jan 2025, outlined in yellow" style="clip-path: inset(0 calc(100% - var(--cut, 50%)) 0 0)">
      <span class="tag before">2024-25</span><span class="tag after">2025-26</span>
    </div>
    <label class="sr-only" for="patch-range">Show more of the first or second winter</label>
    <input type="range" id="patch-range" min="0" max="100" value="50" style="width:100%;accent-color:#2e5e48">
    <p style="margin:0.3rem 0 0;font-size:0.82rem">Release chips of audit-2026-hasdeo, patch edge in yellow. Contains modified Copernicus Sentinel data 2024-2026.</p>`;
  const wipe = panel.querySelector(".wipe");
  panel.querySelector("#patch-range").addEventListener("input", (e) => wipe.style.setProperty("--cut", `${e.target.value}%`));
  panel.querySelector(".close").addEventListener("click", () => (panel.hidden = true));
}

// ---------- your turn ----------

async function buildGame() {
  const info = await (await fetch("chips/chips.json")).json();
  const points = info.points.map((id) => state.story.points.find((p) => p.id === id));
  let i = 0;
  let matched = 0;
  let compared = 0;
  const wipe = $("wipe");
  $("wipe-range").addEventListener("input", (e) => wipe.style.setProperty("--cut", `${e.target.value}%`));
  wipe.insertAdjacentHTML("beforeend", '<span class="tag before">2024-25</span><span class="tag after">2025-26</span>');
  const show = () => {
    const p = points[i];
    const pad = String(p.id).padStart(2, "0");
    $("game-progress").textContent = `Place ${i + 1} of ${points.length}`;
    $("chip-before").src = `chips/point${pad}_dj2025.png`;
    $("chip-before").alt = `Winter ${WINTERS[0]} around the place`;
    $("chip-after").src = `chips/point${pad}_dj2026.png`;
    $("chip-after").alt = `Winter ${WINTERS[1]} around the place`;
    const guesses = [null, null];
    const q = $("game-questions");
    q.innerHTML = WINTERS.map(
      (w, k) => `<div class="question"><p>Forest in ${w}?</p><div class="answers" role="group" aria-label="Forest in ${w}?">
        <button class="answer" type="button" data-k="${k}" data-a="forest" aria-pressed="false">Forest</button>
        <button class="answer" type="button" data-k="${k}" data-a="non-forest" aria-pressed="false">Not forest</button></div></div>`,
    ).join("");
    q.querySelectorAll(".answer").forEach((b) =>
      b.addEventListener("click", () => {
        const k = Number(b.dataset.k);
        guesses[k] = b.dataset.a;
        b.parentElement.querySelectorAll(".answer").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
        if (guesses.every(Boolean)) reveal(p, guesses);
      }),
    );
  };
  const reveal = (p, guesses) => {
    $("game-questions").querySelectorAll(".answer").forEach((b) => (b.disabled = true));
    let same = 0;
    let sure = 0;
    p.person.forEach((a, k) => {
      if (a === "unsure") return;
      sure += 1;
      same += a === guesses[k];
    });
    matched += same;
    compared += sure;
    const line = sure === 0 ? "I was unsure about both winters here." : same === sure ? "You saw what I saw." : same === 0 ? "We disagreed." : "We agreed on one winter.";
    const div = document.createElement("div");
    div.className = "reveal";
    div.innerHTML = `<p class="match">${line}</p>
      <p>I said ${WORD[p.person[0]]}, then ${WORD[p.person[1]]}. Result: ${RESULT[p.result]}.<br>
      The map's group: ${STRATA[p.stratum].name}. ${STRATA[p.stratum].map}</p>`;
    const next = document.createElement("button");
    next.className = "next";
    next.type = "button";
    next.textContent = i + 1 < points.length ? "Next place" : "Start again";
    next.addEventListener("click", () => {
      i = (i + 1) % points.length;
      if (i === 0) matched = compared = 0;
      $("game-score").textContent = "";
      show();
      $("game-questions").querySelector(".answer").focus();
    });
    div.append(next);
    $("game-questions").append(div);
    $("game-score").textContent = `So far you matched my answer ${matched} times out of ${compared} where I was sure.`;
  };
  show();
}

// ---------- model and person ----------

// Overall accuracy and SE as written in docs/RESULTS.md (key results, second row).
const ACCURACY = [
  { region: "Hasdeo", note: "out-of-fold models", rows: [["U-Net", "unet", 77.0, 4.8], ["LightGBM", "lgbm", 79.7, 4.8], ["NDVI threshold", "ndvi", 79.7, 4.8]] },
  { region: "Singrauli", note: "released models, held out", rows: [["U-Net", "unet", 86.2, 4.1], ["LightGBM", "lgbm", 87.1, 4.0], ["NDVI threshold", "ndvi", 83.0, 4.7]] },
];

function drawDotplot() {
  const svg = $("dotplot");
  // drawn at the figure's real width, so the text keeps its size on phones
  const W = Math.max(320, Math.round(svg.getBoundingClientRect().width) || 640);
  const left = W < 520 ? 104 : 150, right = 56, rowH = 30, lo = 65, hi = 95;
  const x = (v) => left + ((v - lo) / (hi - lo)) * (W - left - right);
  let y = 10;
  let out = "";
  for (let t = lo; t <= hi; t += 5) out += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="0" y2="250"/>`;
  for (const g of ACCURACY) {
    y += 22;
    out += `<text class="region" x="0" y="${y}">${g.region}</text><text x="${left}" y="${y}">${g.note}</text>`;
    y += 8;
    for (const [name, cls, v, se] of g.rows) {
      y += rowH;
      out += `<text class="label" x="0" y="${y + 5}">${name}</text>
        <line class="se" x1="${x(v - se)}" x2="${x(v + se)}" y1="${y}" y2="${y}"/>
        <line class="se" x1="${x(v - se)}" x2="${x(v - se)}" y1="${y - 5}" y2="${y + 5}"/>
        <line class="se" x1="${x(v + se)}" x2="${x(v + se)}" y1="${y - 5}" y2="${y + 5}"/>
        <circle class="dot ${cls}" cx="${x(v)}" cy="${y}" r="7"/>
        <text class="value" x="${x(v + se) + 6}" y="${y + 5}">${v.toFixed(1)}%</text>`;
    }
    y += 30;
  }
  y += 24;
  for (let t = lo; t <= hi; t += W < 520 ? 10 : 5) out += `<text x="${x(t)}" y="${y}" text-anchor="middle">${t}%</text>`;
  y += 34;
  out += `<g class="tenbar"><line x1="${x(70)}" x2="${x(80)}" y1="${y}" y2="${y}"/><line x1="${x(70)}" x2="${x(70)}" y1="${y - 6}" y2="${y + 6}"/>
    <line x1="${x(80)}" x2="${x(80)}" y1="${y - 6}" y2="${y + 6}"/></g>
    <text x="${x(80) + 10}" y="${y + 5}">10 points</text>
    <text x="0" y="${y + 30}">Smaller differences are unlikely to be detected.</text>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${y + 40}`);
  svg.innerHTML = out;
}

// ---------- statement, timeline, releases ----------

function fillText() {
  const { story } = state;
  $("release-statement").textContent = story.statement;
  const fmt = (d) => new Date(`${d}T00:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
  const date = Object.fromEntries(story.dates.map((d) => [d.tag, d.published]));
  $("story-date").textContent = fmt(date[story.tag]);
  const items = $("timeline").querySelectorAll("time");
  items[0].dateTime = date["models-v2"];
  items[0].textContent = fmt(date["models-v2"]);
  items[1].dateTime = date[story.tag];
  items[1].textContent = fmt(date[story.tag]);
}

async function listReleases() {
  const list = $("layers");
  try {
    const layers = await (await fetch("layers.json")).json();
    list.innerHTML = "";
    for (const l of layers) {
      const li = document.createElement("li");
      li.innerHTML = `<a href="${REPO}/releases/tag/${l.tag}">${l.tag}</a>${l.maps ? "" : " (insufficient data, no maps)"}`;
      list.append(li);
    }
    if (!layers.length) list.innerHTML = "<li>No yearly release has been published yet.</li>";
  } catch {
    list.innerHTML = `<li><a href="${REPO}/releases">All releases on GitHub</a></li>`;
  }
}

// ---------- start ----------

async function main() {
  drawDotplot();
  listReleases();
  state.story = await (await fetch("data/story.json")).json();
  fillText();
  drawSketch();
  const drawn = document.querySelector("#sketch .patch.draw");
  state.opening = drawn
    ? Promise.race([new Promise((ok) => drawn.addEventListener("animationend", ok, { once: true })), new Promise((ok) => setTimeout(ok, 2500))])
    : Promise.resolve();
  buildTally();
  $("fly").addEventListener("click", fly);
  buildGame();
  let sized = false;
  new ResizeObserver(() => {
    if (!sized) return (sized = true); // the first call comes at once: keep the opening animation
    drawSketch();
    placeMarks();
  }).observe($("plate").querySelector(".plate-frame"));
  const start = () => loadMap().catch(() => {});
  "requestIdleCallback" in window ? requestIdleCallback(start, { timeout: 1500 }) : setTimeout(start, 300);
}

main();
