// "Spot the change": the land is the board. The visitor answers before my answer and the map's are shown.
// Nothing is stored or sent.

const ROUNDS = 5;
const ANSWERS = [["loss", "Forest lost"], ["not loss", "No forest lost"], ["undecided", "Can't tell"]];
const pause = (ms) => new Promise((ok) => setTimeout(ok, ms));

/** What I answered at a place, in words. */
export function myAnswer(p) {
  if (p.result === "loss") return "forest lost";
  if (p.result === "undecided") return "I couldn't settle this one";
  return p.person[0] === "forest" ? "no forest lost, still forest" : "no forest lost, it was not forest in either winter";
}

/** The published patch a mapped place lies in. */
export function patchAt(story, p) {
  const inside = (ring) =>
    ring.reduce((odd, [x1, y1], i) => {
      const [x0, y0] = ring[(i || ring.length) - 1];
      return y1 > p.lat !== y0 > p.lat && p.lon < ((x0 - x1) * (p.lat - y1)) / (y0 - y1) + x1 ? !odd : odd;
    }, false);
  return p.mapped ? story.patches.find((f) => inside(f.geometry.coordinates[0])) : null;
}

/** The one switch of the page: the same ground, one winter later. */
export function winterSwitch(stage, button, say) {
  const set = (winter) => {
    stage.set({ winter });
    button.setAttribute("aria-pressed", String(winter === 2));
  };
  button.addEventListener("click", () => {
    set(stage.winter === 1 ? 2 : 1);
    say(`Winter ${stage.winter === 1 ? "2024-25" : "2025-26"}`);
  });
  return set;
}

function shuffle(list) {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

export function createGame(stage, story, chips, say, $) {
  const card = $("game-card");
  const act = $("check");
  const { cameras } = stage;
  const seen = new Set();
  let round = []; // { p, answer } per answered place
  let deck = [];
  let hard = false; // the second round: places I could not settle
  let now = null; // the place on the board
  let answered = false;
  let setWinter = () => {};
  let turn = 0;

  /** The game owns the land only while its act is on. */
  const active = () => document.documentElement.dataset.now === "check";
  const winter = () => (card.querySelector("[data-winter]")?.getAttribute("aria-pressed") === "true" ? 2 : 1);
  const same = () => round.filter((r) => r.answer === r.p.result).length;
  const at = (p) => [p.lon, p.lat];
  const markOf = (r, who, side) => ({ lon: r.p.lon, lat: r.p.lat, kind: who === "you" ? r.answer : r.p.result, who, offset: side ? [side, 0] : [0, 0] });
  const chip = (p) => ({ name: `chips/point${String(p.id).padStart(2, "0")}_dj`, px: chips.size_px, at: chips.point_pixel[p.id], place: at(p) });

  function scale() {
    const { zoom } = goal().camera;
    const metre = (512 * 2 ** zoom) / (40075016.7 * Math.cos((22.8 * Math.PI) / 180));
    $("scale").style.setProperty("--hectare", `${(100 * metre).toFixed(1)}px`);
  }

  function view(duration = 1400) {
    $("scale").hidden = !now;
    act.classList.toggle("playing", Boolean(now));
    if (now) {
      scale();
      const last = round.at(-1);
      const patch = answered && patchAt(story, now);
      stage.show({ here: at(now), chip: chip(now), winter: winter(), only: patch ? patch.properties.id : null, marks: answered ? [markOf(last, "you", -17), markOf(last, "me", 17)] : [] });
      return stage.go(cameras.place(at(now)), duration);
    }
    if (!round.length) {
      const p = deck.at(-1); // the first place is already on the board
      stage.show({ here: at(p), chip: chip(p) });
      return stage.go(cameras.place(at(p)), duration);
    }
    stage.show({ winter: 2, patches: true, route: round.map((r) => r.p), marks: round.flatMap((r) => [markOf(r, "you", -17), markOf(r, "me", 17)]) });
    return stage.go(cameras.route(round.map((r) => r.p)), duration);
  }

  /** Where the camera of the game stands, and in which winter. */
  function goal() {
    if (now) return { camera: cameras.place(at(now)), winter: winter() };
    if (round.length) return { camera: cameras.route(round.map((r) => r.p)), winter: 2 };
    return { camera: cameras.place(at(deck.at(-1))), winter: 1 };
  }

  async function next() {
    const mine = (turn += 1);
    now = deck.pop();
    seen.add(now.id);
    answered = false;
    card.innerHTML = `<div class="look"><p class="progress" tabindex="-1">${hard ? "Hard one" : "Place"} ${round.length + 1} of ${ROUNDS}<span>: compare both winters</span></p>
      <button type="button" class="toggle big" data-winter aria-pressed="false" disabled>Show next winter</button></div>
      <div class="ask"><h2 id="ask">Did forest go inside the small square?</h2>
      <div class="answers" role="group" aria-labelledby="ask">${ANSWERS.map(([v, t], i) => `<button type="button" data-answer="${v}"><kbd>${i + 1}</kbd>${t}</button>`).join("")}</div></div>
      <div class="told"></div>`;
    const flip = card.querySelector("[data-winter]");
    setWinter = winterSwitch(stage, flip, say);
    card.querySelectorAll("[data-answer]").forEach((b) => b.addEventListener("click", () => tell(b.dataset.answer)));
    card.querySelector(".progress").focus({ preventScroll: true });
    await view();
    await stage.ready(); // both winters are there before one can be swapped for the other
    if (mine === turn) flip.disabled = false;
  }

  async function tell(answer) {
    const mine = (turn += 1);
    answered = true;
    round.push({ p: now, answer });
    const patch = patchAt(story, now);
    const end = round.length >= ROUNDS;
    card.querySelector("[data-winter]").disabled = false;
    card.querySelector(".ask").remove();
    card.querySelector(".progress span").remove();
    card.querySelector(".told").innerHTML = `<dl id="facts"><div class="you"><dt>You</dt><dd>${ANSWERS.find(([v]) => v === answer)[1]}</dd></div>
      <div class="me"><dt>My check</dt><dd>${myAnswer(now)}</dd></div>
      <div class="map-said"><dt>The model's map</dt><dd>${patch ? '<span class="marked"></span>marked change here' : "marked nothing here"}</dd></div></dl>
      <div class="row"><button type="button" class="main" data-next aria-describedby="facts">${end ? "See your route" : "Next place"}</button>
      ${!end && round.length >= 3 && !hard ? '<button type="button" data-stop>Stop here</button>' : ""}</div>`;
    const go = card.querySelector("[data-next]");
    go.addEventListener("click", end ? finish : next);
    card.querySelector("[data-stop]")?.addEventListener("click", finish);
    go.focus({ preventScroll: true });
    // on the land, one after the other: your mark, mine, then what the map drew
    const r = round.at(-1);
    setWinter(2);
    stage.set({ marks: [markOf(r, "you", -17)] });
    await pause(500);
    if (mine !== turn || !active()) return; // the view draws them when the visitor comes back
    stage.set({ marks: [markOf(r, "you", -17), markOf(r, "me", 17)] });
    await pause(600);
    if (mine !== turn || !active() || !patch) return;
    stage.trace(patch.geometry);
    stage.set({ only: patch.properties.id });
  }

  function deal(difficult) {
    hard = difficult;
    const left = story.points.filter((p) => !seen.has(p.id) && (!hard || p.result === "undecided"));
    deck = shuffle(left.length >= ROUNDS ? left : story.points.filter((p) => !hard || p.result === "undecided"));
    // of the five drawn, the one farthest from the edge of the square comes first: the way down ends there
    const [west, south, east, north] = stage.bounds;
    const inside = (p) => Math.min(p.lon - west, east - p.lon, p.lat - south, north - p.lat);
    deck.push(...deck.splice(-ROUNDS).sort((a, b) => inside(a) - inside(b)));
  }

  function start(difficult) {
    if (difficult || round.length) deal(difficult);
    round = [];
    next();
  }

  function finish() {
    turn += 1;
    now = null;
    const called = round.filter((r) => r.answer !== "undecided").length;
    const unsure = story.points.filter((p) => p.result === "undecided").length;
    card.innerHTML = `<div class="rules">${
      hard
        ? `<h2 tabindex="-1">You would call ${called} of these ${round.length}.</h2>
           <p>These are the hard ones, not a fair sample. A call here doesn't make either of us right.</p>`
        : `<h2 tabindex="-1">You and I gave the same answer at ${same()} of ${round.length}.</h2>
           <p>I am not an answer key: at ${unsure} of the ${story.points.length} places I couldn't decide either. Half of the ${story.points.length} places were chosen inside mapped change, so this is not a score of the map.</p>`
    }
      <p class="small">Your route across the forest. Blue marks are yours, white ones mine.</p>
      <div class="row">${hard ? '<button type="button" class="main" data-again>Five new places</button>' : '<button type="button" class="main" data-hard>Five I couldn\'t settle</button>'}
      <a class="button" href="#map">Explore the map</a>
      <button type="button" data-save>Save as a picture</button><button type="button" data-share hidden>Share it</button></div></div>`;
    card.querySelector("[data-hard]")?.addEventListener("click", () => start(true));
    card.querySelector("[data-again]")?.addEventListener("click", () => start(false));
    card.querySelector("[data-save]").addEventListener("click", async () => {
      const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(await picture()), download: "hasdeo-by-eye.png" });
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
    const share = card.querySelector("[data-share]");
    const probe = new File([""], "hasdeo-by-eye.png", { type: "image/png" });
    share.hidden = !navigator.canShare?.({ files: [probe] });
    share.addEventListener("click", async () => {
      const file = new File([await picture()], probe.name, { type: "image/png" });
      navigator.share({ files: [file] }).catch(() => {}); // closing the share sheet is not an error
    });
    card.querySelector("h2").focus({ preventScroll: true });
    view();
  }

  /** The route over the winter picture, drawn in the browser. */
  async function picture() {
    const c = Object.assign(document.createElement("canvas"), { width: 1200, height: 630 });
    const g = c.getContext("2d");
    const land = Object.assign(new Image(), { src: "basemap/still_dj2026.webp" });
    await Promise.all([land.decode(), ...["700 64px 'National Park'", "400 26px 'Atkinson Hyperlegible'"].map((f) => document.fonts.load(f))]);
    const [west, south, east, north] = stage.bounds;
    const top = 420; // rows of the still left out above the strip
    const k = 1200 / land.width;
    g.drawImage(land, 0, top / k, land.width, 630 / k, 0, 0, 1200, 630);
    const spots = round.map(({ p }) => [((p.lon - west) / (east - west)) * 1200, ((north - p.lat) / (north - south)) * land.height * k - top]);
    const inside = spots.filter(([, y]) => y > 20 && y < 420);
    for (const [width, paint] of [[9, "#16181c"], [4, "#ffffff"]]) {
      g.lineWidth = width;
      g.strokeStyle = paint;
      g.beginPath();
      inside.forEach(([x, y]) => g.lineTo(x, y));
      g.stroke();
      g.lineWidth = width / 2;
      inside.forEach(([x, y]) => (g.beginPath(), g.arc(x, y, 15, 0, 2 * Math.PI), g.stroke()));
      // the same marker as on the land: at this size the square of 1 ha is drawn larger than it is
      inside.forEach(([x, y]) => ((g.fillStyle = paint), g.fillRect(x - width / 2 - 2, y - width / 2 - 2, width + 4, width + 4)));
    }
    g.fillStyle = "#f3f4f2";
    g.fillRect(0, 430, 1200, 200);
    g.fillStyle = "#16181c";
    g.font = "700 64px 'National Park'";
    g.fillText(hard ? `I would call ${round.filter((r) => r.answer !== "undecided").length} of these ${round.length} hard places.` : `We gave the same answer at ${same()} of ${round.length}.`, 50, 510);
    g.font = "400 26px 'Atkinson Hyperlegible'";
    g.fillText("Did forest go inside the small square? Hasdeo Arand. Picture: winter 2025-26, natural colour, Copernicus Sentinel-2.", 50, 558);
    g.fillText(document.querySelector("link[rel=canonical]").href.replace("https://", ""), 50, 596);
    return new Promise((ok) => c.toBlob(ok, "image/png"));
  }

  card.querySelector("[data-start]").addEventListener("click", () => start(false));

  // extras: keys 1 to 3, and holding the picture to look one winter ahead
  addEventListener("keydown", (e) => {
    const b = document.documentElement.dataset.now === "check" && !e.ctrlKey && !e.metaKey && !e.altKey && card.querySelectorAll("[data-answer]")[Number(e.key) - 1];
    if (b) b.click();
  });
  let held = 0;
  act.addEventListener("pointerdown", (e) => {
    if (e.target !== act || !now || card.querySelector("[data-winter]").disabled) return;
    held = stage.winter;
    setWinter(held === 1 ? 2 : 1);
  });
  for (const e of ["pointerup", "pointercancel"]) {
    addEventListener(e, () => {
      if (held) setWinter(held);
      held = 0;
    });
  }

  deal(false);
  return { view, goal };
}
