// The story page. Data: data/story.json (written by scripts/site/build_site.py from the release audit-2026-hasdeo,
// reference/ and models/), basemap/ (scripts/site/make_basemap.py), chips/ (scripts/site/make_point_chips.py) and
// layers.json (the release list).
// Without this script the page is plain text with every number and link.

import { createDescent } from "./js/descent.js";
import { createExplorer } from "./js/explorer.js";
import { createGame } from "./js/game.js";
import { createHow } from "./js/how.js";
import { createOpening } from "./js/opening.js";
import { createScore } from "./js/score.js";
import { createStage } from "./js/stage.js";

const REPO = "https://github.com/Alternateacc-1/deforestation-monitor-india";
const $ = (id) => document.getElementById(id);
const root = document.documentElement;
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const phone = matchMedia("(max-width: 860px)").matches;
const json = async (url) => {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
};

/** Can this browser draw the map? Asked in a worker: the first WebGL call starts the graphics process and would stop the
 *  page for a moment. Where a worker cannot tell, the map just tries. */
function webgl() {
  if (!("WebGL2RenderingContext" in window)) return Promise.resolve(false);
  return new Promise((ok) => {
    try {
      const code = 'postMessage(typeof OffscreenCanvas === "undefined" || Boolean(new OffscreenCanvas(1, 1).getContext("webgl2")))';
      const url = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
      const worker = new Worker(url);
      const end = (answer) => {
        worker.terminate();
        URL.revokeObjectURL(url);
        ok(answer);
      };
      worker.onmessage = (e) => end(e.data);
      worker.onerror = () => end(true);
      setTimeout(() => end(true), 3000);
    } catch {
      ok(true);
    }
  });
}

function reviewerMode() {
  const button = $("reviewer");
  const notes = [...document.querySelectorAll(".memo")];
  const count = `${notes.length} technical notes on this page`;
  // built as elements, so the headings' text is never read as markup
  const link = (id, text, label) => {
    const a = document.createElement("a");
    a.href = `#${id}`;
    a.textContent = text;
    if (label) a.setAttribute("aria-label", label);
    const li = document.createElement("li");
    li.append(a);
    return li;
  };
  const strong = document.createElement("strong");
  strong.textContent = count;
  const list = document.createElement("ul");
  list.append(...notes.map((n) => link(n.id, n.id.toUpperCase(), `${n.id.toUpperCase()}: ${n.querySelector("h3").lastChild.textContent.trim()}`)), link("appendix", "Appendix"));
  $("bar").replaceChildren(strong, list);
  const set = (on) => {
    root.classList.toggle("reviewer", on);
    button.setAttribute("aria-checked", String(on));
  };
  set(new URLSearchParams(location.search).get("view") === "reviewer");
  button.addEventListener("click", () => {
    const on = !root.classList.contains("reviewer");
    // the notes take room: hold the text in the middle of the screen where it is
    const top = (e) => e.getBoundingClientRect().top;
    const middle = innerHeight * 0.45;
    const seen = (e) => e.checkVisibility();
    const texts = [...document.querySelectorAll("main :is(h1, h2, h3, p)")].filter((e) => !e.closest(".rev, .first, .square, #game-card") && seen(e));
    const was = new Map(texts.map((e) => [e, top(e)]));
    root.style.overflowAnchor = "none";
    set(on);
    const near = texts.filter(seen).reduce((a, b) => (Math.abs(was.get(b) - middle) < Math.abs(was.get(a) - middle) ? b : a));
    if (scrollY > 0) scrollBy({ top: top(near) - was.get(near), behavior: "instant" });
    setTimeout(() => (root.style.overflowAnchor = ""), 300);
    $("say").textContent = on ? `${count}, and an appendix at the end.` : "Technical notes are hidden.";
    const url = new URL(location.href);
    on ? url.searchParams.set("view", "reviewer") : url.searchParams.delete("view");
    history.replaceState(null, "", url);
  });
}

/** Which commit this copy of the page was built from, and what its test run said at that moment. */
async function buildRecord() {
  try {
    const b = await json("data/build.json");
    const day = (t) => new Date(t).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
    const name = `<code>${b.commit.slice(0, 7)}</code>`;
    const said = { success: "passed", failure: "failed" }[b.run?.conclusion] ?? b.run?.conclusion ?? "were still running";
    const tests = b.run ? `<a href="${b.run.url}">Its tests</a> ${said}` : "No test run was found for it";
    $("built").innerHTML = `Built from commit ${b.run ? `<a href="${REPO}/commit/${b.commit}">${name}</a>` : name} of ${day(b.date)}${b.changed ? ", with changes not yet committed" : ""}. ${tests} when this page was built, ${day(b.built)}.`;
  } catch {
    // the line in the page says that the record could not be loaded
  }
}

async function listReleases() {
  try {
    const layers = await json("layers.json");
    $("layers").innerHTML = layers.map((l) => `<li>${l.tag}</li>`).join("") || "<li>None yet</li>";
  } catch {
    $("layers").innerHTML = "<li>The list could not be loaded.</li>";
  }
}

function fillReviewerTables(story) {
  const names = {
    "1a": "Both models mapped change",
    "1b": "Only the U-Net mapped change",
    2: "Forest in both winters",
    3: "Score fell, not mapped",
    4: "Everything else",
  };
  $("strata").innerHTML = ["1a", "1b", "2", "3", "4"]
    .map((k) => {
      const c = story.counts[k];
      return `<tr><th scope="row">${names[k]}</th><td>${story.strata_pixels[k].toLocaleString("en-GB")}</td><td>${c.points}</td><td>${c.decided}</td><td>${c.loss}</td></tr>`;
    })
    .join("");
  $("model-tag").textContent = story.models.tag;
  $("model-files").innerHTML = [{ file: story.file.name, sha256: story.file.sha256 }, ...story.models.files].map((f) => `<li><span>${f.file}</span><code>${f.sha256}</code></li>`).join("");
  $("release-statement").textContent = story.statement;
}

async function main() {
  reviewerMode();
  createScore($);
  listReleases();
  buildRecord();
  const [story, chips, base] = await Promise.all(["data/story.json", "chips/chips.json", "basemap/basemap.json"].map(json));
  fillReviewerTables(story);

  const say = (text) => ($("say").textContent = text);
  const stage = createStage($("stage"), story, base);
  const opening = createOpening(stage, $);
  const game = createGame(stage, story, chips, say, $);
  const descent = createDescent(stage, game, $);
  const explorer = createExplorer(stage, story, say, $);
  createHow(story, base, $);
  const canMap = "WebGL2RenderingContext" in window && !navigator.connection?.saveData;
  root.classList.add("ready");

  // Each act sets its own camera and layers, so fast and backward scrolling both end in the right place.
  const pace = calm ? 0 : 1800;
  const descend = () => {
    opening.settle();
    descent.take();
  };
  const acts = {
    opening: () => (calm ? opening.finish(0) : descend()),
    check: () => (calm || descent.down ? descent.on || game.view(pace) : descend()),
    map: () => explorer.view(pace),
  };
  let act = null;
  function enter(name) {
    if (name === act) return;
    const last = act;
    act = root.dataset.now = name; // the panels of the other acts go out with this
    if (last === "opening") opening.leave();
    if (last === "map") explorer.close();
    if (last === "map" || name === "map") descent.leave();
    if (!stage.live && (name !== "opening" || !canMap || scrollY > 24)) $("stage").classList.add("drawn"); // the still picture, until the map is there
    stage.clickable(name === "map");
    acts[name]();
  }

  // first screen
  stage.clickable(false);
  stage.go(stage.cameras.globe(), 0);
  const begin = async () => {
    const live = (await webgl()) && (await stage.load());
    if (!live) $("stage").classList.add("drawn");
    root.classList.toggle("no-map", !live);
    if (live && act === "opening") return calm ? opening.finish(0) : descend(), stage.addOutside(); // already on the way down
    if (act === null) {
      if (!live || calm) return enter("opening");
      act = root.dataset.now = "opening";
      await opening.play();
    }
    stage.addOutside(); // rivers, roads and names around the squares come last
  };
  const idle = (f) => ("requestIdleCallback" in window ? requestIdleCallback(f, { timeout: 1500 }) : setTimeout(f, 300));
  if (!canMap) {
    root.classList.add("no-map");
    enter("opening");
  } else if (phone && !calm) {
    const events = ["pointerdown", "scroll", "keydown"];
    const first = () => {
      events.forEach((e) => removeEventListener(e, first));
      begin();
    };
    events.forEach((e) => addEventListener(e, first, { passive: true }));
  } else {
    requestAnimationFrame(() => setTimeout(() => idle(begin))); // after the first paint, when the page is quiet
  }

  const skip = () => act === "opening" && !$("skip-flight").hidden && opening.finish(700);
  ["pointerdown", "keydown"].forEach((e) => addEventListener(e, skip, { passive: true }));
  if (!calm) {
    addEventListener("scroll", () => {
      descent.words();
      if ((act === "opening" || act === "check") && !descent.on && !descent.still) descend();
    }, { passive: true });
    $("game-card").addEventListener("click", () => descent.down && descent.leave(), true); // the game moves on by itself
  }

  // One act at a time has the land: its camera, its layers and its panel. The game begins where the way down ends.
  const inView = () => {
    if ($("map").getBoundingClientRect().top <= innerHeight / 2) return "map";
    return (calm ? scrollY >= $("check").offsetTop / 2 : descent.down) ? "check" : "opening";
  };
  const locate = () => (act || scrollY > 24) && enter(inView());
  addEventListener("scroll", locate, { passive: true });
  locate();
  // the panels of the other acts are only faded out: focus brings their act back
  for (const id of ["check", "map"]) $(id).addEventListener("focusin", () => act !== id && $(id).scrollIntoView({ behavior: "instant" }));

  let width = innerWidth;
  addEventListener("resize", () => {
    if (innerWidth === width || !act) return; // phones resize when their address bar hides
    width = innerWidth;
    descent.leave();
    act === "opening" && descent.still && scrollY < 1 ? opening.finish(0) : acts[act]();
  });
}

main().catch((error) => {
  console.error(error);
  root.classList.add("no-data"); // shows a message in place of the buttons that need the data
});
