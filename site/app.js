// The story page. Data: data/story.json (written by scripts/site/build_site.py from the release audit-2026-hasdeo,
// reference/ and models/), chips/chips.json (scripts/site/make_point_chips.py) and layers.json (the release list).
// Without this script the page is plain text with every number and link.

import { createExplorer } from "./js/explorer.js";
import { createGame } from "./js/game.js";
import { createOpening } from "./js/opening.js";
import { drawBands } from "./js/reveal.js";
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

function webgl() {
  try {
    return Boolean(document.createElement("canvas").getContext("webgl2"));
  } catch {
    return false;
  }
}

function reviewerMode() {
  const button = $("reviewer");
  const set = (on) => {
    root.classList.toggle("reviewer", on);
    button.setAttribute("aria-checked", String(on));
  };
  set(new URLSearchParams(location.search).get("view") === "reviewer");
  button.addEventListener("click", () => {
    const on = !root.classList.contains("reviewer");
    set(on);
    const url = new URL(location.href);
    on ? url.searchParams.set("view", "reviewer") : url.searchParams.delete("view");
    history.replaceState(null, "", url);
  });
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
  $("model-files").innerHTML = story.models.files.map((f) => `<li><span>${f.file}</span><code>${f.sha256}</code></li>`).join("");
  $("release-statement").textContent = story.statement;
}

async function main() {
  reviewerMode();
  drawBands($);
  listReleases();
  const [story, chips] = await Promise.all([json("data/story.json"), json("chips/chips.json")]);
  fillReviewerTables(story);

  const stage = createStage($("stage"), story);
  const opening = createOpening(stage, $);
  const game = createGame(stage, story, chips, $);
  const explorer = createExplorer(stage, story, chips, $);
  const canMap = webgl() && !navigator.connection?.saveData;
  const stills = calm || !canMap;
  root.classList.add("ready");
  root.classList.toggle("stills", stills);

  // Each act sets its own camera and layers, so fast and backward scrolling both end in the right place.
  const pace = calm ? 0 : 1500;
  const acts = {
    opening: () => (stills ? opening.still() : opening.finish(pace)),
    change: () => {
      stage.show({ patches: true });
      stage.go(stage.cameras.area("map"), 0);
    },
    scores: () => {
      stage.show({});
      stage.go(stage.cameras.regions(), pace);
    },
    check: () => game.view(pace),
    map: () => explorer.view(pace),
  };
  let act = null;
  function enter(name) {
    if (name === act) return;
    if (act === "opening") opening.leave();
    if (act === "map") explorer.close();
    act = name;
    if (!stage.live && name !== "opening") $("stage").classList.add("drawn"); // the drawing, until the map is there
    stage.clickable(name === "map");
    acts[name]();
  }

  // first screen
  stage.clickable(false);
  stage.go(stage.cameras.globe(), 0);
  const top = () => scrollY < innerHeight * 0.3;
  const begin = async () => {
    const live = await stage.load();
    $("explore").hidden = !live;
    if (act === null && top()) {
      act = "opening";
      live ? opening.play() : opening.still();
    }
  };
  if (!canMap) {
    $("stage").classList.add("drawn");
    $("explore").hidden = true;
    act = "opening";
    opening.still();
  } else if (calm) {
    act = "opening";
    opening.still();
    stage.load();
  } else if (phone) {
    const first = () => {
      ["pointerdown", "scroll", "keydown"].forEach((e) => removeEventListener(e, first));
      begin();
    };
    ["pointerdown", "scroll", "keydown"].forEach((e) => addEventListener(e, first, { passive: true }));
  } else {
    "requestIdleCallback" in window ? requestIdleCallback(begin, { timeout: 1200 }) : setTimeout(begin, 200);
  }

  const skip = () => act === "opening" && !stills && !$("skip-flight").hidden && opening.finish(700);
  ["pointerdown", "wheel", "keydown"].forEach((e) => addEventListener(e, skip, { passive: true }));

  const sections = [...document.querySelectorAll("[data-act]")];
  const middle = new IntersectionObserver(
    (entries) => {
      const seen = entries.filter((e) => e.isIntersecting).at(-1)?.target.dataset.act;
      if (seen && !(seen === "opening" && act === null)) enter(seen);
    },
    { rootMargin: "-50% 0px -50% 0px" },
  );
  sections.forEach((s) => middle.observe(s));

  // the forest-map scores and the change patches never share a frame: as soon as the scores show, the patches go
  new IntersectionObserver(([e]) => {
    if (e.isIntersecting && act !== "map") enter("scores");
  }).observe($("scores-panel"));

  let width = innerWidth;
  addEventListener("resize", () => {
    if (innerWidth === width || !act) return; // phones resize when their address bar hides
    width = innerWidth;
    act === "opening" && opening.beat === 2 && !stills ? opening.finish(0) : acts[act]();
  });
}

main().catch((error) => {
  console.error(error);
  root.classList.add("no-data"); // shows a message in place of the buttons that need the data
});
