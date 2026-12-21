// "Check it yourself": the visitor answers before the map's answer and mine are shown. Nothing is stored or sent.

import { wipe } from "./wipe.js";

const ROUNDS = 5;
const ANSWERS = [["yes", "Yes"], ["no", "No"], ["unsure", "Can't tell"]];
const MINE = { loss: "yes", "not loss": "no", undecided: "unsure" };
const pad = (n) => String(n).padStart(2, "0");

/** What I answered at a place, in words. */
export function myAnswer(p) {
  if (p.result === "loss") return "Yes, the forest went";
  if (p.result === "undecided") return "I couldn't decide";
  return p.person[0] === "forest" ? "No, it is still forest" : "No: it was not forest in either winter";
}

export const pointChips = (p, chips) => ({
  before: `chips/point${pad(p.id)}_dj2025.webp`,
  after: `chips/point${pad(p.id)}_dj2026.webp`,
  px: chips.size_px,
  ring: chips.point_pixel[p.id],
  name: `Place ${p.id}`,
});

/** The published patch a mapped place lies in. */
export function patchAt(story, p) {
  const inside = (ring) =>
    ring.reduce((odd, [x1, y1], i) => {
      const [x0, y0] = ring[(i || ring.length) - 1];
      return y1 > p.lat !== y0 > p.lat && p.lon < ((x0 - x1) * (p.lat - y1)) / (y0 - y1) + x1 ? !odd : odd;
    }, false);
  return p.mapped ? story.patches.find((f) => inside(f.geometry.coordinates[0])) : null;
}

function shuffle(list) {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

export function createGame(stage, story, chips, $) {
  const card = $("game-card");
  const { cameras } = stage;
  let deck = [];
  let played = []; // { same } per answered place
  let goal = ROUNDS;
  let now = null; // the place on the card
  let answered = false;

  const unsure = story.points.filter((p) => p.result === "undecided").length;
  const same = () => played.filter((r) => r.same).length;
  const sentence = () => `We gave the same answer at ${same()} of ${played.length} places.`;
  const marks = () => played.map((r) => `<li class="${r.same ? "same" : "other"}"><span class="sr-only">${r.same ? "same answer" : "different answer"}</span></li>`).join("");

  function view(duration = 1200) {
    if (!now) {
      stage.show({});
      return stage.go(cameras.area("check"), duration);
    }
    const patch = answered && patchAt(story, now);
    stage.show({ here: [now.lon, now.lat], only: patch ? patch.properties.id : null });
    return stage.go(cameras.place([now.lon, now.lat], "check"), duration);
  }

  function next() {
    if (!deck.length) deck = shuffle(story.points);
    now = deck.pop();
    answered = false;
    card.innerHTML = `<p class="progress" tabindex="-1">Place ${played.length + 1} of ${goal}</p>
      <div class="pictures"></div>
      <div class="ask"><h3 id="ask">Did the forest go?</h3>
      <div class="answers" role="group" aria-labelledby="ask">${ANSWERS.map(([v, t]) => `<button type="button" data-answer="${v}">${t}</button>`).join("")}</div></div>
      <div class="told" aria-live="polite"></div>`;
    const pictures = wipe(card.querySelector(".pictures"), pointChips(now, chips));
    card.querySelectorAll("[data-answer]").forEach((b) => b.addEventListener("click", () => tell(b.dataset.answer, pictures)));
    view();
  }

  function tell(answer, pictures) {
    answered = true;
    const agree = answer === MINE[now.result];
    played.push({ same: agree });
    stage.visit(now.id);
    const patch = patchAt(story, now);
    if (patch) pictures.outline(patch.geometry, [now.lon, now.lat]);
    view(600);
    const end = played.length >= goal;
    card.querySelector(".ask").remove();
    card.querySelector(".told").innerHTML = `<h3>${agree ? "We gave the same answer" : "We gave different answers"}</h3>
      <dl><dt>You</dt><dd>${ANSWERS.find(([v]) => v === answer)[1]}</dd>
      <dt>The map</dt><dd class="${now.mapped ? "marked" : ""}">${now.mapped ? "Marked change here" : "Marked no change here"}</dd>
      <dt>Me</dt><dd>${myAnswer(now)}</dd></dl>
      <div class="row"><button type="button" class="main" data-next>${end ? "See how it went" : "Next place"}</button>
      ${!end && played.length >= 3 ? '<button type="button" data-stop>Stop here</button>' : ""}</div>`;
    const go = card.querySelector("[data-next]");
    go.addEventListener("click", end ? finish : () => { next(); card.querySelector(".progress").focus({ preventScroll: true }); });
    card.querySelector("[data-stop]")?.addEventListener("click", finish);
    go.focus({ preventScroll: true });
  }

  function finish() {
    now = null;
    card.innerHTML = `<h2 tabindex="-1">${sentence()}</h2>
      <ul class="marks" aria-label="Your places in order">${marks()}</ul>
      <p class="small">Filled: the same answer. Hollow: a different one.</p>
      <p>I am not an answer key. At ${unsure} of the ${story.points.length} places I could not decide either.</p>
      <div class="row"><button type="button" class="main" data-more>Five more</button>
      <a class="button" href="#map">See all 80 on the map</a></div>
      <div class="row"><button type="button" data-save>Save as a picture</button><button type="button" data-share hidden>Share it</button></div>
      <p class="small">The picture is made in your browser. Nothing is stored or sent.</p>`;
    card.querySelector("[data-more]").addEventListener("click", () => {
      goal = played.length + ROUNDS;
      next();
      card.querySelector(".progress").focus({ preventScroll: true });
    });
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

  async function picture() {
    const c = Object.assign(document.createElement("canvas"), { width: 1200, height: 630 });
    const g = c.getContext("2d");
    await Promise.all(["700 72px 'National Park'", "400 30px 'Atkinson Hyperlegible'"].map((f) => document.fonts.load(f)));
    g.fillStyle = "#14261f";
    g.fillRect(0, 0, 1200, 630);
    g.fillStyle = "#f4f6f0";
    g.font = "700 72px 'National Park'";
    ["We gave the same answer", `at ${same()} of ${played.length} places.`].forEach((t, i) => g.fillText(t, 80, 170 + i * 84));
    g.strokeStyle = "#f4f6f0";
    g.lineWidth = 5;
    played.forEach((r, i) => {
      g.beginPath();
      g.arc(100 + (i % 20) * 52, 350 + Math.floor(i / 20) * 52, 17, 0, 2 * Math.PI);
      r.same ? g.fill() : 0;
      g.stroke();
    });
    g.font = "400 30px 'Atkinson Hyperlegible'";
    g.fillText("Did the forest go? Hasdeo Arand, checked by eye from satellite images.", 80, 500);
    g.fillText(document.querySelector("link[rel=canonical]").href.replace("https://", ""), 80, 548);
    return new Promise((ok) => c.toBlob(ok, "image/png"));
  }

  card.querySelector("[data-start]").addEventListener("click", () => {
    next();
    card.querySelector(".progress").focus({ preventScroll: true });
  });

  return { view };
}
