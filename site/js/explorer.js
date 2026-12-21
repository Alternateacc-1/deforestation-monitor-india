// "Explore the map": the same ground, free. A tray of the 12 patches, the other winter, a lens, and my 80 answers.

import { myAnswer, patchAt, winterSwitch } from "./game.js";
import { boundsOf, flatProjection, svgPath } from "./geo.js";

const LABEL = { loss: "My check: forest lost", "not loss": "My check: no forest lost", undecided: "My check: can't tell" };
const TRAY = 11.35; // zoom at which all 12 outlines are drawn in the tray

export function createExplorer(stage, story, say, $) {
  const { cameras } = stage;
  const root = document.documentElement;
  const told = $("told-here");
  const hint = told.textContent;
  const [click, how] = matchMedia("(pointer: coarse)").matches ? ["Tap", "pinch to come closer, two fingers to tilt"] : ["Click", "scroll to come closer, right-drag to tilt"];
  const lens = $("lens");
  const patches = [...story.patches].sort((a, b) => b.properties.area_ha - a.properties.area_ha);
  const centre = (f) => {
    const [w, s, e, n] = boundsOf(f.geometry);
    return [(w + e) / 2, (s + n) / 2];
  };
  let picked = -1;
  let marks = false;
  let back = null; // where on the page the visitor came from
  let follow = null; // set once the lens map exists
  const setWinter = winterSwitch(stage, $("map-winter"), say);
  const lensOn = () => !lens.hidden;
  const layers = () => ({ winter: stage.winter, patches: true, answers: marks });

  function view(duration) {
    stage.show({ ...layers(), winter: 2 });
    setWinter(2);
    return stage.go(cameras.map(), duration);
  }

  function pick(i) {
    picked = i;
    const f = patches[i];
    const [lon, lat] = centre(f);
    told.textContent = `Patch ${i + 1} of ${patches.length}: ${f.properties.area_ha} ha of detected canopy change, near ${lat.toFixed(2)}° N, ${lon.toFixed(2)}° E.`;
    tray.forEach((b, n) => b.setAttribute("aria-pressed", String(n === i)));
    tray[i].scrollIntoView({ block: "nearest", inline: "center" });
    const [w, , e] = boundsOf(f.geometry);
    stage.show({ ...layers(), here: e - w < 0.004 ? [lon, lat] : null, bare: true, first: f.properties.id }); // the ring helps to find the small ones
    stage.go(cameras.shape(f.geometry, lensOn()), 1700).then(() => stage.live && stage.trace(f.geometry));
  }

  function place(id) {
    const p = story.points.find((q) => q.id === Number(id));
    told.textContent = `Place ${p.id}. The model's map ${patchAt(story, p) ? "marked change" : "marked nothing"} here. My check: ${myAnswer(p)}.`;
    stage.show({ ...layers(), answers: true, here: [p.lon, p.lat], place: p.id, marks: [{ ...p, kind: p.result, who: "me", offset: [17, 0] }] });
    stage.go(cameras.spot([p.lon, p.lat], lensOn()), 1500);
  }

  const tray = patches.map((f, i) => {
    const [w, s, e, n] = boundsOf(f.geometry);
    const flat = (size) => flatProjection({ center: centre(f), zoom: TRAY, padding: { left: 0, right: 0, top: 0, bottom: 0 } }, size);
    const [x0, y0] = flat([0, 0])([w, n]);
    const [x1, y1] = flat([0, 0])([e, s]);
    const size = [Math.ceil(x1 - x0) + 6, Math.ceil(y1 - y0) + 6];
    const b = Object.assign(document.createElement("button"), { type: "button" });
    const [lon, lat] = centre(f);
    b.setAttribute("aria-label", `Patch ${i + 1} of ${patches.length}, ${f.properties.area_ha} ha, near ${lat.toFixed(2)} north, ${lon.toFixed(2)} east`);
    b.setAttribute("aria-pressed", "false");
    b.innerHTML = `<svg width="${size[0]}" height="${size[1]}" viewBox="0 0 ${size.join(" ")}" aria-hidden="true"><path d="${svgPath(f.geometry, flat(size))}"/></svg><span>${f.properties.area_ha} ha</span>`;
    b.addEventListener("click", () => pick(i));
    const li = document.createElement("li");
    li.append(b);
    $("patch-list").append(li);
    return b;
  });
  $("next-patch").addEventListener("click", () => pick((picked + 1) % patches.length));

  $("place-list").innerHTML = story.points
    .map((p) => `<li><b>${p.id}</b> ${p.lat.toFixed(3)}° N, ${p.lon.toFixed(3)}° E. My check: ${myAnswer(p)}. The model's map marked ${p.mapped ? "change" : "nothing"}.</li>`)
    .join("");

  stage.onPick((kind, id) => (kind === "point" ? place(id) : pick(patches.findIndex((f) => f.properties.id === id))));

  // my answers: hidden at first; the key is written beside the first mark of each kind
  function showMarks(on) {
    marks = on;
    $("my-marks").setAttribute("aria-pressed", String(marks));
    stage.set({ answers: marks });
    told.textContent = marks ? `The 80 places I checked. ${click} one to read it.` : "My checks are hidden again.";
    label();
  }
  $("my-marks").addEventListener("click", () => showMarks(!marks));
  document.addEventListener("click", (e) => !e.defaultPrevented && e.target.closest('a[href="#answers"]') && ($("answers").open = true));
  // from the last step of "How it works": all of them at once, and back to the step afterwards
  $("all-checks").addEventListener("click", (e) => {
    if (!stage.live) return; // the link goes to the list
    e.preventDefault();
    back = scrollY;
    explore(true);
    showMarks(true);
    stage.go(cameras.flatMap(), 1200);
  });
  function label() {
    const close = marks && stage.live && root.dataset.now === "map";
    if (!close) return void ($("labels").innerHTML = "");
    const w = innerWidth;
    const low = $("tools").getBoundingClientRect().top - 20;
    const spots = story.points.map((p) => [p, ...stage.project([p.lon, p.lat])]).filter(([, x, y]) => x > 20 && x < w - 190 && y > 80 && y < low);
    const done = [];
    for (const kind of Object.keys(LABEL)) {
      const s = spots.find(([p, x, y]) => p.result === kind && done.every(([, a, b]) => Math.abs(b - y) > 34 || Math.abs(a - x) > 200));
      if (s) done.push([kind, s[1], s[2]]);
    }
    $("labels").innerHTML = done.map(([k, x, y]) => `<span style="transform:translate(${(x + 18).toFixed(1)}px,${(y - 12).toFixed(1)}px)">${LABEL[k]}</span>`).join("");
  }
  stage.onMove(label);

  // the lens: a round window with the other winter; the view is flat while it is on
  function showLens(on) {
    if (on === lensOn()) return;
    lens.hidden = $("lens-off").hidden = !on;
    $("lens-on").setAttribute("aria-pressed", String(on));
    stage.tilt(!on && root.classList.contains("exploring"));
    if (!on) return;
    lens.style.left = `${innerWidth / 2 - lens.offsetWidth / 2}px`;
    lens.style.top = `${innerHeight * 0.36 - lens.offsetHeight / 2}px`;
    follow ??= stage.lens(lens.firstElementChild, $("lens-name"));
    const c = stage.camera;
    stage.go({ ...c, pitch: 0, bearing: 0 }, 700).then(follow);
    look();
  }
  const closeLens = () => {
    showLens(false);
    setTimeout(() => document.activeElement === document.body && $("lens-on").focus({ preventScroll: true }), 80); // a screen reader must see the new state first
  };
  $("lens-off").addEventListener("click", closeLens);
  $("lens-on").addEventListener("click", () => {
    if (!stage.live) return;
    explore(true); // the lens belongs to flying around: leaving that puts it away
    showLens(!lensOn());
    if (lensOn()) lens.focus({ preventScroll: true });
  });
  function move(dx, dy) {
    const r = lens.getBoundingClientRect();
    lens.style.left = `${Math.min(Math.max(r.left + dx, 0), innerWidth - r.width)}px`;
    lens.style.top = `${Math.min(Math.max(r.top + dy, 56), innerHeight - r.height)}px`;
    follow();
  }
  lens.addEventListener("pointermove", (e) => lens.hasPointerCapture(e.pointerId) && move(e.movementX, e.movementY));
  lens.addEventListener("pointerdown", (e) => lens.setPointerCapture(e.pointerId));
  lens.addEventListener("keydown", (e) => {
    const step = { ArrowLeft: [-24, 0], ArrowRight: [24, 0], ArrowUp: [0, -24], ArrowDown: [0, 24] }[e.key];
    if (!step) return;
    e.preventDefault();
    move(...step);
  });
  function look() {
    follow?.();
    lens.setAttribute("aria-label", `Lens: ${$("lens-name").textContent.toLowerCase()}. Drag it, or move it with the arrow keys.`);
  }
  $("map-winter").addEventListener("click", look);

  // moving the map: only on request, with a visible way out
  function explore(on) {
    if (on === root.classList.contains("exploring")) return;
    if (on) $("map").scrollIntoView({ block: "start", behavior: "instant" });
    root.classList.toggle("exploring", on);
    $("leave-map").hidden = !on;
    $("explore").hidden = on;
    stage.explore(on);
    if (on) {
      told.textContent = `Drag to move, ${how}. ${click} a yellow patch.`;
      $("leave-map").focus({ preventScroll: true });
    } else {
      showLens(false);
      back = null;
      told.textContent = hint; // the wheel scrolls the page again
      marks = false; // its switch is out of sight now
      $("my-marks").setAttribute("aria-pressed", "false");
      if (root.dataset.now !== "map") return; // another act has the land now
      view(900);
      $("explore").focus({ preventScroll: true });
    }
  }
  $("explore").addEventListener("click", () => explore(true));
  function leave() {
    const y = back;
    explore(false);
    if (y === null) return;
    scrollTo({ top: y, behavior: "instant" });
    $("all-checks").focus({ preventScroll: true });
  }
  $("leave-map").addEventListener("click", leave);
  addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !document.querySelector(":popover-open")) lensOn() ? closeLens() : leave();
  });

  // every other way out: a link to another part of the page, or the page scrolled past the map
  document.addEventListener("click", (e) => e.target.closest('a[href^="#"], #reviewer') && explore(false), true);
  new IntersectionObserver(([e]) => e.isIntersecting || explore(false)).observe($("map"));

  return {
    view,
    close() {
      explore(false);
      $("labels").innerHTML = "";
    },
  };
}
