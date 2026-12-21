// From the opening view down to the first place of the game: the scroll position is the camera. The page scrolls as any
// page does; the camera only follows it, a little softened, in both directions.

const clamp = (v) => Math.min(Math.max(v, 0), 1);
const ease = (v) => v * v * (3 - 2 * v);
const part = (t, from, to) => ease(clamp((t - from) / (to - from)));
const lerp = (a, b, k) => a + (b - a) * k;
const SIDES = ["left", "right", "top", "bottom"];

/** Between two cameras. While the zoom changes, the centre moves so that the point both share stays still on screen. */
function between(a, b, { move, zoom, turn }) {
  const dz = b.zoom - a.zoom;
  const k = Math.abs(dz) < 0.01 ? move : (1 - 2 ** (-dz * move)) / (1 - 2 ** -dz);
  const pa = a.padding ?? {};
  const pb = b.padding ?? {};
  return {
    center: [lerp(a.center[0], b.center[0], k), lerp(a.center[1], b.center[1], k)],
    zoom: lerp(a.zoom, b.zoom, zoom),
    pitch: lerp(a.pitch, b.pitch, turn),
    bearing: lerp(a.bearing, b.bearing, turn),
    padding: Object.fromEntries(SIDES.map((s) => [s, lerp(pa[s] ?? 0, pb[s] ?? 0, turn)])),
  };
}

/** Close enough to be the same view. */
const same = (a, b) => Math.abs(a.zoom - b.zoom) < 0.02 && Math.abs(a.pitch - b.pitch) < 1 && Math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]) * 2 ** b.zoom < 4;

export function createDescent(stage, game, $) {
  const root = document.documentElement;
  const first = document.querySelector(".first");
  const act = $("check");
  const passing = $("passing"); // one line of text over the land, all the way down
  let at = 0; // where the camera is on the way, 0 to 1
  let on = false; // the scroll holds the camera
  let from = null; // the view at the moment the scroll took the camera, if it was another one
  let since = 0;
  let last = 0;
  let shown = "";

  /** The way takes less than one screen. Where it ends, the game begins. */
  const target = () => clamp(scrollY / (act.offsetTop * 0.9));

  function camera(t) {
    const top = stage.live ? stage.cameras.land() : stage.cameras.area("opening");
    return between(top, game.goal().camera, { move: part(t, 0.02, 0.85), zoom: part(t, 0.1, 0.95), turn: part(t, 0.02, 0.8) });
  }

  function words(t) {
    first.style.opacity = (1 - part(t, 0.02, 0.14)).toFixed(3);
    root.classList.toggle("aloft", t > 0.08);
    const text = t < 0.36 ? "Hasdeo Arand, central India" : t < 0.68 ? "Winter 2024-25" : "Five places, picked at random";
    if (passing.textContent !== text) passing.textContent = text;
  }

  function layers(t) {
    // the outlines go first, so that they cannot give an answer away; then the earlier winter comes back
    const now = t < 0.14 ? "hills" : t < 0.36 ? "bare" : "winter";
    if (now === shown) return;
    shown = now;
    stage.show({ winter: now === "winter" ? game.goal().winter : 2, patches: now === "hills" });
    $("scale").hidden = true;
  }

  function step(time) {
    if (!on) return;
    const goal = target();
    at += (goal - at) * (1 - Math.exp(-Math.min(Math.max(time - last, 0), 60) / 90));
    last = time;
    if (Math.abs(goal - at) < 0.0008) at = goal;
    words(at);
    if (at === 1 && goal === 1 && !from) {
      on = false;
      return void game.view(0);
    }
    layers(at);
    let view = camera(at);
    const age = from ? clamp((time - since) / 700) : 1;
    if (age < 1) view = between(from, view, { move: ease(age), zoom: ease(age), turn: ease(age) });
    else from = null;
    stage.follow(view, 1 - part(at, 0.2, 0.8));
    if (at === goal && !from) on = false;
    else requestAnimationFrame(step);
  }

  first.addEventListener("focusin", () => root.classList.contains("aloft") && scrollTo({ top: 0 })); // words that have faded come back for the keyboard

  return {
    get on() { return on; },
    get down() { return target() === 1; },
    get still() { return target() === at; },
    /** From now on the scroll moves the camera, starting from wherever it is. */
    take() {
      if (on) return;
      on = true;
      shown = "";
      const here = stage.camera;
      from = same(here, camera(at)) ? null : here;
      since = last = performance.now();
      requestAnimationFrame(step);
    },
    /** Something else moves the camera. */
    leave() {
      on = false;
      at = target();
      words(at);
    },
    words: () => on || words(target()),
  };
}
