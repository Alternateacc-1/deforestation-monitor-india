// The change map with all 80 places I checked, and the 12 patches.

import { myAnswer, patchAt, pointChips } from "./game.js";
import { wipe } from "./wipe.js";

const KIND = { loss: "forest loss", "not loss": "no forest loss", undecided: "could not decide" };

export function createExplorer(stage, story, chips, $) {
  const { cameras } = stage;
  const section = $("map");
  const sheet = $("place-sheet");
  const number = (f) => Number(f.properties.id.split("-").pop());
  let picked = null; // the button or element to return to

  const layers = { patches: true, dots: true, veil: true };

  function view(duration) {
    stage.show(layers);
    return stage.go(cameras.area("map"), duration);
  }

  function open(title, text, pictures) {
    sheet.innerHTML = `<div class="sheet-head"><h3 tabindex="-1">${title}</h3><button type="button" data-close>Close</button></div><div class="pictures"></div><p>${text}</p>`;
    const w = wipe(sheet.querySelector(".pictures"), pictures);
    sheet.hidden = false;
    sheet.querySelector("[data-close]").addEventListener("click", () => close(true));
    if (picked) sheet.querySelector("h3").focus({ preventScroll: true });
    return w;
  }

  function close(back) {
    if (sheet.hidden) return;
    sheet.hidden = true;
    if (back) {
      view(900);
      picked?.focus({ preventScroll: true });
    }
    picked = null;
  }

  function point(id) {
    const p = story.points.find((q) => q.id === Number(id));
    const patch = patchAt(story, p);
    const map = p.mapped ? "The map marked change here." : "The map marked no change here.";
    const w = open(`Place ${p.id}`, `${map} My answer: ${myAnswer(p).replace(/^I /, "I ")}.`, pointChips(p, chips));
    if (patch) w.outline(patch.geometry, [p.lon, p.lat]);
    stage.show({ ...layers, here: [p.lon, p.lat] });
    stage.go(cameras.place([p.lon, p.lat], "card"), 1100);
  }

  function patch(id) {
    const f = story.patches.find((q) => q.properties.id === id);
    const at = "data/story/chips/";
    open(`Patch ${number(f)}: ${f.properties.area_ha} ha`, "Detected canopy change. The yellow edge is the published patch.", {
      before: at + f.properties.chip_before,
      after: at + f.properties.chip_after,
      px: 64,
      ring: null,
      name: `Patch ${number(f)}`,
    });
    stage.show(layers);
    stage.go(cameras.shape(f.geometry, "card"), 1100);
  }

  const pick = (kind, id, from) => {
    picked = from ?? null;
    if (from) section.scrollIntoView({ block: "start" });
    (kind === "point" ? point : patch)(id);
  };
  stage.onPick((kind, id) => pick(kind, id));

  const button = (text, cls, label, act) => {
    const li = document.createElement("li");
    const b = Object.assign(document.createElement("button"), { type: "button", className: cls, innerHTML: text });
    if (label) b.setAttribute("aria-label", label);
    b.addEventListener("click", () => act(b));
    li.append(b);
    return li;
  };
  const bySize = [...story.patches].sort((a, b) => b.properties.area_ha - a.properties.area_ha);
  $("patch-list").append(...bySize.map((f) => button(`Patch ${number(f)} <span>${f.properties.area_ha} ha</span>`, "", "", (b) => pick("patch", f.properties.id, b))));
  $("place-list").append(...story.points.map((p) => button(p.id, `mark ${p.result.replace(" ", "-")}`, `Place ${p.id}, ${KIND[p.result]}`, (b) => pick("point", p.id, b))));

  // moving the map: only on request, with a visible way out
  const root = document.documentElement;
  function explore(on) {
    if (on === root.classList.contains("exploring")) return;
    if (on) section.scrollIntoView({ block: "start", behavior: "instant" });
    root.classList.toggle("exploring", on);
    $("leave-map").hidden = !on;
    stage.explore(on);
    if (!on) {
      close(false);
      view(900);
      $("explore").focus({ preventScroll: true });
    }
  }
  $("explore").addEventListener("click", () => explore(true));
  $("leave-map").addEventListener("click", () => explore(false));
  addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    sheet.hidden ? explore(false) : close(true);
  });

  return { view, close: () => close(false) };
}
