// Before and after pictures of one place, one over the other. Drag across them, use the arrow keys, or the two buttons.

import { onChip, svgPath } from "./geo.js";

let count = 0;

/** place: { before, after, px, name, ring: [x, y] or null } ; returns { outline(geometry, from) } */
export function wipe(root, { before, after, px, name, ring }) {
  const id = `wipe-${(count += 1)}`;
  const mark = (r, cls) => `<circle class="${cls}" cx="${ring[0] + 0.5}" cy="${ring[1] + 0.5}" r="${r}"/>`;
  root.innerHTML = `<div class="wipe">
      <img src="${after}" width="${px}" height="${px}" alt="${name}, winter 2025-26">
      <svg class="outline" viewBox="0 0 ${px} ${px}" aria-hidden="true"></svg>
      <img class="first" src="${before}" width="${px}" height="${px}" alt="${name}, winter 2024-25">
      <svg viewBox="0 0 ${px} ${px}" aria-hidden="true">${ring ? mark(6, "ring-edge") + mark(6, "ring") + '<rect class="hectare" x="5" y="113" width="10" height="10"/>' : ""}</svg>
      <span class="cut" aria-hidden="true"></span>
      <input type="range" min="0" max="100" value="50" id="${id}" aria-label="Wipe between winter 2024-25 and winter 2025-26">
    </div>
    <div class="winters" role="group" aria-label="Show one winter">
      <button type="button" data-cut="100">2024-25</button><button type="button" data-cut="0">2025-26</button>
    </div>`;
  const box = root.querySelector(".wipe");
  const range = root.querySelector("input");
  const buttons = [...root.querySelectorAll("button")];
  const set = (v) => {
    range.value = v;
    box.style.setProperty("--cut", `${v}%`);
    range.setAttribute("aria-valuetext", v >= 100 ? "all winter 2024-25" : v <= 0 ? "all winter 2025-26" : `${v}% winter 2024-25`);
    buttons.forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.cut) === v)));
  };
  range.addEventListener("input", () => set(Number(range.value)));
  buttons.forEach((b) => b.addEventListener("click", () => set(Number(b.dataset.cut))));
  set(50);
  return {
    outline(geometry, from) {
      const d = svgPath(geometry, onChip(from, ring), 2);
      box.querySelector(".outline").innerHTML = `<path class="line-edge" d="${d}"/><path class="line" d="${d}"/>`;
      set(0);
    },
  };
}
