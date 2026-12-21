// The accuracy bands: three methods per region, estimate and one standard error each way, laid over each other.

import ACCURACY from "./facts.js";

const [LOW, HIGH] = [70, 95];
const x = (v) => ((v - LOW) / (HIGH - LOW)) * 100;

export function drawBands($) {
  for (const [region, rows] of Object.entries(ACCURACY)) {
    $(`bands-${region.toLowerCase()}`).innerHTML = Object.entries(rows)
      .map(([, [v, se]], i) => `<span class="band b${i}" style="left:${x(v - se)}%;width:${x(v + se) - x(v - se)}%"></span><span class="tick b${i}" style="left:${x(v)}%"></span>`)
      .join("");
    $(`values-${region.toLowerCase()}`).innerHTML = Object.entries(rows)
      .map(([name, [v, se]], i) => `<li class="b${i}">${name} <strong>${v.toFixed(1)}%</strong><span class="rev"> SE ${se.toFixed(1)}</span></li>`)
      .join("");
  }
  const button = $("separate");
  button.addEventListener("click", () => {
    const apart = $("bands").classList.toggle("apart");
    button.setAttribute("aria-pressed", String(apart));
    button.textContent = apart ? "Lay them over each other" : "Pull them apart";
  });
}
