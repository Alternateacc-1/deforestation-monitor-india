// The score: the visitor guesses first, then every estimate lands on the same ruler. The guess is not stored or judged.

import ACCURACY from "./facts.js";

const [LOW, HIGH] = [50, 100];
const x = (v) => ((v - LOW) / (HIGH - LOW)) * 100;

export function createScore($) {
  const root = document.documentElement;
  const range = $("guess-range");

  for (const [region, rows] of Object.entries(ACCURACY)) {
    $(`values-${region.toLowerCase()}`).innerHTML = Object.entries(rows)
      .map(([name, [v, se]], i) => `<li style="--i:${i}"><span class="name">${name} <strong>${v.toFixed(1)}%</strong><span class="rev"> SE ${se.toFixed(1)}</span></span>
        <span class="track" aria-hidden="true"><i class="band" style="left:${x(v - se)}%;width:${x(v + se) - x(v - se)}%"></i><i class="tick" style="left:${x(v)}%"></i></span></li>`)
      .join("");
  }
  $("ruler").insertAdjacentHTML("beforeend", `<p class="axis" aria-hidden="true">${[50, 60, 70, 80, 90, 100].map((n) => `<span>${n}%</span>`).join("")}</p>`);

  function land(guess) {
    const [value] = ACCURACY.Hasdeo["U-Net"];
    root.classList.remove("guessing");
    $("landed").textContent = `${guess === null ? "" : `You said ${guess}%. `}It was right at ${value.toFixed(1)}% of the places I labelled at Hasdeo.`;
    if (guess !== null) {
      $("ruler").style.setProperty("--guess", `${x(guess)}%`);
      $("ruler").classList.add("guessed");
    }
    $("answer").focus({ preventScroll: true });
    $("answer").scrollIntoView({ block: "start" });
  }

  const show = () => {
    $("guess-value").textContent = `Your guess: ${range.value}%`;
    range.style.setProperty("--at", `${x(range.value)}%`);
  };
  show(); // a browser may bring back an earlier position
  range.addEventListener("input", show);
  $("guess-done").addEventListener("click", () => land(Number(range.value)));
  $("guess-skip").addEventListener("click", () => land(null));
  root.classList.add("guessing");
}
