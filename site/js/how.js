// "One square of land, taken apart": five steps move the sheets of one square. The browser can also check the published
// patch file itself. Without motion the sheets stand apart from the start.

import { onChip, svgPath } from "./geo.js";

const hex = (buffer) => [...new Uint8Array(buffer)].map((b) => b.toString(16).padStart(2, "0")).join("");

/** 64 strokes round a circle, one per digit of the SHA-256: another file would give another seal. */
const seal = (sha) =>
  [...sha]
    .map((d, i) => {
      const a = (i / 64) * 2 * Math.PI;
      const r = 26 + parseInt(d, 16) * 1.9;
      return `<line x1="${(22 * Math.cos(a)).toFixed(1)}" y1="${(22 * Math.sin(a)).toFixed(1)}" x2="${(r * Math.cos(a)).toFixed(1)}" y2="${(r * Math.sin(a)).toFixed(1)}"/>`;
    })
    .join("");

export function createHow(story, base, $, calm) {
  const square = $("square");
  const { centre, centre_pixel: at, size_px: side } = base.sheet;
  const project = onChip(centre, at);
  $("sheet-change").innerHTML = `${story.patches.map((f) => `<path class="line-edge" d="${svgPath(f.geometry, project)}"/><path class="line" d="${svgPath(f.geometry, project)}"/>`).join("")}<rect class="one-ha" x="24" y="${side - 40}" width="10" height="10"/>`;
  $("sheet-marks").innerHTML = story.points
    .map((p) => [p, ...project([p.lon, p.lat])])
    .filter(([, x, y]) => x > 8 && y > 8 && x < side - 8 && y < side - 8)
    .map(([p, x, y]) => `<g class="${p.result.replace(" ", "-")}" transform="translate(${x.toFixed(1)} ${y.toFixed(1)})"><circle r="8"/>${p.result === "loss" ? '<circle class="dot" r="2.4"/>' : ""}</g>`)
    .join("");

  if (calm) {
    square.dataset.step = "all";
  } else {
    square.dataset.step = "1";
    const steps = new IntersectionObserver(
      (entries) => {
        const seen = entries.filter((e) => e.isIntersecting).at(-1);
        if (seen) square.dataset.step = seen.target.dataset.step;
      },
      { rootMargin: matchMedia("(max-width: 1080px)").matches ? "-74% 0px -25% 0px" : "-52% 0px -47% 0px" },
    );
    document.querySelectorAll(".steps [data-step]").forEach((li) => steps.observe(li));
  }

  $("check-file").addEventListener("click", async () => {
    const print = $("print");
    print.className = "print";
    print.textContent = "Reading the file…";
    try {
      const r = await fetch(story.file.path);
      if (!r.ok) throw new Error(r.status);
      const sha = hex(await crypto.subtle.digest("SHA-256", await r.arrayBuffer()));
      const same = sha === story.file.sha256;
      $("seal").innerHTML = seal(sha);
      square.classList.toggle("sealed", same);
      print.innerHTML = `<strong>${same ? "The same fingerprint as published." : "This is not the published file."}</strong> <span>${story.file.name}</span> <code>${sha}</code>`;
    } catch {
      print.textContent = "This browser could not check the file here. The release has its own list to compare with.";
    }
  });
}
