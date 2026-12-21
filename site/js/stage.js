// The one piece of ground behind the first half of the page. Inside the mapped squares it shows the project's own winter
// pictures (basemap/, made by scripts/site/make_basemap.py); outside them a quiet vector sheet. It takes no touch, wheel
// or focus unless the visitor chooses to fly around. Until it is ready, or if it cannot run, a still picture stands in.

import { boundsOf, fit, flatProjection, hectare, merc, svgPath, unmerc } from "./geo.js";

const OUTSIDE = "https://tiles.openfreemap.org"; // rivers, roads and names around the squares
const LIBRARY = "vendor/maplibre-gl-6.23.0/maplibre-gl";
export const C = { sheet: "#e6e8e6", sea: "#2a4350", land: "#dcded6", water: "#c3d0d3", road: "#cfd2cf", ink: "#16181c", mark: "#ffd400", white: "#ffffff", you: "#5fd3ea" };
const LOOK = ["dragPan", "scrollZoom", "touchZoomRotate", "doubleClickZoom", "keyboard"];
const TILT = ["dragRotate", "touchPitch"];
const NEAR = 6.4; // from this zoom on the sheet replaces the globe
const REGIONS = [82.0, 22.5, 83.25, 24.35]; // both squares with room for their names
const SHARP = 13; // the pictures have 10 m pixels: closer than this they only get soft
const HEIGHT = 2; // the ground is drawn twice as high as it is; the page says so
const NONE = { type: "FeatureCollection", features: [] };
const feature = (geometry, properties = {}) => ({ type: "Feature", geometry, properties });
const local = (path) => new URL(`../${path}`, import.meta.url).href;

function pictures(base, region, season) {
  const [minzoom, maxzoom] = base.zooms[region];
  return { type: "raster", tiles: [local(`basemap/${region}_${season}/`) + "{z}/{x}/{y}.webp"], tileSize: 512, minzoom, maxzoom, bounds: base.bounds[region] };
}

const photo = (id, opacity) => ({ id, type: "raster", source: id, paint: { "raster-opacity": opacity, "raster-opacity-transition": { duration: 350 }, "raster-fade-duration": 200 } });

function style(base) {
  const [west, south, east, north] = base.bounds.hasdeo;
  return {
    version: 8,
    projection: { type: "globe" },
    glyphs: `${OUTSIDE}/fonts/{fontstack}/{range}.pbf`,
    sources: {
      world: { type: "geojson", data: local("img/land.json") },
      h1: pictures(base, "hasdeo", "dj2025"),
      h2: pictures(base, "hasdeo", "dj2026"),
      s1: pictures(base, "singrauli", "dj2025"),
      relief: { type: "raster-dem", encoding: "terrarium", tiles: [local("basemap/relief/") + "{z}/{x}/{y}.webp"], tileSize: 512, minzoom: base.relief_zooms[0], maxzoom: base.relief_zooms[1], bounds: [west - 0.02, south - 0.02, east + 0.02, north + 0.02] },
    },
    layers: [
      { id: "ground", type: "background", paint: { "background-color": ["step", ["zoom"], C.sea, NEAR, C.sheet] } },
      { id: "world", type: "fill", source: "world", maxzoom: NEAR, paint: { "fill-color": C.land, "fill-antialias": false } },
    ],
  };
}

const frame = () => new Promise((ok) => (document.hidden ? setTimeout(ok, 16) : requestAnimationFrame(() => setTimeout(ok))));

/** The locator: a thin wide ring with four ticks that point at its middle, where the place itself is a square of 1 ha. */
const ticks = (r) => [[1, 0], [-1, 0], [0, 1], [0, -1]].map(([x, y]) => [x * r, y * r, x * r * 0.62, y * r * 0.62]);
function hereImage(r) {
  const half = r + 5;
  const g = Object.assign(document.createElement("canvas"), { width: half * 4, height: half * 4 }).getContext("2d", { willReadFrequently: true });
  g.setTransform(2, 0, 0, 2, half * 2, half * 2);
  for (const [width, paint] of [[4, "rgba(22,24,28,0.7)"], [1.6, C.white]]) {
    g.lineWidth = width;
    g.strokeStyle = paint;
    g.beginPath();
    g.arc(0, 0, r, 0, 2 * Math.PI);
    for (const [x0, y0, x1, y1] of ticks(r)) g.moveTo(x0, y0), g.lineTo(x1, y1);
    g.stroke();
  }
  return g.getImageData(0, 0, half * 4, half * 4);
}

/** Pencil marks: a ring with a dot = forest went, a ring = no loss seen, a broken ring = not settled. */
function markImage(kind, colour) {
  const size = 48;
  const g = Object.assign(document.createElement("canvas"), { width: size, height: size }).getContext("2d", { willReadFrequently: true });
  g.lineCap = "round";
  for (const [width, paint] of [[9, C.ink], [4.4, colour]]) {
    g.setLineDash(kind === "undecided" ? [6, 9.7] : []);
    g.lineWidth = width;
    g.strokeStyle = paint;
    g.beginPath();
    g.arc(24, 24, 15, 0, 2 * Math.PI);
    g.stroke();
    if (kind !== "loss") continue;
    g.fillStyle = paint;
    g.beginPath();
    g.arc(24, 24, paint === C.ink ? 8.5 : 6, 0, 2 * Math.PI);
    g.fill();
  }
  return g.getImageData(0, 0, size, size);
}

export function createStage(root, story, base) {
  const area = boundsOf(story.area);
  const poster = root.querySelector(".globe");
  const still = root.querySelector(".still");
  const chip = root.querySelector(".chip");
  const sketch = root.querySelector(".sketch");
  const caption = root.querySelector(".caption");
  const holder = root.querySelector(".map");
  const view = { camera: null, winter: 1, patches: false, only: null, first: null, marks: [], route: [], here: null, bare: false, place: null, answers: false, chip: null, height: 1 };
  const listeners = [];
  let map = null; // set once the map is on screen
  let library = null;
  let onPick = () => {};
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const size = () => [root.clientWidth, root.clientHeight];
  const wide = () => root.clientWidth > 860;

  // The part of the frame that panels leave free.
  function padding(act) {
    const [w, h] = size();
    if (act === "play") {
      // the land between the header and the panel
      const bar = [".masthead", ".bar"].reduce((sum, s) => sum + document.querySelector(s).offsetHeight, 0);
      return { left: 0, right: 0, top: bar, bottom: Math.min(document.getElementById("game-card").offsetHeight + 20, h * 0.7) };
    }
    if (act === "map") return { left: 24, right: 24, top: 84, bottom: wide() ? 270 : h * 0.5 };
    return wide() ? { left: w * 0.36, right: 0, top: 0, bottom: 0 } : { left: 0, right: 0, top: h * 0.4, bottom: 0 }; // opening: beside or under the headline
  }

  const flat = (c) => ({ ...c, pitch: 0, bearing: 0 });
  const cameras = {
    globe() {
      // the same place and size on screen as the drawn globe, so one can take over from the other
      const [w, h] = size();
      const frame = root.getBoundingClientRect();
      const b = poster.getBoundingClientRect();
      const r = b.width / 2;
      const far = 1.5 * h; // camera distance at the default field of view
      const radius = (r * r + r * Math.hypot(r, far)) / far;
      const lat = 16;
      const dx = 2 * (b.left - frame.left + r) - w;
      const dy = 2 * (b.top - frame.top + r) - h;
      return {
        center: [62, lat],
        zoom: Math.log2((radius * 2 * Math.PI * Math.cos((lat * Math.PI) / 180)) / 512),
        padding: { left: Math.max(dx, 0), right: Math.max(-dx, 0), top: Math.max(dy, 0), bottom: Math.max(-dy, 0) },
        pitch: 0,
        bearing: 0,
      };
    },
    regions() {
      const [w, h] = size();
      const pad = wide() ? { left: w * 0.45, right: 40, top: 80, bottom: 40 } : { left: 20, right: 20, top: h * 0.46, bottom: 190 };
      const c = fit(REGIONS, [w, h], pad);
      return { ...c, zoom: Math.max(c.zoom, NEAR + 0.05), pitch: 0, bearing: 0 };
    },
    land: () => ({ center: [82.803, wide() ? 22.8 : 22.81], zoom: wide() ? 12.9 : 12.4, pitch: wide() ? 48 : 45, bearing: -14, padding: padding("opening") }),
    map: () => ({ center: [82.812, 22.822], zoom: wide() ? 12.5 : 11.4, pitch: wide() ? 45 : 40, bearing: -14, padding: padding("map") }),
    flatMap: () => flat(fit(area, size(), padding("map"))),
    area: (act = "play") => flat(fit(area, size(), padding(act))),
    /** A place in the middle of the free land. Near the edge of the square the view moves inwards, so that the picture
     *  still fills most of it; the place then stands a little to the side. */
    place(at) {
      const [w, h] = size();
      const pad = padding("play");
      const k = 512 * 2 ** SHARP;
      const [x, y] = merc(at).map((v) => v * k);
      const [x0, y0] = merc([base.bounds.hasdeo[0], base.bounds.hasdeo[3]]).map((v) => v * k);
      const [x1, y1] = merc([base.bounds.hasdeo[2], base.bounds.hasdeo[1]]).map((v) => v * k);
      const middle = (h + pad.top - pad.bottom) / 2;
      const inward = (low, high, most) => Math.min(Math.max(low, 0), most) - Math.min(Math.max(high, 0), most);
      const dx = inward(x0 - x + w / 2, x + w / 2 - x1, w * 0.2);
      const dy = inward(y0 - y + middle - pad.top, y + h - pad.bottom - middle - y1, (h - pad.top - pad.bottom) * 0.2);
      return flat({ center: unmerc([(x + dx) / k, (y + dy) / k]), zoom: SHARP, padding: pad });
    },
    route: (points) => {
      const lon = points.map((p) => p.lon);
      const lat = points.map((p) => p.lat);
      const c = fit([Math.min(...lon) - 0.012, Math.min(...lat) - 0.012, Math.max(...lon) + 0.012, Math.max(...lat) + 0.012], size(), padding("play"));
      return flat({ ...c, zoom: Math.min(c.zoom, SHARP) });
    },
    shape: (geometry, down) => {
      const c = fit(boundsOf(geometry), size(), padding("map"));
      return { ...c, zoom: Math.min(c.zoom - 0.5, SHARP), pitch: down ? 0 : 42, bearing: down ? 0 : -14 };
    },
    spot: (at, down) => ({ center: at, zoom: SHARP, pitch: down ? 0 : 42, bearing: down ? 0 : -14, padding: padding("map") }),
  };

  const project = (c) => {
    if (!map) return flatProjection(view.camera, size())(c);
    const p = map.project(c);
    return [p.x, p.y];
  };

  // Without the map: the still picture and the outlines, seen straight down.
  function draw() {
    const [w, h] = size();
    if (map || !view.camera) return;
    const far = view.camera.zoom < NEAR;
    still.hidden = far || !root.classList.contains("drawn");
    chip.hidden = still.hidden || !view.chip;
    if (still.hidden) return void (sketch.innerHTML = "");
    const p = flatProjection(view.camera, [w, h]);
    const [x0, y0] = p([base.bounds.hasdeo[0], base.bounds.hasdeo[3]]);
    const [x1, y1] = p([base.bounds.hasdeo[2], base.bounds.hasdeo[1]]);
    const src = local(`basemap/still_dj202${view.winter + 4}.webp`);
    if (still.src !== src) still.src = src;
    Object.assign(still.style, { left: `${x0}px`, top: `${y0}px`, width: `${x1 - x0}px`, height: `${y1 - y0}px` });
    if (!chip.hidden) {
      // the small lossless picture of the place, in its own size on the ground (10 m per pixel)
      const px = (10 * 512 * 2 ** view.camera.zoom) / (40075016.7 * Math.cos((view.chip.place[1] * Math.PI) / 180));
      const [x, y] = p(view.chip.place);
      const from = local(`${view.chip.name}202${view.winter + 4}.webp`);
      if (chip.src !== from) chip.src = from;
      Object.assign(chip.style, { width: `${px * view.chip.px}px`, height: `${px * view.chip.px}px`, left: `${x - (view.chip.at[0] + 0.5) * px}px`, top: `${y - (view.chip.at[1] + 0.5) * px}px` });
    }
    const shown = story.patches.filter((f) => (view.only ? f.properties.id === view.only : view.patches));
    sketch.setAttribute("viewBox", `0 0 ${w} ${h}`);
    sketch.innerHTML = `<path class="frame" d="${svgPath(story.area, p)}"/>${shown.map((f) => outline(f.geometry, p)).join("")}${view.here ? ring(p(view.here), reach(), "aim") + aim(p(view.here), reach()) + (view.bare ? "" : square(p)) : ""}${view.route.length > 1 ? `<polyline class="way" points="${view.route.map((q) => p([q.lon, q.lat]).join(",")).join(" ")}"/>` : ""}${view.marks.map((m) => mark(m, p([m.lon, m.lat]))).join("")}`;
  }
  const ring = ([x, y], size, cls = "") => `<circle class="ring-edge ${cls}" cx="${x}" cy="${y}" r="${size}"/><circle class="ring ${cls}" cx="${x}" cy="${y}" r="${size}"/>`;
  const reach = () => (wide() ? 64 : 46); // of the ring around a place, in pixels
  const aim = ([x, y], r) => ["ring-edge", "ring"].map((c) => `<path class="${c} aim" d="${ticks(r).map(([a, b, c0, d]) => `M${x + a} ${y + b}L${x + c0} ${y + d}`).join("")}"/>`).join("");
  const square = (p) => {
    const [[x, y], , [x1, y1]] = hectare(view.here).coordinates[0].map(p); // the lines stand outside the ground they mark
    return [[2, 4], [1, 2]].map(([o, width], i) => `<rect class="${i ? "ring" : "ring-edge"}" style="stroke-width:${width}" x="${x - o}" y="${y1 - o}" width="${x1 - x + 2 * o}" height="${y - y1 + 2 * o}"/>`).join("");
  };
  const mark = (m, [x, y]) => ring([x + m.offset[0] * 1.25, y], 9, `${m.who} ${m.kind.replace(" ", "-")}`) + (m.kind === "loss" ? ring([x + m.offset[0] * 1.25, y], 2, `${m.who} dot`) : "");
  const outline = (g, p, cls = "") => `<path class="line-edge ${cls}" pathLength="1" d="${svgPath(g, p)}"/><path class="line ${cls}" pathLength="1" d="${svgPath(g, p)}"/>`;

  const markFeature = (m) => feature({ type: "Point", coordinates: [m.lon, m.lat] }, { id: m.id ?? 0, icon: `${m.kind}-${m.who}`, offset: m.offset ?? [0, 0] });

  function describe() {
    caption.hidden = !view.camera || view.camera.zoom < NEAR;
    const height = map && view.camera?.pitch && view.height ? (view.height < 1 ? " Height drawn up to 2x." : " Height drawn 2x.") : "";
    const text = `Winter 202${view.winter + 3}-2${view.winter + 4}, natural colour. A satellite picture, not model output.${height}`;
    if (caption.firstElementChild.textContent !== text) caption.firstElementChild.textContent = text;
    if (!map?.getLayer("place")) return;
    const names = view.camera.pitch > 65 ? "none" : "visible"; // not under the headline
    if (map.getLayoutProperty("place", "visibility") !== names) map.setLayoutProperty("place", "visibility", names);
  }

  function paint() {
    describe();
    if (!map) return draw();
    still.hidden = chip.hidden = true;
    map.setPaintProperty("h2", "raster-opacity", view.winter === 2 ? 1 : 0);
    const on = view.first ? ["case", ["==", ["get", "id"], view.first], 1, 0.4] : view.only ? ["case", ["==", ["get", "id"], view.only], 1, 0] : view.patches ? 1 : 0;
    map.setPaintProperty("patch-edge", "line-opacity", on);
    map.setPaintProperty("patch-line", "line-opacity", on);
    map.setPaintProperty("answers", "icon-opacity", !view.answers ? 0 : view.place ? ["case", ["==", ["get", "id"], view.place], 0, 1] : 1);
    map.getSource("marks").setData({ type: "FeatureCollection", features: view.marks.map(markFeature) });
    map.getSource("route").setData(view.route.length > 1 ? feature({ type: "LineString", coordinates: view.route.map((p) => [p.lon, p.lat]) }) : NONE);
    map.getSource("here").setData(view.here ? { type: "FeatureCollection", features: [feature({ type: "Point", coordinates: view.here }), ...(view.bare ? [] : [feature(hectare(view.here))])] } : NONE);
  }

  function show(next) {
    Object.assign(view, { winter: 1, patches: false, only: null, first: null, marks: [], route: [], here: null, bare: false, place: null, answers: false, chip: null }, next);
    if (map) sketch.innerHTML = "";
    paint();
  }

  /** Flat views are drawn without relief, so that nothing bends the picture. On the way down it sinks (height 1 to 0). */
  function relief(on, height = 1) {
    if (Boolean(map.getTerrain()) !== on) map.setTerrain(on ? { source: "relief", exaggeration: HEIGHT } : null);
    const t = on && map.terrain;
    if (!t || t.exaggeration === HEIGHT * height) return;
    t.exaggeration = t.coverage.exaggeration = HEIGHT * height; // setTerrain would build it all again for every frame
    t.resetElevationCache();
  }

  /** One frame of a camera that something else moves: the scroll. */
  function follow(camera, height) {
    Object.assign(view, { camera, height });
    if (!map) {
      draw();
      describe();
      return listeners.forEach((f) => f());
    }
    if (map.isMoving()) map.stop();
    relief(camera.pitch > 0, height);
    map.jumpTo(camera);
    describe();
  }

  /** Move the camera. Resolves when it has arrived (or was replaced by another move). */
  function go(camera, duration = 1400) {
    Object.assign(view, { camera, height: 1 });
    paint();
    if (!map) {
      listeners.forEach((f) => f());
      return Promise.resolve();
    }
    if (camera.pitch) relief(true);
    const end = () => camera === view.camera && !camera.pitch && relief(false);
    if (!duration || calm.matches) {
      map.jumpTo(camera);
      end();
      return Promise.resolve();
    }
    return new Promise((done) => {
      map.stop();
      map.once("moveend", () => {
        end();
        done();
      });
      map.flyTo({ ...camera, duration, essential: true });
    });
  }

  // One kind of layer per frame: each new kind makes the graphics card compile a program, and together they would stop
  // the page for half a second.
  async function addStory(m) {
    m.addLayer({ ...photo("s1", 1), maxzoom: 9.5 }); // shown only from afar: it has one winter, the switch has two
    m.addLayer(photo("h1", 1));
    m.addLayer(photo("h2", 0));
    await frame();
    for (const kind of ["loss", "not loss", "undecided"]) {
      m.addImage(`${kind}-me`, markImage(kind, C.white), { pixelRatio: 2 });
      m.addImage(`${kind}-you`, markImage(kind, C.you), { pixelRatio: 2 });
    }
    const [w, s, e, n] = base.bounds.singrauli;
    const box = [[[w, s], [e, s], [e, n], [w, n], [w, s]]];
    const data = {
      frames: { type: "FeatureCollection", features: [feature(story.area), feature({ type: "Polygon", coordinates: box }, { far: true })] },
      patches: { type: "FeatureCollection", features: story.patches },
      answers: { type: "FeatureCollection", features: story.points.map((p) => markFeature({ ...p, kind: p.result, who: "me" })) },
      marks: NONE,
      route: NONE,
      here: NONE,
    };
    for (const [id, d] of Object.entries(data)) m.addSource(id, { type: "geojson", data: d, tolerance: 0.1 });
    const line = (id, source, paintProps, more = {}) => m.addLayer({ id, type: "line", source, layout: { "line-join": "round", "line-cap": "round" }, paint: paintProps, ...more });
    const grow = (a, b) => ["interpolate", ["linear"], ["zoom"], 10, a, 15, b];
    const near = ["step", ["zoom"], 1, 9.5, ["case", ["has", "far"], 0, 1]];
    line("shadow", "frames", { "line-color": "rgba(22,24,28,0.35)", "line-width": 14, "line-blur": 12, "line-translate": [0, 5], "line-opacity": near });
    line("frame", "frames", { "line-color": C.white, "line-width": ["interpolate", ["linear"], ["zoom"], 6, 2, 9, 5, 13, 8], "line-opacity": near });
    await frame();
    line("patch-edge", "patches", { "line-color": C.ink, "line-width": grow(3.6, 7), "line-opacity": 0 });
    line("patch-line", "patches", { "line-color": C.mark, "line-width": grow(1.8, 3.4), "line-opacity": 0 });
    line("route-edge", "route", { "line-color": C.ink, "line-width": 5, "line-opacity": 0.7 });
    line("route-line", "route", { "line-color": C.white, "line-width": 2.4, "line-dasharray": [0.2, 2.2] });
    m.addImage("here", hereImage(reach()), { pixelRatio: 2 });
    // the lines of the square stand outside the ground they mark
    line("here-edge", "here", { "line-color": C.ink, "line-width": 4, "line-offset": -2 }, { filter: ["==", ["geometry-type"], "Polygon"], layout: { "line-join": "miter" } });
    line("here-line", "here", { "line-color": C.white, "line-width": 2, "line-offset": -1 }, { filter: ["==", ["geometry-type"], "Polygon"], layout: { "line-join": "miter" } });
    m.addLayer({ id: "here", type: "symbol", source: "here", filter: ["==", ["geometry-type"], "Point"], layout: { "icon-image": "here", "icon-allow-overlap": true, "icon-ignore-placement": true } });
    const icons = { "icon-image": ["get", "icon"], "icon-allow-overlap": true, "icon-ignore-placement": true, "icon-offset": ["get", "offset"] };
    m.addLayer({ id: "answers", type: "symbol", source: "answers", minzoom: 9.5, layout: { ...icons, "icon-size": ["interpolate", ["linear"], ["zoom"], 10, 0.6, 13, 1] }, paint: { "icon-opacity": 0 } });
    m.addLayer({ id: "marks", type: "symbol", source: "marks", layout: { ...icons, "icon-size": 1.25 } });
  }

  /** The sheet around the squares: added late, and nothing waits for it. */
  function addOutside() {
    if (!map || map.getSource("outside")) return;
    map.addSource("outside", { type: "vector", url: `${OUTSIDE}/planet` });
    const under = "s1";
    const name = { "text-font": ["Noto Sans Regular"], "text-field": ["coalesce", ["get", "name:latin"], ["get", "name"]] };
    map.addLayer({ id: "water", type: "fill", source: "outside", "source-layer": "water", minzoom: NEAR, paint: { "fill-color": C.water } }, under);
    map.addLayer({ id: "river", type: "line", source: "outside", "source-layer": "waterway", minzoom: 8, filter: ["==", ["get", "class"], "river"], paint: { "line-color": C.water, "line-width": ["interpolate", ["linear"], ["zoom"], 8, 0.8, 13, 3] } }, under);
    map.addLayer({ id: "road", type: "line", source: "outside", "source-layer": "transportation", minzoom: 9, filter: ["in", ["get", "class"], ["literal", ["trunk", "primary", "secondary"]]], paint: { "line-color": C.road, "line-width": ["interpolate", ["linear"], ["zoom"], 9, 0.8, 13, 3] } }, under);
    map.addLayer({ id: "place", type: "symbol", source: "outside", "source-layer": "place", minzoom: 10, filter: ["in", ["get", "class"], ["literal", ["city", "town", "village"]]], layout: { ...name, "text-size": 12, "text-padding": 24 }, paint: { "text-color": ["case", ["within", story.area], C.white, C.ink], "text-halo-color": ["case", ["within", story.area], "rgba(22,24,28,0.75)", "rgba(243,244,242,0.8)"], "text-halo-width": 1.3 } }, "patch-edge");
    paint();
  }

  function fail() {
    root.classList.remove("live");
    root.classList.add("drawn");
    document.documentElement.classList.add("no-map");
    const m = map;
    map = null;
    if (view.camera?.pitch) view.camera = cameras.area("map");
    draw();
    listeners.forEach((f) => f("failed"));
    setTimeout(() => m?.remove());
  }

  let loading = null;
  /** Load the library and put the live map in place of the drawing. Resolves true when it is on screen. */
  function load() {
    loading ??= (async () => {
      document.head.append(Object.assign(document.createElement("link"), { rel: "stylesheet", href: `${LIBRARY}.css` }));
      library = await import(`../${LIBRARY}.mjs`);
      const m = new library.Map({ container: holder, style: style(base), ...view.camera, maxZoom: 15.5, maxPitch: 80, attributionControl: false, renderWorldCopies: false });
      [...LOOK, ...TILT].forEach((h) => m[h].disable());
      m.getCanvas().tabIndex = -1;
      m.getCanvas().setAttribute("aria-hidden", "true");
      let broken = false;
      m.on("error", (e) => {
        if (!["h1", "h2", "relief"].includes(e.sourceId)) return; // the outside sheet is not needed
        broken = true;
        if (map) fail();
      });
      await new Promise((ok, no) => {
        m.once("load", ok);
        setTimeout(() => no(new Error("map timeout")), 15000);
      });
      if (broken) throw new Error("the pictures did not load");
      await addStory(m);
      m.jumpTo(view.camera); // the page may have moved on while the map was loading
      await new Promise((ok) => m.once("render", ok));
      map = m;
      if (view.camera.pitch) relief(true);
      m.on("move", () => listeners.forEach((f) => f()));
      m.on("click", (e) => {
        const box = [[e.point.x - 14, e.point.y - 14], [e.point.x + 14, e.point.y + 14]];
        const layers = view.answers ? ["answers", "patch-line"] : ["patch-line"];
        const hits = m.queryRenderedFeatures(box, { layers });
        const hit = hits.find((f) => f.layer.id === "answers") ?? hits[0];
        if (hit) onPick(hit.layer.id === "answers" ? "point" : "patch", hit.properties.id);
      });
      root.classList.add("live");
      root.classList.remove("drawn");
      sketch.innerHTML = "";
      paint();
      return true;
    })().catch(() => {
      root.classList.add("drawn");
      draw();
      return false;
    });
    return loading;
  }

  new ResizeObserver(() => view.camera && (draw(), listeners.forEach((f) => f("resize")))).observe(root);

  return {
    cameras, go, follow, show, load, project, addOutside, bounds: base.bounds.hasdeo,
    get live() { return Boolean(map); },
    get camera() { return map ? { center: map.getCenter().toArray(), zoom: map.getZoom(), pitch: map.getPitch(), bearing: map.getBearing(), padding: map.getPadding() } : view.camera; },
    get winter() { return view.winter; },
    onMove: (f) => listeners.push(f),
    onPick: (f) => (onPick = f),
    set(next) {
      Object.assign(view, next);
      paint();
    },
    /** Resolves when both winters are drawn for the present view (or after 6 s). */
    async ready() {
      if (!map) return;
      const end = performance.now() + 6000;
      while (map && performance.now() < end && !(map.isSourceLoaded("h1") && map.isSourceLoaded("h2"))) await new Promise((ok) => setTimeout(ok, 60));
    },
    /** Run a patch outline around its edge once (the map layer keeps it afterwards). */
    trace(geometry) {
      if (!map || calm.matches) return;
      sketch.setAttribute("viewBox", `0 0 ${size().join(" ")}`);
      sketch.innerHTML = outline(geometry, project, "run");
      map.once("movestart", () => map && (sketch.innerHTML = "")); // drawn for this view only
      setTimeout(() => map && (sketch.innerHTML = ""), 1300);
    },
    /** Put the relief on while nothing moves, so that the flight does not stop for it. */
    raise: () => map && relief(true),
    /** Clicks reach the map only in the map act. */
    clickable: (on) => (root.inert = !on),
    explore(on) {
      if (!map) return;
      [...LOOK, ...TILT].forEach((h) => map[h][on ? "enable" : "disable"]());
      map.getCanvas().tabIndex = on ? 0 : -1;
      if (on) map.getCanvas().focus({ preventScroll: true });
    },
    tilt: (on) => map && TILT.forEach((h) => map[h][on ? "enable" : "disable"]()),
    /** A second small map of the other winter, kept on the same ground as the main one. */
    lens(box, name) {
      const other = () => (view.winter === 1 ? "h2" : "h1");
      const s = { version: 8, sources: { h1: pictures(base, "hasdeo", "dj2025"), h2: pictures(base, "hasdeo", "dj2026"), patches: { type: "geojson", data: { type: "FeatureCollection", features: story.patches } } },
        layers: [{ id: "ground", type: "background", paint: { "background-color": C.sheet } }, ...["h1", "h2"].map((id) => ({ id, type: "raster", source: id, paint: { "raster-fade-duration": 0 } })),
          { id: "e", type: "line", source: "patches", paint: { "line-color": C.ink, "line-width": 5 } }, { id: "l", type: "line", source: "patches", paint: { "line-color": C.mark, "line-width": 2.6 } }] };
      const small = new library.Map({ container: box, style: s, interactive: false, attributionControl: false, center: [82.8, 22.8], zoom: 11, maxZoom: 15.5 });
      small.getCanvas().tabIndex = -1;
      small.getCanvas().setAttribute("aria-hidden", "true");
      const follow = () => {
        if (!map || box.closest("[hidden]")) return;
        name.textContent = `Winter 202${6 - view.winter}-2${7 - view.winter}`;
        const a = box.getBoundingClientRect();
        const b = root.getBoundingClientRect();
        small.jumpTo({ center: map.unproject([a.left - b.left + a.width / 2, a.top - b.top + a.height / 2]), zoom: map.getZoom(), bearing: map.getBearing() });
        if (small.isStyleLoaded()) for (const id of ["h1", "h2"]) small.setLayoutProperty(id, "visibility", id === other() ? "visible" : "none");
      };
      small.once("load", follow);
      listeners.push(follow);
      return follow;
    },
  };
}
