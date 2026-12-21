// The one map behind the first half of the page. Vector tiles only. It takes no touch, wheel or focus unless the
// visitor chooses to explore. Until it is ready, or if it cannot run, a drawn version stands in at the same camera.

import { boundsOf, fit, flatProjection, svgPath } from "./geo.js";

const TILES = "https://tiles.openfreemap.org";
const LIBRARY = "vendor/maplibre-gl-6.23.0/maplibre-gl";
const C = { land: "#e8ece2", sea: "#1e4540", lake: "#b4c8c4", forest: "#2c5a45", deep: "#14261f", change: "#f2b640", edge: "#8a5a08", light: "#f4f6f0" };
const HANDLERS = ["dragPan", "scrollZoom", "touchZoomRotate", "doubleClickZoom", "keyboard"];
const REGIONS = [81.75, 22.45, 83.45, 24.45]; // both regions with room for their labels
const NEAR = 7; // from here in, the tiles are used: they hold forest from this zoom on
const NONE = { type: "FeatureCollection", features: [] };
const feature = (geometry, properties = {}) => ({ type: "Feature", geometry, properties });

function style() {
  const label = { "text-font": ["Noto Sans Regular"], "text-field": ["coalesce", ["get", "name:latin"], ["get", "name"]] };
  return {
    version: 8,
    projection: { type: "globe" },
    glyphs: `${TILES}/fonts/{fontstack}/{range}.pbf`,
    transition: { duration: 900 },
    sources: { osm: { type: "vector", url: `${TILES}/planet` }, world: { type: "geojson", data: new URL("../img/land.json", import.meta.url).href } },
    layers: [
      // the globe is drawn from one small file; the tiles of the whole world are large and slow
      { id: "land", type: "background", paint: { "background-color": ["step", ["zoom"], C.sea, NEAR, C.land] } },
      { id: "world", type: "fill", source: "world", maxzoom: NEAR, paint: { "fill-color": C.land, "fill-antialias": false } },
      { id: "forest", type: "fill", source: "osm", "source-layer": "landcover", minzoom: NEAR, filter: ["==", ["get", "class"], "wood"], paint: { "fill-color": C.forest, "fill-antialias": false } },
      { id: "water", type: "fill", source: "osm", "source-layer": "water", minzoom: NEAR, paint: { "fill-color": C.lake } },
      { id: "river", type: "line", source: "osm", "source-layer": "waterway", minzoom: 8, filter: ["==", ["get", "class"], "river"], paint: { "line-color": C.lake, "line-width": ["interpolate", ["linear"], ["zoom"], 8, 0.6, 13, 2.4] } },
      { id: "road", type: "line", source: "osm", "source-layer": "transportation", minzoom: 9, filter: ["in", ["get", "class"], ["literal", ["trunk", "primary", "secondary"]]], paint: { "line-color": "#a9b8a6", "line-width": ["interpolate", ["linear"], ["zoom"], 9, 0.5, 13, 1.8] } },
      { id: "place", type: "symbol", source: "osm", "source-layer": "place", minzoom: 9, filter: ["in", ["get", "class"], ["literal", ["city", "town", "village"]]], layout: { ...label, "text-size": ["interpolate", ["linear"], ["zoom"], 9, 11, 13, 13], "text-padding": 14 }, paint: { "text-color": C.deep, "text-halo-color": "rgba(232,236,226,0.85)", "text-halo-width": 1.4 } },
    ],
  };
}

/** The labeller's answers as marks: filled = forest loss, ring = no loss, dashed ring = not decided. */
function markImage(kind, visited) {
  const size = 36;
  const canvas = Object.assign(document.createElement("canvas"), { width: size, height: size });
  const g = canvas.getContext("2d");
  const circle = (r, width, colour, dash = []) => {
    g.setLineDash(dash);
    g.lineWidth = width;
    g.strokeStyle = colour;
    g.beginPath();
    g.arc(size / 2, size / 2, r, 0, 2 * Math.PI);
    g.stroke();
  };
  if (visited) {
    circle(15.5, 4, C.deep);
    circle(15.5, 2, C.light);
  }
  if (kind === "loss") {
    g.fillStyle = C.light;
    g.beginPath();
    g.arc(size / 2, size / 2, 8, 0, 2 * Math.PI);
    g.fill();
    circle(9, 2.5, C.deep);
  } else {
    const dash = kind === "undecided" ? [5.2, 3.6] : [];
    circle(8, 7, C.deep, dash);
    circle(8, 3.6, C.light, dash);
  }
  return g.getImageData(0, 0, size, size);
}

export function createStage(root, story) {
  const area = boundsOf(story.area);
  const poster = root.querySelector(".globe");
  const sketch = root.querySelector(".sketch");
  const holder = root.querySelector(".map");
  const view = { camera: null, patches: false, only: null, dots: false, veil: false, here: null };
  const visited = new Set();
  const listeners = [];
  let map = null; // set once the map is on screen
  let onPick = () => {};

  const size = () => [root.clientWidth, root.clientHeight];

  // The free part of the frame: panels sit on the left on wide screens, and above or below the map on phones.
  function padding(act) {
    const [w, h] = size();
    const bar = 56;
    if (w > 860) {
      const panel = Math.min(w * 0.46, 480);
      const right = act === "card" ? Math.min(w * 0.27, 320) + 80 : 40;
      return { left: panel + 40, right, top: bar + 32, bottom: 32 };
    }
    const side = 16;
    const under = { opening: 0.18, regions: 0.2, check: 0.63, card: 0.6 }[act] ?? 0.36;
    return { left: side, right: side, top: { opening: h * 0.44, regions: h * 0.5 }[act] ?? bar + 12, bottom: h * under };
  }

  const cameras = {
    globe() {
      // the same place and size on screen as the drawn globe, so one can fade into the other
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
      };
    },
    regions() {
      const c = fit(REGIONS, size(), padding("regions"));
      return { ...c, zoom: Math.max(c.zoom, NEAR + 0.02) };
    },
    area: (act) => fit(area, size(), padding(act)),
    place: (at, act) => ({ center: at, zoom: 12.7, padding: padding(act) }),
    shape: (geometry, act) => {
      const c = fit(boundsOf(geometry), size(), padding(act));
      return { ...c, zoom: Math.min(c.zoom - 0.4, 13) };
    },
  };

  const project = (c) => {
    if (map) {
      const p = map.project(c);
      return [p.x, p.y];
    }
    return flatProjection(view.camera, size())(c);
  };

  function draw() {
    const [w, h] = size();
    if (!view.camera || view.camera.zoom < 4) return (sketch.innerHTML = "");
    const p = flatProjection(view.camera, [w, h]);
    const patches = story.patches.filter((f) => (view.only ? f.properties.id === view.only : view.patches));
    const s = story.singrauli;
    const box = { type: "Polygon", coordinates: [[[s[0], s[1]], [s[2], s[1]], [s[2], s[3]], [s[0], s[3]]]] };
    const dot = (q) => {
      const [x, y] = p([q.lon, q.lat]);
      return `<circle class="${q.result.replace(" ", "-")}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4"/>`;
    };
    const here = view.here && p(view.here);
    sketch.setAttribute("viewBox", `0 0 ${w} ${h}`);
    sketch.innerHTML = `<path class="area" d="${svgPath(story.area, p)}${svgPath(box, p)}"/>
      ${patches.map((f) => `<path class="patch" d="${svgPath(f.geometry, p)}"/>`).join("")}
      ${view.dots ? story.points.map(dot).join("") : ""}
      ${here ? `<circle class="here" cx="${here[0].toFixed(1)}" cy="${here[1].toFixed(1)}" r="13"/>` : ""}`;
  }

  function dotFeatures() {
    return {
      type: "FeatureCollection",
      features: story.points.map((q) =>
        feature({ type: "Point", coordinates: [q.lon, q.lat] }, { id: q.id, icon: `${q.result}${visited.has(q.id) ? "-visited" : ""}` }),
      ),
    };
  }

  function paint() {
    if (!map) return draw();
    const opacity = (on, v) => (on ? v : 0);
    const change = view.only ? ["case", ["==", ["get", "id"], view.only], 1, 0] : view.patches ? 1 : 0;
    map.setPaintProperty("patch-glow", "line-opacity", ["*", 0.55, change]);
    map.setPaintProperty("patch-fill", "fill-opacity", ["*", 0.9, change]);
    map.setPaintProperty("patch-edge", "line-opacity", change);
    map.setPaintProperty("dots", "icon-opacity", opacity(view.dots, 1));
    map.setPaintProperty("veil", "fill-opacity", opacity(view.veil, 0.74));
    map.getSource("here").setData(view.here ? feature({ type: "Point", coordinates: view.here }) : NONE);
  }

  function show(next) {
    Object.assign(view, { patches: false, only: null, dots: false, veil: false, here: null }, next);
    paint();
  }

  /** Move the camera. Resolves when it has arrived (or was replaced by another move). */
  function go(camera, duration = 1400) {
    view.camera = camera;
    if (!map) {
      draw();
      listeners.forEach((f) => f());
      return Promise.resolve();
    }
    if (!duration || matchMedia("(prefers-reduced-motion: reduce)").matches) {
      map.jumpTo(camera);
      return Promise.resolve();
    }
    return new Promise((done) => {
      map.stop();
      map.flyTo({ ...camera, duration, essential: true });
      map.once("moveend", done);
    });
  }

  function addStory(m) {
    for (const kind of ["loss", "not loss", "undecided"]) {
      m.addImage(kind, markImage(kind, false), { pixelRatio: 2 });
      m.addImage(`${kind}-visited`, markImage(kind, true), { pixelRatio: 2 });
    }
    const outside = [[60, 5], [100, 5], [100, 40], [60, 40], [60, 5]];
    const s = story.singrauli;
    const box = [[[s[0], s[1]], [s[2], s[1]], [s[2], s[3]], [s[0], s[3]], [s[0], s[1]]]];
    const data = {
      veil: feature({ type: "Polygon", coordinates: [outside, story.area.coordinates[0]] }),
      area: { type: "FeatureCollection", features: [feature(story.area), feature({ type: "Polygon", coordinates: box })] },
      patches: { type: "FeatureCollection", features: story.patches },
      dots: dotFeatures(),
      here: NONE,
    };
    for (const [id, d] of Object.entries(data)) m.addSource(id, { type: "geojson", data: d });
    m.addLayer({ id: "veil", type: "fill", source: "veil", minzoom: 8, paint: { "fill-color": C.land, "fill-opacity": 0 } }, "place");
    m.addLayer({ id: "area", type: "line", source: "area", paint: { "line-color": C.deep, "line-width": 1.6 } });
    m.addLayer({ id: "patch-glow", type: "line", source: "patches", paint: { "line-color": C.change, "line-width": 9, "line-blur": 8, "line-opacity": 0 } });
    m.addLayer({ id: "patch-fill", type: "fill", source: "patches", paint: { "fill-color": C.change, "fill-opacity": 0 } });
    m.addLayer({ id: "patch-edge", type: "line", source: "patches", paint: { "line-color": C.edge, "line-width": 1, "line-opacity": 0 } });
    m.addLayer({ id: "dots", type: "symbol", source: "dots", layout: { "icon-image": ["get", "icon"], "icon-allow-overlap": true, "icon-ignore-placement": true, "icon-size": ["interpolate", ["linear"], ["zoom"], 9.5, 0.5, 13, 1.1] }, paint: { "icon-opacity": 0 } });
    m.addLayer({ id: "here", type: "circle", source: "here", paint: { "circle-radius": 13, "circle-color": "transparent", "circle-stroke-color": C.light, "circle-stroke-width": 3 } });
    m.addLayer({ id: "here-edge", type: "circle", source: "here", paint: { "circle-radius": 16, "circle-color": "transparent", "circle-stroke-color": C.deep, "circle-stroke-width": 3 } });
  }

  let loading = null;
  /** Load the library and put the live map in place of the drawing. Resolves true when it is on screen. */
  function load() {
    loading ??= (async () => {
      const css = Object.assign(document.createElement("link"), { rel: "stylesheet", href: `${LIBRARY}.css` });
      document.head.append(css);
      const { Map } = await import(`../${LIBRARY}.mjs`);
      const m = new Map({ container: holder, style: style(), ...view.camera, maxZoom: 13, attributionControl: false, dragRotate: false, pitchWithRotate: false, touchPitch: false, renderWorldCopies: false });
      m.touchZoomRotate.disableRotation();
      HANDLERS.forEach((h) => m[h].disable());
      m.getCanvas().tabIndex = -1;
      m.setPadding(view.camera.padding);
      await new Promise((ok, no) => {
        m.once("load", ok);
        setTimeout(() => no(new Error("map timeout")), 15000);
      });
      addStory(m);
      m.jumpTo(view.camera); // the page may have moved on while the map was loading
      await new Promise((ok) => m.once("render", ok));
      map = m;
      m.on("move", () => listeners.forEach((f) => f()));
      m.on("click", (e) => {
        const box = [[e.point.x - 14, e.point.y - 14], [e.point.x + 14, e.point.y + 14]];
        const hits = m.queryRenderedFeatures(box, { layers: ["dots", "patch-fill"] });
        const away = (f) => Math.hypot(...project(f.geometry.coordinates).map((v, i) => v - [e.point.x, e.point.y][i]));
        const dots = hits.filter((f) => f.layer.id === "dots").sort((a, b) => away(a) - away(b));
        const hit = dots[0] ?? hits[0];
        if (hit) onPick(hit.layer.id === "dots" ? "point" : "patch", hit.properties.id);
      });
      m.jumpTo(view.camera);
      paint();
      root.classList.add("live");
      return true;
    })().catch(() => {
      root.classList.add("drawn");
      return false;
    });
    return loading;
  }

  new ResizeObserver(() => view.camera && listeners.forEach((f) => f("resize"))).observe(root);

  return {
    cameras, go, show, load, project,
    get camera() { return view.camera; },
    get live() { return Boolean(map); },
    stop: () => map?.stop(),
    onMove: (f) => listeners.push(f),
    onPick: (f) => (onPick = f),
    visit(id) {
      visited.add(id);
      map?.getSource("dots").setData(dotFeatures());
    },
    /** Clicks reach the map in the explorer; dragging and zooming only after "Explore the map". */
    clickable: (on) => (root.inert = !on),
    explore(on) {
      if (!map) return;
      HANDLERS.forEach((h) => map[h][on ? "enable" : "disable"]());
      map.getCanvas().tabIndex = on ? 0 : -1;
      if (on) map.getCanvas().focus({ preventScroll: true });
    },
  };
}
