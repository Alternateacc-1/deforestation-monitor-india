// Small map maths shared by the live map, the drawn fallback and the picture card.

export const merc = ([lon, lat]) => [(lon + 180) / 360, (1 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / Math.PI) / 2];
export const unmerc = ([x, y]) => [x * 360 - 180, (Math.atan(Math.exp(Math.PI * (1 - 2 * y))) * 360) / Math.PI - 90];

export const polygons = (g) => (g.type === "Polygon" ? [g.coordinates] : g.coordinates);

export function boundsOf(geometry) {
  const ring = polygons(geometry).flatMap((p) => p[0]);
  const lon = ring.map((c) => c[0]);
  const lat = ring.map((c) => c[1]);
  return [Math.min(...lon), Math.min(...lat), Math.max(...lon), Math.max(...lat)];
}

/** Centre and zoom that fit a box [west, south, east, north] into the free part of a w x h frame. */
export function fit([w0, s, e, n], [w, h], pad) {
  const [x0, y0] = merc([w0, n]);
  const [x1, y1] = merc([e, s]);
  const k = Math.min((w - pad.left - pad.right) / (x1 - x0), (h - pad.top - pad.bottom) / (y1 - y0));
  return { center: unmerc([(x0 + x1) / 2, (y0 + y1) / 2]), zoom: Math.log2(k / 512), padding: pad };
}

/** Longitude and latitude to screen pixels for a flat camera. */
export function flatProjection({ center, zoom, padding: p }, [w, h]) {
  const k = 512 * 2 ** zoom;
  const [cx, cy] = merc(center);
  const ox = (w + p.left - p.right) / 2;
  const oy = (h + p.top - p.bottom) / 2;
  return (c) => {
    const [x, y] = merc(c);
    return [ox + (x - cx) * k, oy + (y - cy) * k];
  };
}

/** Position on a 10 m chip whose pixel `at` holds the point `from`. The chips are in UTM zone 44N (central meridian
 *  81 E), so the local east/north offset is turned by the grid convergence. */
export function onChip(from, at) {
  const rad = Math.PI / 180;
  const e2 = 0.00669437999014;
  return ([lon, lat]) => {
    const f = ((from[1] + lat) / 2) * rad;
    const s = 1 - e2 * Math.sin(f) ** 2;
    const east = ((lon - from[0]) * rad * 6378137 * Math.cos(f)) / Math.sqrt(s);
    const north = ((lat - from[1]) * rad * 6378137 * (1 - e2)) / s ** 1.5;
    const turn = ((from[0] + lon) / 2 - 81) * rad * Math.sin(f);
    return [
      at[0] + 0.5 + (east * Math.cos(turn) - north * Math.sin(turn)) / 10,
      at[1] + 0.5 - (east * Math.sin(turn) + north * Math.cos(turn)) / 10,
    ];
  };
}

/** The square of 1 ha (100 m a side) around a point, counterclockwise. */
export function hectare([lon, lat]) {
  const y = 50 / 110745; // metres to degrees at this latitude
  const x = 50 / (111320 * Math.cos((lat * Math.PI) / 180) * 1.0005);
  return { type: "Polygon", coordinates: [[[lon - x, lat - y], [lon + x, lat - y], [lon + x, lat + y], [lon - x, lat + y], [lon - x, lat - y]]] };
}

export const svgPath = (geometry, project, digits = 1) =>
  polygons(geometry)
    .flat()
    .map((ring) => "M" + ring.map((c) => project(c).map((v) => v.toFixed(digits)).join(" ")).join("L") + "Z")
    .join("");
