/**
 * Weight, boost, curve, sharpness and taper of a stem or saved block in a conditioning stem prompt.
 */

/** Curves a stem's weight and boost follow over the clip. */
export const CURVES = ["constant", "rise", "fall", "early", "late", "bell", "keys"];

/** Largest weight, boost and sharpness a stem takes. */
export const MAX_WEIGHT = 32;
export const MAX_BOOST = 4;
export const MAX_SHARP = 4;

/** Weights the strength slider steps through, each twice the last. */
const STEPS = [1, 2, 4, 8, 16, 32];

/** Weight above which a curve can crossfade between two looks. */
const CURVE_LIMIT = 8;

/** Presets: the fields each sets. Curve and window are kept. */
export const PRESETS = {
  normal: { label: "Normal", hint: "The stem as written", fields: { weight: 1, boost: 1, sharp: 1, taper: 0 } },
  strong: { label: "Strong", hint: "Weight 8, boost 2: a clear push that keeps the scene",
    fields: { weight: 8, boost: 2, sharp: 1, taper: 0 } },
  extreme: { label: "Extreme", hint: "Weight 32, boost 2, sharp 2, taper 0.7: for speed, colour and light stems",
    fields: { weight: 32, boost: 2, sharp: 2, taper: 0.7 } },
};

/** Most points a drawn curve holds. */
export const MAX_POINTS = 16;

const CURVE_HINTS = {
  constant: "The same all clip",
  rise: "From nothing to full",
  fall: "From full to nothing",
  early: "Full at the start, gone by the middle",
  late: "From the middle to full at the end",
  bell: "Full in the middle",
  draw: "Draw the curve: drag its points, click to add one, double-click one to remove it",
  keys: "Follows the beat keys or beat curve wired into keys",
};

/** Each named curve as points across its window. */
const SHAPES = {
  rise: [[0, 0], [1, 1]],
  fall: [[0, 1], [1, 0]],
  early: [[0, 1], [0.5, 0]],
  late: [[0.5, 0], [1, 1]],
  bell: [[0, 0], [0.5, 1], [1, 0]],
};

const hundredths = (value) => Math.round(value * 100) / 100;

/**
 * Drawn curve points as the tag writes them, or empty when they do not read.
 *
 * @param {string|number[][]} points - `0/0,0.5/1` text, or `[position, level]` pairs.
 * @returns {string} Two to {@link MAX_POINTS} pairs, positions rising, everything 0 to 1.
 */
export function cleanPoints(points) {
  const pairs = Array.isArray(points) ? points
    : String(points ?? "").split(",").filter((bit) => bit.trim()).map((bit) => bit.split("/").map(Number));
  if (pairs.length < 2 || pairs.length > MAX_POINTS) return "";
  let last = -1;
  for (const [x, y] of pairs) {
    if (!(x >= 0 && x <= 1 && y >= 0 && y <= 1 && x > last)) return "";
    last = x;
  }
  return pairs.map(([x, y]) => `${hundredths(x)}/${hundredths(y)}`).join(",");
}

/**
 * A block's curve as `[position, level]` points: its drawn ones, or its named curve placed in its window.
 *
 * @param {{curve: string, points: string, start: number, end: number}} f - The block's fields.
 * @returns {number[][]} The points.
 */
export function pointsOf(f) {
  if (f.points) return f.points.split(",").map((bit) => bit.split("/").map(Number));
  const shape = SHAPES[f.curve] ?? [[0, 1], [1, 1]];
  return shape.map(([x, y]) => [hundredths(f.start + x * (f.end - f.start)), y]);
}

/**
 * A block's fields with their defaults filled in.
 *
 * @param {object} block - The block.
 * @returns {{weight: number, boost: number, curve: string, points: string, start: number, end: number,
 *   sharp: number, taper: number}} The fields.
 */
export function fieldsOf(block) {
  const num = (value, fallback) => (Number.isFinite(Number(value)) && value !== "" ? Number(value) : fallback);
  const points = cleanPoints(block.points);
  return {
    weight: num(block.weight, 1), boost: num(block.boost, 1),
    curve: !points && CURVES.includes(block.curve) ? block.curve : "", points,
    start: num(block.start, 0), end: num(block.end, 1), sharp: num(block.sharp, 1), taper: num(block.taper, 0),
  };
}

/**
 * The preset a block matches, or `custom`.
 *
 * @param {object} block - The block.
 * @returns {string} A key of {@link PRESETS}, or `custom`.
 */
export function presetOf(block) {
  const f = fieldsOf(block);
  for (const [key, preset] of Object.entries(PRESETS)) {
    if (Object.entries(preset.fields).every(([name, value]) => f[name] === value)) return key;
  }
  return "custom";
}

/**
 * One line naming a block's emphasis, as `Strong · rise, 0% to 50%`.
 *
 * @param {object} block - The block.
 * @returns {string} The line.
 */
export function summaryOf(block) {
  const f = fieldsOf(block);
  const preset = presetOf(block);
  const parts = [preset === "custom" ? `weight ${f.weight}, boost ${f.boost}` : PRESETS[preset].label];
  if (preset === "custom" && f.sharp !== 1) parts.push(`sharp ${f.sharp}`);
  if (preset === "custom" && f.taper) parts.push(`taper ${f.taper}`);
  if (f.points) parts.push("drawn curve");
  else if (f.curve && f.curve !== "constant") {
    const span = f.start || f.end !== 1 ? `, ${Math.round(f.start * 100)}% to ${Math.round(f.end * 100)}%` : "";
    parts.push(`${f.curve}${span}`);
  }
  return parts.join(" · ");
}

/**
 * Keeps typing, dragging and the wheel inside a control from reaching the canvas or the window behind it.
 *
 * @param {HTMLElement} control - The control.
 * @returns {HTMLElement} The same control.
 */
function contained(control) {
  control.addEventListener("pointerdown", (event) => event.stopPropagation());
  control.addEventListener("keydown", (event) => event.stopPropagation());
  control.addEventListener("wheel", (event) => event.stopPropagation(), { passive: true });
  return control;
}

/**
 * An element with inline CSS and text.
 *
 * @param {string} tag - The element's tag.
 * @param {string} css - Its CSS.
 * @param {string} text - Its text.
 * @returns {HTMLElement} The element.
 */
function make(tag, css = "", text = "") {
  const node = document.createElement(tag);
  node.style.cssText = css;
  if (text) node.textContent = text;
  return node;
}

/**
 * A number box held to a range.
 *
 * @param {number} value - The value shown.
 * @param {number} fallback - The value used when the box is cleared or holds no number.
 * @param {number} min - The least value.
 * @param {number} max - The greatest value.
 * @param {number} step - The arrows' step.
 * @param {string} hint - Its hover text.
 * @param {(value: number) => void} onSet - Called with the typed value, held to the range.
 * @param {string} style - The box's CSS.
 * @returns {HTMLInputElement} The box.
 */
export function numberBox(value, fallback, min, max, step, hint, onSet, style) {
  const box = make("input", style);
  box.type = "number";
  box.min = String(min);
  box.max = String(max);
  box.step = String(step);
  box.value = String(Number.isFinite(Number(value)) ? Number(value) : fallback);
  box.title = hint;
  box.addEventListener("change", () => {
    const typed = Number(box.value);
    onSet(Number.isFinite(typed) && box.value !== "" ? Math.max(min, Math.min(max, typed)) : fallback);
  });
  return contained(box);
}

/**
 * A preset menu for a stem in the node's own panel.
 *
 * @param {object} block - The block.
 * @param {(change: object) => void} set - Called with the fields that changed.
 * @param {string} style - The menu's CSS.
 * @returns {HTMLSelectElement} The menu.
 */
export function presetMenu(block, set, style) {
  const menu = make("select", style);
  for (const [key, preset] of Object.entries(PRESETS)) {
    const option = make("option", "", preset.label);
    option.value = key;
    option.title = preset.hint;
    menu.append(option);
  }
  const current = presetOf(block);
  if (current === "custom") {
    const option = make("option", "", "Custom");
    option.value = "custom";
    menu.append(option);
  }
  menu.value = current;
  menu.title = `${summaryOf(block)}. Open builder to set the curve and the rest`;
  menu.addEventListener("change", () => {
    if (PRESETS[menu.value]) set(PRESETS[menu.value].fields);
  });
  return contained(menu);
}

/**
 * The full emphasis editor of a stem or saved block, for the builder window.
 *
 * @param {object} block - The block.
 * @param {(change: object) => void} set - Called once per gesture with the fields that changed.
 * @param {{text: string, muted: string, accent: string, edge: string, inset: string, warn: string, font: string,
 *   field: string, button: (label: string, onPress: () => void, hint: string, on: boolean) => HTMLElement}} look -
 *   Colours, the font, the CSS of a number box, and a button maker from the window.
 * @param {{open?: boolean, onToggle?: (open: boolean) => void}} [more] - Whether More starts open, and a call when
 *   it is folded in or out.
 * @returns {HTMLElement} The editor.
 */
export function emphasisEditor(block, set, look, more = {}) {
  const f = fieldsOf(block);
  const root = make("div", "display:flex;flex-direction:column;gap:8px;min-width:0");
  const label = (text) => make("span", `flex:0 0 auto;min-width:72px;font:600 11px ${look.font};`
    + `letter-spacing:0.04em;text-transform:uppercase;color:${look.muted}`, text);
  const line = (...children) => {
    const row = make("div", "display:flex;align-items:center;gap:8px;min-width:0;flex-wrap:wrap");
    row.append(...children);
    return row;
  };

  const preset = presetOf(block);
  const presets = make("div", "display:flex;gap:4px;flex-wrap:wrap");
  for (const [key, each] of Object.entries(PRESETS)) {
    presets.append(look.button(each.label, () => set(each.fields), each.hint, preset === key));
  }
  if (preset === "custom") presets.append(look.button("Custom", () => {}, summaryOf(block), true));
  root.append(line(label("Preset"), presets));

  const slider = (min, max, step, value, hint, onSet) => {
    const range = make("input", `flex:1 1 120px;min-width:80px;accent-color:${look.accent}`);
    range.type = "range";
    range.min = String(min);
    range.max = String(max);
    range.step = String(step);
    range.value = String(value);
    range.title = hint;
    range.addEventListener("change", () => onSet(Number(range.value)));
    return contained(range);
  };
  const reading = (text) => make("span", `flex:0 0 auto;min-width:34px;font:600 12px ${look.font};color:${look.text}`,
    text);

  const nearest = (weight) => {
    const target = Math.log2(Math.max(weight, 0.5));
    return STEPS.reduce((best, w, at) => (Math.abs(Math.log2(w) - target) < Math.abs(Math.log2(STEPS[best]) - target)
      ? at : best), 0);
  };
  const weightRead = reading(`×${f.weight}`);
  const weightSlider = slider(0, STEPS.length - 1, 1, nearest(f.weight),
    "Strength: how much of the prompt's attention the stem takes; each step doubles it",
    (at) => set({ weight: STEPS[at] }));
  weightSlider.addEventListener("input", () => { weightRead.textContent = `×${STEPS[Number(weightSlider.value)]}`; });
  const weightBox = numberBox(f.weight, 1, 0, MAX_WEIGHT, 0.5, "Weight, 0 to 32: 0 = ignored, 1 = as written",
    (value) => set({ weight: value }), `${look.field};width:58px`);
  root.append(line(label("Strength"), weightSlider, weightRead, weightBox));

  const boostRead = reading(`${f.boost}`);
  const boostSlider = slider(1, MAX_BOOST, 0.25, f.boost,
    "Boost: pushes past the stem's own effect; 2 is strong, 3 and up can break the picture",
    (value) => set({ boost: value }));
  boostSlider.addEventListener("input", () => { boostRead.textContent = boostSlider.value; });
  root.append(line(label("Boost"), boostSlider, boostRead));

  const shapes = make("div", "display:flex;gap:4px;flex-wrap:wrap");
  for (const name of [...CURVES.slice(0, -1), "draw", "keys"]) {
    const on = name === "draw" ? Boolean(f.points) : !f.points && (f.curve || "constant") === name;
    const press = name === "draw"
      ? () => { if (!f.points) set({ curve: "", points: cleanPoints(pointsOf(f)), start: 0, end: 1 }); }
      : () => set({ curve: name === "constant" ? "" : name, points: "", start: 0, end: 1 });
    shapes.append(look.button(name, press, CURVE_HINTS[name], on));
  }
  root.append(line(label("Over time"), shapes));
  const curved = Boolean(f.points) || (f.curve && f.curve !== "keys");
  if (curved) root.append(curveGraph(f, set, look));

  if (curved && f.weight > CURVE_LIMIT) {
    root.append(make("div", `font:12px ${look.font};color:${look.warn}`,
      `A curve above weight ${CURVE_LIMIT} can crossfade between two looks. Stems that change the scene keep `
      + `${CURVE_LIMIT} or less on a curve; speed, colour and light stems take more.`));
  }

  const extra = make("details", "min-width:0");
  extra.append(make("summary", `cursor:pointer;font:600 11px ${look.font};letter-spacing:0.04em;`
    + `text-transform:uppercase;color:${look.muted}`, "More"));
  extra.open = more.open ?? (f.sharp !== 1 || f.taper !== 0);
  extra.addEventListener("toggle", () => more.onToggle?.(extra.open));
  extra.append(line(
    label("Sharp"), numberBox(f.sharp, 1, 1, MAX_SHARP, 0.25,
      "Sharp, 1 to 4: hands more of the stem's attention to its best matching words; 1 = even",
      (value) => set({ sharp: value }), `${look.field};width:58px`),
    label("Taper"), numberBox(f.taper, 0, 0, 1, 0.1,
      "Taper, 0 to 1: eases weight and boost back to 1 by the last sampling step; 0 = held",
      (value) => set({ taper: value }), `${look.field};width:58px`),
  ));
  root.append(extra);
  return root;
}

/**
 * A graph of a curve over the clip whose points are dragged, added with a click and removed with a double-click.
 *
 * @param {{curve: string, points: string, start: number, end: number}} f - The block's fields.
 * @param {(change: object) => void} set - Called once per gesture with the drawn `points`.
 * @param {{text: string, muted: string, accent: string, edge: string, inset: string, font: string}} look - Colours.
 * @returns {HTMLElement} The graph.
 */
function curveGraph(f, set, look) {
  const W = 300;
  const H = 90;
  const PAD = 9;
  const REACH = 10;
  const ns = "http://www.w3.org/2000/svg";
  const wrap = make("div", "display:flex;flex-direction:column;gap:2px;min-width:0");
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.style.cssText = `width:100%;max-width:420px;height:auto;border-radius:6px;background:${look.inset};`
    + `border:1px solid ${look.edge};touch-action:none;cursor:crosshair`;
  const shape = (tag, attrs, parent = svg) => {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    parent.append(node);
    return node;
  };
  const x = (share) => PAD + share * (W - 2 * PAD);
  const y = (lev) => H - PAD - lev * (H - 2 * PAD);
  for (const lev of [0, 0.5, 1]) {
    shape("line", { x1: PAD, x2: W - PAD, y1: y(lev), y2: y(lev), stroke: look.edge, "stroke-width": 1,
      "stroke-dasharray": lev === 0.5 ? "2 4" : "" });
  }
  const path = shape("polyline", { fill: "none", stroke: look.accent, "stroke-width": 2.5, "stroke-linejoin": "round" });
  const dots = shape("g", {});
  const caption = make("span", `font:11px ${look.font};color:${look.muted}`);
  const original = cleanPoints(pointsOf(f));
  const points = pointsOf(f);
  let active = -1;
  let lastPress = { at: -1, time: 0 };

  const draw = () => {
    const line = [[0, points[0][1]], ...points, [1, points[points.length - 1][1]]];
    path.setAttribute("points", line.map(([px, py]) => `${x(px).toFixed(1)},${y(py).toFixed(1)}`).join(" "));
    dots.replaceChildren();
    points.forEach(([px, py], at) => {
      shape("circle", { cx: x(px), cy: y(py), r: at === active ? 6 : 4.5, fill: at === active ? look.accent : look.inset,
        stroke: look.accent, "stroke-width": 2, style: "cursor:grab" }, dots);
    });
    const [px, py] = active >= 0 ? points[active] : [null, null];
    caption.textContent = active >= 0
      ? `${Math.round(px * 100)}% of the clip at ${Math.round(py * 100)}% strength`
      : "Drag a point to move it, click to add one, double-click a point to remove it.";
  };

  const at = (event) => {
    const box = svg.getBoundingClientRect();
    const vx = (event.clientX - box.left) / box.width * W;
    const vy = (event.clientY - box.top) / box.height * H;
    return { vx, vy, share: (vx - PAD) / (W - 2 * PAD), lev: (H - PAD - vy) / (H - 2 * PAD) };
  };
  const nearest = ({ vx, vy }) => {
    let best = -1;
    let gap = REACH;
    points.forEach(([px, py], i) => {
      const d = Math.hypot(x(px) - vx, y(py) - vy);
      if (d <= gap) {
        best = i;
        gap = d;
      }
    });
    return best;
  };
  const place = (i, share, lev) => {
    const lo = i > 0 ? points[i - 1][0] + 0.01 : 0;
    const hi = i < points.length - 1 ? points[i + 1][0] - 0.01 : 1;
    points[i] = [hundredths(Math.max(lo, Math.min(hi, share))), hundredths(Math.max(0, Math.min(1, lev)))];
  };
  const commit = () => {
    const drawn = cleanPoints(points);
    if (drawn && drawn !== original) set({ curve: "", points: drawn, start: 0, end: 1 });
  };
  const finish = (event) => {
    if (active < 0) return;
    active = -1;
    try {
      if (svg.hasPointerCapture?.(event.pointerId)) svg.releasePointerCapture(event.pointerId);
    } catch (error) {
      console.error("[WAS Conditioning Stems] Releasing the curve point failed:", error);
    }
    draw();
    commit();
  };

  svg.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    event.stopPropagation();
    const spot = at(event);
    active = nearest(spot);
    const again = active >= 0 && lastPress.at === active && event.timeStamp - lastPress.time < 400;
    lastPress = { at: active, time: event.timeStamp };
    if (again) {
      active = -1;
      if (points.length > 2) {
        points.splice(lastPress.at, 1);
        draw();
        commit();
      }
      return;
    }
    if (active < 0) {
      if (points.length >= MAX_POINTS || spot.share <= 0 || spot.share >= 1) return;
      const share = hundredths(spot.share);
      if (points.some(([px]) => Math.abs(px - share) < 0.01)) return;
      active = points.findIndex(([px]) => px > share);
      if (active < 0) active = points.length;
      points.splice(active, 0, [share, 0]);
      place(active, spot.share, spot.lev);
    }
    svg.setPointerCapture?.(event.pointerId);
    draw();
  });
  svg.addEventListener("pointermove", (event) => {
    if (active < 0) return;
    if (!(event.buttons & 1)) {
      finish(event);
      return;
    }
    const spot = at(event);
    place(active, spot.share, spot.lev);
    draw();
  });
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) svg.addEventListener(type, finish);
  svg.addEventListener("dblclick", (event) => event.stopPropagation());
  svg.addEventListener("wheel", (event) => event.stopPropagation(), { passive: true });
  draw();
  wrap.append(svg, caption);
  return wrap;
}
