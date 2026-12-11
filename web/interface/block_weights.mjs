/**
 * Per-block LoRA weights: the `lora_<n>_blocks` text, its presets, and a bar editor for one group.
 *
 * Entries are `target=weight` joined by `;`, a target `group`, `group.index` or
 * `group.first-last`, a weight 0 to 2. Later entries win.
 */

import { elementPoint } from "./pointer.mjs";
import { surfaceRatio, watchSurfaceRatio } from "./resolution.mjs";
import { onThemeChange, readTheme } from "./theme.mjs";

const LOG_NAME = "WASNodeSuite.BlockWeights";

//: The weight range, and the weight a block keeps when nothing names it.
export const MIN_WEIGHT = 0;
export const MAX_WEIGHT = 2;
export const NEUTRAL = 1;

// The most entries the node reads from one row's text.
const MAX_RULES = 512;

// The most groups, and the most indices of one group, taken from the route.
const MAX_GROUPS = 64;
const MAX_INDICES = 1024;

// One entry, read exactly as the node reads it: group, first index, last index, weight.
const RULE = /^\s*([A-Za-z_][\w.]*?)(?:\.(\d+)(?:-(\d+))?)?\s*=\s*(-?\d+(?:\.\d+)?)\s*$/;

// A group name an entry can address.
const GROUP_NAME = /^[A-Za-z_][\w.]*$/;

// Steps a drag paints in, plain and with Shift held.
const STEP = 0.05;
const FINE_STEP = 0.01;

// The bar editor's margins, in CSS pixels: the weight labels, the right edge, the top and the indices.
const GUTTER_LEFT = 22;
const GUTTER_RIGHT = 6;
const GUTTER_TOP = 8;
const GUTTER_BOTTOM = 16;

// Narrowest spacing between two index labels under the bars, in CSS pixels.
const LABEL_SPACING = 24;

// Index label intervals tried in turn.
const LABEL_STEPS = [1, 2, 5, 10, 20, 25, 50, 100, 200, 500];

/**
 * A weight held to the range and to two decimals.
 *
 * @param {number} value - The weight.
 * @returns {number} The weight, 0 to 2, at most two decimals.
 */
export function roundWeight(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return NEUTRAL;
  return Number(Math.min(MAX_WEIGHT, Math.max(MIN_WEIGHT, number)).toFixed(2));
}

/**
 * A weight as an entry writes it.
 *
 * @param {number} value - The weight.
 * @returns {string} As `0.8` or `1`.
 */
export function weightText(value) {
  return String(roundWeight(value));
}

/**
 * The groups a route answer names, checked and bounded.
 *
 * @param {unknown} raw - The route's `blocks` list.
 * @returns {Array<{group: string, indices: number[]|null}>} Groups in model order, each with its
 *   sorted indices, or null for a part with no index.
 */
export function readBlockList(raw) {
  if (!Array.isArray(raw)) return [];
  const groups = [];
  const seen = new Set();
  for (const item of raw) {
    if (groups.length >= MAX_GROUPS) break;
    const group = typeof item?.group === "string" ? item.group : "";
    if (!GROUP_NAME.test(group) || group.length > 128 || seen.has(group)) continue;
    let indices = null;
    if (Array.isArray(item.indices)) {
      const unique = new Set();
      for (const index of item.indices) {
        if (unique.size >= MAX_INDICES) break;
        if (Number.isInteger(index) && index >= 0) unique.add(index);
      }
      if (!unique.size) continue;
      indices = [...unique].sort((a, b) => a - b);
    }
    seen.add(group);
    groups.push({ group, indices });
  }
  return groups;
}

/**
 * The key one block's weight is held under.
 *
 * @param {string} group - The group.
 * @param {number|null} index - The index, or null for a part with no index.
 * @returns {string} As `blocks.12` or `final_layer`.
 */
export function blockKey(group, index) {
  return index === null || index === undefined ? group : `${group}.${index}`;
}

/**
 * Read a row's text against the groups its LoRA touches.
 *
 * @param {string} text - The row's block text.
 * @param {Array<{group: string, indices: number[]|null}>} groups - From `readBlockList`.
 * @returns {{values: Map<string, number>, kept: string[], unreadable: number, foreign: number}}
 *   Every block's weight by `blockKey`, the entries kept as written, and how many of those the
 *   node cannot read or that name blocks this LoRA does not have.
 */
export function parseBlockText(text, groups) {
  const values = new Map();
  const byName = new Map();
  for (const entry of groups) {
    byName.set(entry.group, entry);
    if (entry.indices === null) values.set(entry.group, NEUTRAL);
    else for (const index of entry.indices) values.set(blockKey(entry.group, index), NEUTRAL);
  }
  const kept = [];
  let unreadable = 0;
  let foreign = 0;
  const items = String(text ?? "").split(";");
  items.forEach((item, place) => {
    if (!item.trim()) return;
    const match = place < MAX_RULES ? RULE.exec(item) : null;
    if (!match) {
      kept.push(item.trim());
      unreadable += 1;
      return;
    }
    const [, name, first, last, raw] = match;
    const entry = byName.get(name);
    const ranged = first !== undefined;
    if (!entry || (ranged && entry.indices === null)) {
      kept.push(item.trim());
      foreign += 1;
      return;
    }
    const weight = roundWeight(Number(raw));
    if (entry.indices === null) {
      values.set(name, weight);
      return;
    }
    let low = ranged ? Number(first) : -Infinity;
    let high = ranged ? Number(last ?? first) : Infinity;
    if (high < low) [low, high] = [high, low];
    for (const index of entry.indices) {
      if (index >= low && index <= high) values.set(blockKey(name, index), weight);
    }
  });
  return { values, kept, unreadable, foreign };
}

/**
 * The entries for one indexed group's weights, every run over a base weight.
 *
 * @param {string} group - The group.
 * @param {number[]} indices - Its indices, sorted.
 * @param {number[]} weights - One weight per index.
 * @param {number} base - The weight runs are written against.
 * @returns {string[]} The entries, with `group=base` first where the base is not 1.
 */
function runEntries(group, indices, weights, base) {
  const entries = base === NEUTRAL ? [] : [`${group}=${weightText(base)}`];
  let start = 0;
  while (start < weights.length) {
    let end = start;
    while (end + 1 < weights.length && weights[end + 1] === weights[start]) end += 1;
    if (weights[start] !== base) {
      const span = start === end ? `${indices[start]}` : `${indices[start]}-${indices[end]}`;
      entries.push(`${group}.${span}=${weightText(weights[start])}`);
    }
    start = end + 1;
  }
  return entries;
}

/**
 * Write a row's text in its shortest form, the entries kept as written first.
 *
 * @param {Array<{group: string, indices: number[]|null}>} groups - From `readBlockList`.
 * @param {Map<string, number>} values - Every block's weight by `blockKey`.
 * @param {string[]} [kept] - Entries carried through unchanged.
 * @returns {string} The text, empty when every block is at 1 and nothing is kept.
 */
export function formatBlockText(groups, values, kept = []) {
  const entries = [...kept];
  for (const entry of groups) {
    if (entry.indices === null) {
      const weight = roundWeight(values.get(entry.group) ?? NEUTRAL);
      if (weight !== NEUTRAL) entries.push(`${entry.group}=${weightText(weight)}`);
      continue;
    }
    const weights = entry.indices.map((index) => roundWeight(values.get(blockKey(entry.group, index)) ?? NEUTRAL));
    const plain = runEntries(entry.group, entry.indices, weights, NEUTRAL);
    // The most common weight, as a base the rest are written against.
    const counts = new Map();
    for (const weight of weights) counts.set(weight, (counts.get(weight) ?? 0) + 1);
    let base = NEUTRAL;
    for (const [weight, count] of counts) {
      if (count > (counts.get(base) ?? 0)) base = weight;
    }
    const based = base === NEUTRAL ? plain : runEntries(entry.group, entry.indices, weights, base);
    entries.push(...(based.join(";").length < plain.join(";").length ? based : plain));
  }
  return entries.join(";");
}

/** The presets offered for every indexed group of a row, each a weight by position. */
export const BLOCK_PRESETS = Object.freeze([
  { id: "all", label: "All 1", hint: "Every block as trained", weight: () => 1 },
  { id: "early", label: "Early only", hint: "First third at 1, the rest off", weight: (i, n) => (i < third(n, 1) ? 1 : 0) },
  {
    id: "middle",
    label: "Middle only",
    hint: "Middle third at 1, the rest off",
    weight: (i, n) => (i >= third(n, 1) && i < third(n, 2) ? 1 : 0),
  },
  { id: "late", label: "Late only", hint: "Last third at 1, the rest off", weight: (i, n) => (i >= third(n, 2) ? 1 : 0) },
  { id: "ramp_up", label: "Ramp up", hint: "From 0 at the first block to 1 at the last", weight: (i, n) => (n > 1 ? i / (n - 1) : 1) },
  { id: "ramp_down", label: "Ramp down", hint: "From 1 at the first block to 0 at the last", weight: (i, n) => (n > 1 ? 1 - i / (n - 1) : 1) },
  { id: "skip_early", label: "Skip early", hint: "First third off, the rest at 1", weight: (i, n) => (i < third(n, 1) ? 0 : 1) },
]);

/**
 * Where a third of a group ends.
 *
 * @param {number} count - Blocks in the group.
 * @param {number} part - 1 for the first third's end, 2 for the second's.
 * @returns {number} The position of the first block past that third.
 */
function third(count, part) {
  return Math.round((count * part) / 3);
}

/**
 * One preset's weights for a group.
 *
 * @param {object} preset - An entry of `BLOCK_PRESETS`.
 * @param {number} count - Blocks in the group.
 * @returns {number[]} One weight per block.
 */
export function presetWeights(preset, count) {
  const weights = [];
  for (let index = 0; index < count; index += 1) weights.push(roundWeight(preset.weight(index, count)));
  return weights;
}

/**
 * A bar graph editing one indexed group's weights: drag to paint, double-click a bar for 1.
 *
 * @param {object} options - Settings.
 * @param {string} options.group - The group's name, for the readout.
 * @param {number[]} options.indices - Its indices, one bar each.
 * @param {(weights: number[]) => void} options.onCommit - Called once per gesture with every weight.
 * @param {(text: string|null) => void} [options.onHover] - Called with `blocks.12: 0.80` for the
 *   bar under the pointer or being painted, and null when there is none.
 * @param {string} [options.logName] - Prefix for logged failures.
 * @returns {{element: HTMLElement, setWeights: (weights: number[]) => void, weights: () => number[],
 *   schedulePaint: () => void, dispose: () => void}} The editor.
 */
export function createBlockBars({ group, indices, onCommit, onHover, logName = LOG_NAME }) {
  const count = indices.length;
  const element = document.createElement("div");
  element.style.cssText = "position:relative;min-width:0;cursor:crosshair;touch-action:none;user-select:none";
  const canvas = document.createElement("canvas");
  canvas.style.cssText = "position:absolute;inset:0;width:100%;height:100%;display:block";
  element.appendChild(canvas);

  const state = {
    weights: new Array(count).fill(NEUTRAL),
    committed: new Array(count).fill(NEUTRAL),
    hover: -1,
    painting: false,
    pointer: -1,
    last: null,
    frame: 0,
    disposed: false,
    reported: undefined,
  };

  /**
   * The plot's geometry at the element's present size.
   *
   * @returns {{width: number, height: number, left: number, right: number, top: number,
   *   bottom: number, pitch: number}} CSS pixels.
   */
  function layout() {
    const width = Math.max(1, element.clientWidth);
    const height = Math.max(1, element.clientHeight);
    const left = GUTTER_LEFT;
    const right = Math.max(left + 1, width - GUTTER_RIGHT);
    const top = GUTTER_TOP;
    const bottom = Math.max(top + 1, height - GUTTER_BOTTOM);
    return { width, height, left, right, top, bottom, pitch: (right - left) / Math.max(1, count) };
  }

  /**
   * The vertical position of a weight.
   *
   * @param {object} box - From `layout`.
   * @param {number} weight - The weight.
   * @returns {number} CSS pixels from the top.
   */
  function yOf(box, weight) {
    return box.bottom - (weight / MAX_WEIGHT) * (box.bottom - box.top);
  }

  /**
   * The bar under a horizontal position, held to the ends.
   *
   * @param {object} box - From `layout`.
   * @param {number} x - CSS pixels from the left.
   * @returns {number} Position in the group.
   */
  function barAt(box, x) {
    return Math.max(0, Math.min(count - 1, Math.floor((x - box.left) / box.pitch)));
  }

  /**
   * The weight at a vertical position, in the step a drag paints in.
   *
   * @param {object} box - From `layout`.
   * @param {number} y - CSS pixels from the top.
   * @param {boolean} fine - Shift held.
   * @returns {number} The weight.
   */
  function weightAt(box, y, fine) {
    const raw = ((box.bottom - y) / (box.bottom - box.top)) * MAX_WEIGHT;
    const step = fine ? FINE_STEP : STEP;
    return roundWeight(Math.round(raw / step) * step);
  }

  /**
   * Tell `onHover` about the bar being painted or under the pointer, when it changed.
   *
   * @returns {void}
   */
  function report() {
    if (typeof onHover !== "function") return;
    const at = state.painting && state.last ? state.last.bar : state.hover;
    const text = at >= 0 ? `${group}.${indices[at]}: ${state.weights[at].toFixed(2)}` : null;
    if (text === state.reported) return;
    state.reported = text;
    try {
      onHover(text);
    } catch (error) {
      console.error(`[${logName}] The bar readout failed:`, error);
    }
  }

  /**
   * Draw the bars, the reference line at 1 and the labels.
   *
   * @returns {void}
   */
  function paint() {
    state.frame = 0;
    if (state.disposed) return;
    const box = layout();
    const ratio = surfaceRatio(element);
    const wide = Math.round(box.width * ratio);
    const tall = Math.round(box.height * ratio);
    if (canvas.width !== wide || canvas.height !== tall) {
      canvas.width = wide;
      canvas.height = tall;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, box.width, box.height);
    const theme = readTheme();
    const accent = theme.cardAccent ?? theme.accent;

    // Faint lines at 0, 0.5, 1.5 and 2.
    ctx.strokeStyle = theme.border;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1;
    for (const level of [0, 0.5, 1.5, 2]) {
      const y = Math.round(yOf(box, level)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(box.left, y);
      ctx.lineTo(box.right, y);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    const gap = box.pitch > 7 ? 2 : box.pitch > 3.5 ? 1 : 0;
    const zero = yOf(box, 0);
    for (let at = 0; at < count; at += 1) {
      const x = box.left + at * box.pitch;
      if (at === state.hover || (state.painting && state.last?.bar === at)) {
        ctx.fillStyle = theme.fg;
        ctx.globalAlpha = 0.07;
        ctx.fillRect(x, box.top, box.pitch, box.bottom - box.top);
      }
      const weight = state.weights[at];
      const top = yOf(box, weight);
      const changed = weight !== NEUTRAL;
      ctx.fillStyle = changed ? accent : theme.fgMuted;
      ctx.globalAlpha = changed ? 0.9 : 0.5;
      ctx.fillRect(x + gap / 2, Math.min(top, zero - 1), Math.max(1, box.pitch - gap), Math.max(1, zero - top));
    }
    ctx.globalAlpha = 1;

    // The weight as trained, dashed across every bar.
    const one = Math.round(yOf(box, NEUTRAL)) + 0.5;
    ctx.strokeStyle = theme.fg;
    ctx.globalAlpha = 0.7;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(box.left, one);
    ctx.lineTo(box.right, one);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;

    // Weight labels in the left margin, clear of the lines they name.
    ctx.fillStyle = theme.fgMuted;
    ctx.font = "10px system-ui,sans-serif";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    for (const level of [0, 1, 2]) {
      ctx.fillText(String(level), box.left - 6, Math.max(6, Math.min(box.height - 6, yOf(box, level))));
    }

    // Index labels under the bars, as many as fit.
    const step = LABEL_STEPS.find((candidate) => candidate * box.pitch >= LABEL_SPACING) ?? count;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.font = "9.5px system-ui,sans-serif";
    for (let at = 0; at < count; at += step) {
      ctx.fillText(String(indices[at]), box.left + (at + 0.5) * box.pitch, box.bottom + 3);
    }
    report();
  }

  /**
   * Draw again on the next frame.
   *
   * @returns {void}
   */
  function schedulePaint() {
    if (state.frame || state.disposed) return;
    state.frame = requestAnimationFrame(() => {
      try {
        paint();
      } catch (error) {
        console.error(`[${logName}] Failed to draw the block bars:`, error);
      }
    });
  }

  /**
   * Set every bar from one painted position to another, along the line between them.
   *
   * @param {{bar: number, weight: number}} from - Where the stroke was.
   * @param {{bar: number, weight: number}} to - Where it is now.
   * @param {boolean} fine - Shift held.
   * @returns {void}
   */
  function paintSpan(from, to, fine) {
    const step = fine ? FINE_STEP : STEP;
    const span = to.bar - from.bar;
    const low = Math.min(from.bar, to.bar);
    const high = Math.max(from.bar, to.bar);
    for (let at = low; at <= high; at += 1) {
      const share = span ? (at - from.bar) / span : 1;
      const weight = from.weight + share * (to.weight - from.weight);
      state.weights[at] = roundWeight(Math.round(weight / step) * step);
    }
  }

  /**
   * End a stroke, writing what it painted or taking it back.
   *
   * @param {boolean} commit - Write the painted weights. False restores the last written ones.
   * @returns {void}
   */
  function endStroke(commit) {
    const held = state.painting;
    const pointerId = state.pointer;
    // The stroke is cleared before the capture is released, so `lostpointercapture` finds none.
    state.painting = false;
    state.pointer = -1;
    state.last = null;
    if (pointerId >= 0 && element.hasPointerCapture?.(pointerId)) element.releasePointerCapture?.(pointerId);
    if (!held) return;
    if (commit && state.weights.some((weight, at) => weight !== state.committed[at])) {
      state.committed = state.weights.slice();
      try {
        onCommit(state.weights.slice());
      } catch (error) {
        console.error(`[${logName}] Failed to write the block weights:`, error);
      }
    } else if (!commit) {
      state.weights = state.committed.slice();
    }
    schedulePaint();
  }

  const onPointerDown = (event) => {
    if (event.button !== 0) return;
    const box = layout();
    const at = elementPoint(element, event);
    const bar = barAt(box, at.x);
    const weight = weightAt(box, at.y, event.shiftKey);
    state.painting = true;
    state.pointer = event.pointerId;
    state.last = { bar, weight };
    state.weights[bar] = weight;
    element.setPointerCapture?.(event.pointerId);
    event.stopPropagation();
    event.preventDefault();
    schedulePaint();
  };

  const onPointerMove = (event) => {
    const box = layout();
    const at = elementPoint(element, event);
    if (!state.painting) {
      const inside = at.x >= box.left && at.x <= box.right && at.y >= 0 && at.y <= box.height;
      const hover = inside ? barAt(box, at.x) : -1;
      if (hover !== state.hover) {
        state.hover = hover;
        schedulePaint();
      }
      return;
    }
    // A button released over another window ends the stroke with no pointerup.
    if (!(event.buttons & 1)) {
      endStroke(false);
      return;
    }
    const next = { bar: barAt(box, at.x), weight: weightAt(box, at.y, event.shiftKey) };
    paintSpan(state.last, next, event.shiftKey);
    state.last = next;
    state.hover = next.bar;
    event.preventDefault();
    schedulePaint();
  };

  const onPointerUp = () => endStroke(true);
  const onPointerCancel = () => endStroke(false);

  const onPointerLeave = () => {
    if (state.hover === -1 || state.painting) return;
    state.hover = -1;
    schedulePaint();
  };

  const onDoubleClick = (event) => {
    const box = layout();
    const bar = barAt(box, elementPoint(element, event).x);
    event.preventDefault();
    if (state.weights[bar] === NEUTRAL && state.committed[bar] === NEUTRAL) return;
    state.weights[bar] = NEUTRAL;
    state.painting = true;
    endStroke(true);
  };

  const onContextMenu = (event) => event.preventDefault();

  element.addEventListener("pointerdown", onPointerDown);
  element.addEventListener("pointermove", onPointerMove);
  element.addEventListener("pointerup", onPointerUp);
  element.addEventListener("pointercancel", onPointerCancel);
  element.addEventListener("lostpointercapture", onPointerCancel);
  element.addEventListener("pointerleave", onPointerLeave);
  element.addEventListener("dblclick", onDoubleClick);
  element.addEventListener("contextmenu", onContextMenu);

  let releaseRatio = null;
  try {
    releaseRatio = watchSurfaceRatio(element, schedulePaint);
  } catch (error) {
    console.error(`[${logName}] Failed to watch the drawing resolution:`, error);
  }
  // Repaints at the new size when the window is resized.
  const sizeWatch = typeof ResizeObserver === "function" ? new ResizeObserver(() => schedulePaint()) : null;
  sizeWatch?.observe(element);
  const releaseTheme = onThemeChange(schedulePaint);

  return {
    element,
    schedulePaint,
    weights: () => state.weights.slice(),
    setWeights(weights) {
      if (state.painting) return;
      const next = indices.map((ignored, at) => roundWeight(weights?.[at] ?? NEUTRAL));
      state.weights = next;
      state.committed = next.slice();
      schedulePaint();
    },
    dispose() {
      state.disposed = true;
      if (state.frame) cancelAnimationFrame(state.frame);
      element.removeEventListener("pointerdown", onPointerDown);
      element.removeEventListener("pointermove", onPointerMove);
      element.removeEventListener("pointerup", onPointerUp);
      element.removeEventListener("pointercancel", onPointerCancel);
      element.removeEventListener("lostpointercapture", onPointerCancel);
      element.removeEventListener("pointerleave", onPointerLeave);
      element.removeEventListener("dblclick", onDoubleClick);
      element.removeEventListener("contextmenu", onContextMenu);
      sizeWatch?.disconnect();
      try {
        releaseRatio?.();
        releaseTheme?.();
      } catch (error) {
        console.error(`[${logName}] Failed to release the bar editor's watches:`, error);
      }
    },
  };
}
