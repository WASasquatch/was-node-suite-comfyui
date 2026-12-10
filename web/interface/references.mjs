/**
 * The cards Load References reads, worked out again in the browser: each card's kind, its
 * output socket, and the size `target_size` in `modules/media/references.py` brings it to.
 * No imports beyond the arithmetic and no DOM.
 */

import { roundHalfEven } from "./python_arithmetic.mjs";

/** The kinds of card, in the order their outputs are declared. */
export const KINDS = Object.freeze(["image", "video", "audio"]);

/** Output sockets declared per kind. */
export const SLOTS = Object.freeze({ image: 16, video: 8, audio: 8 });

/** Suffixes read as each kind. A GIF is a picture. */
export const EXTENSIONS = Object.freeze({
  image: Object.freeze([".jpeg", ".jpg", ".png", ".tiff", ".gif", ".bmp", ".webp"]),
  video: Object.freeze([".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".mpg", ".mpeg", ".wmv", ".flv"]),
  audio: Object.freeze([".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".aiff", ".wma"]),
});

/** Every output name, in declared order. */
export const OUTPUT_NAMES = Object.freeze(
  KINDS.flatMap((kind) => Array.from({ length: SLOTS[kind] }, (unused, index) => `${kind}_${index + 1}`)),
);

// Pixels in one megapixel, the longest side a picture may have, and the shortest span kept.
const MEGAPIXEL = 1024 * 1024;
const MAX_CANVAS_SIDE = 30000;
export const MIN_SPAN = 0.01;

/**
 * A label without the folder tag it ends in.
 *
 * @param {string} label - A menu label, as `cast/alice.png [input]`.
 * @returns {string} The relative path.
 */
export function pathOf(label) {
  return String(label ?? "").trim().replace(/\s\[[^\]]*\]$/, "");
}

/**
 * The file name a label names, without its folders.
 *
 * @param {string} label - A menu label.
 * @returns {string} The name.
 */
export function nameOf(label) {
  const path = pathOf(label);
  return path.split(/[\\/]/).pop() || path;
}

/**
 * The kind a file is read as, from its extension, as `kind_of` reads it.
 *
 * @param {string} label - A menu label or a file name.
 * @returns {string|null} `image`, `video` or `audio`, or null.
 */
export function kindOf(label) {
  const path = pathOf(label);
  const dot = path.lastIndexOf(".");
  const suffix = dot < 0 ? "" : path.slice(dot).toLowerCase();
  for (const kind of KINDS) {
    if (EXTENSIONS[kind].includes(suffix)) return kind;
  }
  return null;
}

/**
 * The cards a `references` value holds, each numbered within its kind. Unreadable text and
 * unreadable entries yield what could be read; nothing is corrected.
 *
 * @param {string} text - The widget's JSON.
 * @returns {{cards: Array<{file: string, start: number, end: (number|null), kind: string,
 *   slot: number}>, readable: boolean}} The cards, and whether the whole text was read.
 */
export function readCards(text) {
  const raw = String(text ?? "").trim();
  if (!raw) return { cards: [], readable: true };
  let entries;
  try {
    entries = JSON.parse(raw);
  } catch {
    return { cards: [], readable: false };
  }
  if (!Array.isArray(entries)) return { cards: [], readable: false };
  const counts = { image: 0, video: 0, audio: 0 };
  const cards = [];
  let readable = true;
  for (const entry of entries) {
    const file = typeof entry?.file === "string" ? entry.file.trim() : "";
    const kind = kindOf(file);
    if (!file || !kind) {
      readable = false;
      continue;
    }
    counts[kind] += 1;
    const start = Number.isFinite(entry.start) && entry.start >= 0 ? entry.start : 0;
    const end = Number.isFinite(entry.end) && entry.end >= 0 ? entry.end : null;
    cards.push({ file, kind, slot: counts[kind], start: kind === "image" ? 0 : start, end: kind === "image" ? null : end });
  }
  return { cards, readable };
}

/**
 * The JSON a list of cards is written as: the file, and a span for a clip or sound.
 *
 * @param {Array<{file: string, start?: number, end?: (number|null), kind?: string}>} cards - The cards.
 * @returns {string} The widget value, empty for no cards.
 */
export function writeCards(cards) {
  if (!cards.length) return "";
  const rounded = (value) => Math.round(value * 1000) / 1000;
  return JSON.stringify(cards.map((card) => {
    const entry = { file: card.file };
    if ((card.kind ?? kindOf(card.file)) !== "image") {
      if (card.start > 0) entry.start = rounded(card.start);
      if (Number.isFinite(card.end)) entry.end = rounded(card.end);
    }
    return entry;
  }));
}

/**
 * Width:height of an aspect entry, as `parse_ratio` reads it.
 *
 * @param {string} text - `16:9`, `1.85:1`.
 * @returns {number} Width over height, 1 for anything unreadable.
 */
function shapeOf(text) {
  const parts = String(text ?? "").split(":").map(Number);
  if (parts.length !== 2 || !(parts[0] > 0) || !(parts[1] > 0)) return 1;
  return parts[0] / parts[1];
}

/**
 * The size one picture or clip is brought to, as `target_size` works it out.
 *
 * @param {number} width - The file's width.
 * @param {number} height - The file's height.
 * @param {{megapixels: number, aspect: string, resizeMode: string, scaleUp: boolean,
 *   multipleOf: number}} settings - The size rule from the node's widgets.
 * @returns {[number, number]} Width and height.
 */
export function targetSize(width, height, settings) {
  const wide = Math.max(1, Math.trunc(width));
  const high = Math.max(1, Math.trunc(height));
  const shape = settings.aspect === "source" ? wide / high : shapeOf(settings.aspect);
  let area;
  if (settings.resizeMode === "fill and crop") {
    area = Math.min(wide, high * shape) * Math.min(high, wide / shape);
  } else if (settings.resizeMode === "fit and pad") {
    area = Math.max(wide, high * shape) * Math.max(high, wide / shape);
  } else {
    area = wide * high;
  }
  if (settings.megapixels > 0) {
    const limit = settings.megapixels * MEGAPIXEL;
    area = settings.scaleUp ? limit : Math.min(area, limit);
  }
  const step = Math.max(1, Math.trunc(settings.multipleOf));
  const snap = (value) => Math.max(step, Math.min(roundHalfEven(value / step) * step, Math.floor(MAX_CANVAS_SIDE / step) * step));
  const across = Math.sqrt(area * shape);
  return [snap(across), snap(across / shape)];
}

/**
 * The span a card keeps inside a file, as `_span` holds it.
 *
 * @param {number} start - Seconds the card starts at.
 * @param {number|null} end - Seconds it ends at, null for the end of the file.
 * @param {number} length - The file's length in seconds.
 * @returns {[number, number]} Start and end.
 */
export function spanOf(start, end, length) {
  if (!(length > 0)) return [start, end ?? start];
  const first = Math.min(Math.max(0, start), Math.max(0, length - MIN_SPAN));
  const last = end === null || end === undefined ? length : Math.min(Math.max(first + MIN_SPAN, end), length);
  return [first, last];
}
