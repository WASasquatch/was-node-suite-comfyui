/**
 * The text of a Procedural Timeline, read and written a line at a time.
 *
 * The same lines `modules/procedural/timeline.py` reads. A line nothing here can read is kept as it
 * was typed. No DOM.
 */

/** Looks and curves one timeline holds. */
export const LOOKS = 8;
export const KNOBS = 4;

/** Ways a look meets what is under it. */
export const BLENDS = ["normal", "add", "multiply", "screen", "overlay", "lighten", "darken", "difference"];

/** Ways a curve travels to its next point. */
export const EASES = ["straight", "smooth", "hold"];

const NAME = /^(look|knob)\s+(\d+)\s*=\s*(.*)$/i;
const ENTRY = /^(look|knob)\s+(\d+)\s*:\s*(.*)$/i;
const SPAN = /^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)(?:\s+(.*))?$/;
const KEY = /^(\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)(?:\s+(\w+))?$/;

/**
 * A number as the timeline writes it.
 *
 * @param {number} value - The number.
 * @returns {string} At most three decimals, with no trailing zeros.
 */
export function written(value) {
  return String(Math.round(value * 1000) / 1000);
}

/**
 * Read a clip's line.
 *
 * @param {number} look - Its lane.
 * @param {string} text - What follows the colon.
 * @returns {object|null} The clip, or null where it cannot be read.
 */
function readClip(look, text) {
  const found = SPAN.exec(text.trim());
  if (!found) return null;
  const [start, end] = [Number(found[1]), Number(found[2])].sort((a, b) => a - b);
  const clip = { kind: "clip", look, start, end, come: 0, go: 0, amount: 1, blend: "normal" };
  const words = (found[3] ?? "").split(/\s+/).filter(Boolean);
  if (words.length % 2) return null;
  for (let index = 0; index < words.length; index += 2) {
    const [name, value] = [words[index], words[index + 1]];
    const number = Number(value);
    if (name === "blend" && BLENDS.includes(value)) clip.blend = value;
    else if (name === "in" && number >= 0) clip.come = number;
    else if (name === "out" && number >= 0) clip.go = number;
    else if (name === "amount" && number >= 0) clip.amount = number;
    else return null;
  }
  return clip;
}

/**
 * Read a curve's line.
 *
 * @param {number} knob - Its number.
 * @param {string} text - What follows the colon.
 * @returns {object|null} The curve, or null where it cannot be read.
 */
function readCurve(knob, text) {
  const keys = [];
  for (const part of text.split(",")) {
    if (!part.trim()) continue;
    const found = KEY.exec(part.trim());
    if (!found) return null;
    keys.push({ at: Number(found[1]), value: Number(found[2]), ease: EASES.includes(found[3]) ? found[3] : "straight" });
  }
  keys.sort((a, b) => a.at - b.at);
  return { kind: "curve", knob, keys };
}

/**
 * Read a timeline.
 *
 * @param {string} text - The widget's text.
 * @returns {object[]} One entry a line: a `clip`, a `curve`, a `name`, or `raw` with its `text`.
 */
export function readTimeline(text) {
  return String(text ?? "").split("\n").map((line) => {
    const raw = { kind: "raw", text: line, bad: Boolean(line.trim()) && !line.trim().startsWith("#") };
    const named = NAME.exec(line.trim());
    const entry = named ? null : ENTRY.exec(line.trim());
    const found = named ?? entry;
    if (!found) return raw;
    const type = found[1].toLowerCase();
    const number = Number(found[2]);
    if (number < 1 || number > (type === "look" ? LOOKS : KNOBS)) return raw;
    if (named) return { kind: "name", type, number, name: named[3].trim() };
    return (type === "look" ? readClip(number, entry[3]) : readCurve(number, entry[3])) ?? raw;
  });
}

/**
 * Write one entry.
 *
 * @param {object} entry - The entry.
 * @returns {string} Its line.
 */
function writeEntry(entry) {
  if (entry.kind === "raw") return entry.text;
  if (entry.kind === "name") return `${entry.type} ${entry.number} = ${entry.name}`;
  if (entry.kind === "curve") {
    const keys = [...entry.keys].sort((a, b) => a.at - b.at);
    return `knob ${entry.knob}: ${keys.map((key) => `${written(key.at)}=${written(key.value)}`
      + (key.ease === "straight" ? "" : ` ${key.ease}`)).join(", ")}`;
  }
  return `look ${entry.look}: ${written(entry.start)}-${written(entry.end)}`
    + (entry.come > 0 ? ` in ${written(entry.come)}` : "") + (entry.go > 0 ? ` out ${written(entry.go)}` : "")
    + (entry.amount !== 1 ? ` amount ${written(entry.amount)}` : "")
    + (entry.blend !== "normal" ? ` blend ${entry.blend}` : "");
}

/**
 * Write a timeline.
 *
 * @param {object[]} entries - What `readTimeline` answers, changed or not.
 * @returns {string} The text.
 */
export function writeTimeline(entries) {
  return entries.map(writeEntry).join("\n");
}

/**
 * A curve's value at a moment.
 *
 * @param {object[]} keys - Its points, in order.
 * @param {number} at - Seconds.
 * @returns {number} The value, flat before the first point and after the last.
 */
export function curveAt(keys, at) {
  if (!keys.length) return 0;
  if (at <= keys[0].at) return keys[0].value;
  for (let index = 0; index + 1 < keys.length; index += 1) {
    const [low, high] = [keys[index], keys[index + 1]];
    if (at < high.at) {
      let share = (at - low.at) / Math.max(1e-9, high.at - low.at);
      if (low.ease === "hold") share = 0;
      else if (low.ease === "smooth") share = share * share * (3 - 2 * share);
      return low.value + (high.value - low.value) * share;
    }
  }
  return keys[keys.length - 1].value;
}
