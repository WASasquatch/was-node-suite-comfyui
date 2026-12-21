/**
 * Conditioning stem prompts as blocks: reading a prompt into stems, saved text, blends and typed
 * text, and writing blocks back as the prompt a stem builder holds.
 */

import { CURVES, MAX_BOOST, MAX_SHARP, MAX_WEIGHT, cleanPoints } from "./stem_emphasis.mjs";
import { themeVar } from "./theme.mjs";

const LOG_NAME = "WASNodeSuite.ConditioningStems";
// The node whose stem menu lists the library.
const LIBRARY_NODE = "WASLoadConditioningStem";
const NO_STEMS = "No Conditioning Stems";

// A stem named, or text saved as one, inside the prompt. Matches the node's own reading.
const MARK = new RegExp(
  String.raw`<save:\s*(?<save>[^<>\r\n]{1,4000}?)\s*(?::\s*(?<save_weight>\d+(?:\.\d+)?)\s*(?::\s*(?<save_boost>\d+(?:\.\d+)?)\s*)?(?::\s*(?<save_curve>[a-z]+)\s*)?)?(?<save_extras>(?::\s*[a-z]+\s*=\s*\d[\d.,/ ]{0,400})*)>(?<body>[\s\S]*?)<\/save>`
  + "|" + String.raw`<stem:\s*(?<stem>[^<>:\r\n]{1,300}?)\s*(?::\s*(?<weight>\d+(?:\.\d+)?)\s*(?::\s*(?<boost>\d+(?:\.\d+)?)\s*)?(?::\s*(?<curve>[a-z]+)\s*)?)?(?<extras>(?::\s*[a-z]+\s*=\s*\d[\d.,/ ]{0,400})*)>`
  + "|" + String.raw`<blend:\s*(?<first>[^<>:|\r\n]{1,300}?)\s*\|\s*(?<second>[^<>:|\r\n]{1,300}?)\s*(?::\s*(?<bias>\d+(?:\.\d+)?))?\s*>`,
  "gi");

// The kind a stem's top folder names, and the colour each kind's block carries.
const KINDS = ["subject", "scene", "look", "motion", "sound", "music", "other"];
export const KIND_COLOURS = {
  subject: "#e0795a",
  scene: "#5aa6e0",
  look: "#b07be0",
  motion: "#e0b45a",
  sound: "#5ac79a",
  music: "#e05a9c",
  other: themeVar("fgMuted"),
  text: themeVar("fg"),
};

/**
 * The kind the first folder naming one gives, as `minimax-h3-video/sound/rain` is a sound.
 *
 * @param {string} key - The stem's key.
 * @returns {string} One of `KINDS`.
 */
export function kindOf(key) {
  const folders = String(key).split("/").slice(0, -1);
  for (const folder of folders) {
    const named = folder.trim().toLowerCase().replace(/s$/, "");
    if (KINDS.includes(named)) return named;
  }
  return "other";
}

/**
 * A prompt as blocks, in order.
 *
 * @param {string} prompt - The widget's text.
 * @returns {{type: string, key: string, text: string, weight?: number, boost?: number, curve?: string,
 *   files?: string[]}[]} `stem`, `save`, `blend` and `text` blocks; a stem or save carries its weight,
 *   boost and curve, a blend its bias, and a save the labels of its reference files.
 */
export function parse(prompt) {
  const text = String(prompt ?? "");
  const blocks = [];
  let at = 0;
  const emphasis = (weight, boost, curve, extra) => {
    const named = Object.fromEntries(String(extra ?? "").split(":").filter((part) => part.includes("="))
      .map((part) => part.split("=").map((bit) => bit.trim().toLowerCase())));
    return {
      weight: weight ? Math.min(MAX_WEIGHT, Number(weight)) : 1,
      boost: boost ? Math.min(MAX_BOOST, Number(boost)) : 1,
      curve: !named.points && curve && curve.toLowerCase() !== "constant" ? curve.toLowerCase() : "",
      points: cleanPoints(named.points),
      sharp: named.sharp ? Math.max(1, Math.min(MAX_SHARP, Number(named.sharp))) : 1,
      taper: named.taper ? Math.max(0, Math.min(1, Number(named.taper))) : 0,
      start: named.from ? Math.max(0, Math.min(1, Number(named.from))) : 0,
      end: named.to ? Math.max(0, Math.min(1, Number(named.to))) : 1,
    };
  };
  MARK.lastIndex = 0;
  for (let match = MARK.exec(text); match; match = MARK.exec(text)) {
    const g = match.groups;
    const before = text.slice(at, match.index).trim();
    if (before) blocks.push({ type: "text", key: "", text: before });
    if (g.save !== undefined) {
      const [key, ...files] = g.save.split("|").map((part) => part.trim());
      if (key) {
        blocks.push({ type: "save", key, text: g.body.trim(), files: files.filter(Boolean),
          ...emphasis(g.save_weight, g.save_boost, g.save_curve, g.save_extras) });
      } else if (g.body.trim()) blocks.push({ type: "text", key: "", text: g.body.trim() });
    } else if (g.first !== undefined) {
      blocks.push({
        type: "blend", key: g.first.trim(), second: g.second.trim(), text: "",
        weight: g.bias ? Math.min(1, Number(g.bias)) : 0.5,
      });
    } else blocks.push({ type: "stem", key: g.stem.trim(), text: "", ...emphasis(g.weight, g.boost, g.curve, g.extras) });
    at = match.index + match[0].length;
  }
  const rest = text.slice(at).trim();
  if (rest) blocks.push({ type: "text", key: "", text: rest });
  return blocks;
}

/**
 * A block's weight, boost and curve as the end of its tag, empty when all are left at their defaults.
 *
 * @param {{weight?: number, boost?: number, curve?: string, points?: string, sharp?: number, taper?: number}} block -
 *   The block.
 * @returns {string} Such as `:8:2:rise:sharp=2`.
 */
function emphasisTag(block) {
  const weight = Number.isFinite(Number(block.weight)) ? Number(block.weight) : 1;
  const boost = Number.isFinite(Number(block.boost)) ? Number(block.boost) : 1;
  const curve = CURVES.includes(block.curve) && block.curve !== "constant" ? block.curve : "";
  const sharp = Number.isFinite(Number(block.sharp)) ? Number(block.sharp) : 1;
  const taper = Number.isFinite(Number(block.taper)) ? Number(block.taper) : 0;
  const start = Number.isFinite(Number(block.start)) ? Number(block.start) : 0;
  const end = Number.isFinite(Number(block.end)) ? Number(block.end) : 1;
  const points = cleanPoints(block.points);
  const windowed = !points && curve && curve !== "keys" && (start !== 0 || end !== 1);
  const named = (points ? `:points=${points}` : "") + (sharp !== 1 ? `:sharp=${sharp}` : "")
    + (taper ? `:taper=${taper}` : "")
    + (windowed && start !== 0 ? `:from=${start}` : "") + (windowed && end !== 1 ? `:to=${end}` : "");
  if (weight === 1 && boost === 1 && !curve && !named) return "";
  return `:${weight}` + (boost !== 1 ? `:${boost}` : "") + (curve && !points ? `:${curve}` : "") + named;
}

/**
 * Blocks as the prompt text the node reads.
 *
 * @param {{type: string, key: string, text: string}[]} blocks - The blocks, in order.
 * @returns {string} The prompt.
 */
export function compose(blocks) {
  return blocks.map((block) => {
    if (block.type === "stem") return `<stem:${block.key}${emphasisTag(block)}>`;
    if (block.type === "blend") {
      const bias = Number(block.weight);
      return `<blend:${block.key}|${block.second}:${Number.isFinite(bias) ? Math.max(0, Math.min(1, bias)) : 0.5}>`;
    }
    if (block.type === "save") {
      const files = (block.files ?? []).map((label) => String(label).replace(/[<>|\r\n]/g, "").trim()).filter(Boolean);
      return `<save:${[block.key, ...files].join("|")}${emphasisTag(block)}>${block.text}</save>`;
    }
    return block.text;
  }).filter((part) => part.trim()).join("\n\n");
}

/**
 * The stems the library holds, read from the Load Conditioning Stem menu.
 *
 * @returns {string[]} Their keys.
 */
export function library() {
  try {
    const spec = window.LiteGraph?.registered_node_types?.[LIBRARY_NODE]?.nodeData?.input?.required?.stem;
    const options = Array.isArray(spec?.[0]) ? spec[0] : spec?.[1]?.options;
    return (Array.isArray(options) ? options : []).map(String).filter((key) => key && key !== NO_STEMS);
  } catch (error) {
    console.error(`[${LOG_NAME}] Failed to read the stem library:`, error);
    return [];
  }
}
