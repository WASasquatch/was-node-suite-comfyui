/**
 * The LoRA info window: a row's LoRA file, strength curve and block weights, on three tabs.
 *
 * A curve is `x,y;...` points on the 0 to 255 scale, x sampling progress, y share of row
 * strength, empty for full strength.
 */

import { api } from "../../../scripts/api.js";
import { app } from "../../../scripts/app.js";
import {
  BLOCK_PRESETS,
  MAX_WEIGHT,
  NEUTRAL,
  blockKey,
  createBlockBars,
  formatBlockText,
  parseBlockText,
  presetWeights,
  readBlockList,
  roundWeight,
} from "./block_weights.mjs";
import { CARD_LOOK, CHIP_TONES, cardChip, cardRule } from "./card.mjs";
import { createCurveEditor, curveSamples, parseCurvePoints } from "./curve_editor.mjs";
import { createFloatingWindow } from "./floating_window.mjs";
import { withGraphChange } from "./region.mjs";
import { readableBytes } from "./report_panel.mjs";
import { fetchWithin, timedOut } from "./request.mjs";
import { rowName } from "./row_headers.mjs";
import { themeVar } from "./theme.mjs";
import { graphLoading } from "./widget.mjs";
import { MONO, SANS, tabStrip } from "./window_kit.mjs";

const LOG_NAME = "WASNodeSuite.LoraInfo";

// Where the window's place and size are remembered.
const WINDOW_KEY = "was.lora_info.window";

// The route answering what a LoRA file holds, by its name in the LoRA list.
const INFO_ROUTE = "/was/lora/info";

// What a row's file widget holds when the row carries no LoRA.
const EMPTY = "None";

// The node widget naming what sampling progress is counted in.
const AXIS_WIDGET = "curve_axis";

// The scale control points are stored on.
const MAX_LEVEL = 255;

// Full strength from the first step to the last, which is written as an empty string.
const FULL = [[0, MAX_LEVEL], [MAX_LEVEL, MAX_LEVEL]];

// The curves offered in one press, in the order they are drawn.
const PRESETS = [
  { label: "Flat", text: "" },
  { label: "Fade out", text: "0,255;255,0" },
  { label: "Fade in", text: "0,0;255,255" },
  { label: "Ease out", text: "0,255;64,235;191,20;255,0" },
  { label: "Ease in", text: "0,0;64,20;191,235;255,255" },
  { label: "Early only", text: "0,255;102,255;153,0;255,0" },
  { label: "Late only", text: "0,0;102,0;153,255;255,255" },
  { label: "Bell", text: "0,0;128,255;255,0" },
];

// Narrower than this, the preset bar draws its glyphs without their words.
const PRESET_WORDS_WIDTH = 600;

// How often an open window reads its row again, in milliseconds.
const WATCH_MS = 400;

// The most metadata rows drawn, and the most characters of one value.
const MAX_METADATA_ROWS = 400;
const MAX_VALUE_CHARS = 4000;

// The most trigger words drawn.
const MAX_TRIGGERS = 200;

// Width of the curve mark drawn on a row header, and of the block mark beside it, in canvas units.
const MARK_WIDTH = 40;
const BLOCK_MARK_WIDTH = 14;
const MARK_GAP = 3;

// Colour of the mark's line on a header with no colour of its own.
const MARK_LINE = "rgba(210, 230, 255, 0.95)";

// Heights of the bars on the block mark, as shares of its height.
const BLOCK_MARK_BARS = [0.45, 0.9, 0.6];

const SVG_NS = "http://www.w3.org/2000/svg";

// The tabs, in the order they are drawn.
const TABS = [["overview", "Overview"], ["curve", "Curve"], ["blocks", "Blocks"]];

// Height of a group's bar graph, in CSS pixels, and the least it keeps when it is the only one.
const BARS_HEIGHT = 120;
const BARS_FLOOR = 96;

// The routes answering a cached Civitai lookup, a new one, and one of its preview pictures.
const CIVITAI_ROUTE = "/was/lora/civitai";
const CIVITAI_IMAGE_ROUTE = "/was/lora/civitai_image";

// How long a lookup may take, hashing included, in milliseconds.
const LOOKUP_TIMEOUT = 180000;

// What a Civitai page address starts with, and the site's origin.
const CIVITAI_PAGE = "https://civitai.com/models/";
const CIVITAI_ORIGIN = "https://civitai.com";

// The most preview pictures drawn, the most characters of a description, and the most Civitai
// trigger words read.
const MAX_PREVIEWS = 4;
const MAX_DESCRIPTION = 8000;
const MAX_CIVITAI_WORDS = 100;

// The most characters of a model page's description, and the most tags and versions read.
const MAX_MODEL_DESCRIPTION = 6000;
const MAX_TAGS = 40;
const MAX_VERSIONS = 20;

// The longest text read from one Civitai field.
const MAX_FIELD = 300;

// How long the pointer rests on a preview before its clip plays, in milliseconds.
const HOVER_PLAY_MS = 220;

// Height of a preview thumbnail, and the most the larger view takes, in CSS pixels.
const PREVIEW_HEIGHT = 110;
const VIEW_HEIGHT = 420;

// The note under the block bars.
const BLOCKS_NOTE = "Block weights multiply this row's strength on each block, together with its curve.";

// Open windows, by node.
const WINDOWS = new Map();

// Curves and block weights switched off this session, by node and row.
const PARKED = new Map();
const PARKED_BLOCKS = new Map();

/**
 * A number with at most two decimals and no trailing zeros.
 *
 * @param {number} value - The number.
 * @returns {string} As `0.5` or `1`.
 */
function short(value) {
  return String(Number(Number(value).toFixed(2)));
}

/**
 * Sampling progress as a percentage.
 *
 * @param {number} level - Progress on the 0 to 255 scale.
 * @returns {string} As `40%`.
 */
function progressText(level) {
  return `${Math.round((Number(level) / MAX_LEVEL) * 100)}%`;
}

/**
 * A share of the row's strength as a multiplier.
 *
 * @param {number} level - The share on the 0 to 255 scale.
 * @returns {string} As `0.75x`.
 */
function strengthText(level) {
  return `${short(Number(level) / MAX_LEVEL)}x`;
}

/**
 * The key a node's windows and switched off curves are kept under.
 *
 * @param {object} node - The node.
 * @returns {string} The workflow and the node id.
 */
function nodeKey(node) {
  return `${node?.graph?.rootGraph?.id ?? app?.rootGraph?.id ?? ""}:${node?.id}`;
}

/**
 * One of a node's widgets by name.
 *
 * @param {object} node - The node to look on.
 * @param {string} name - The widget's name.
 * @returns {object|null} The widget, or null.
 */
function widgetOf(node, name) {
  return (node?.widgets ?? []).find((found) => found?.name === name) ?? null;
}

/**
 * The widget holding one row's curve.
 *
 * @param {number} row - The row number, from one.
 * @returns {string} As `lora_2_curve`.
 */
function curveName(row) {
  return `lora_${row}_curve`;
}

/**
 * Whether a node carries curve widgets at all.
 *
 * @param {object} node - The node.
 * @returns {boolean} True where row 1 has a curve widget.
 */
export function hasCurves(node) {
  return widgetOf(node, curveName(1)) !== null;
}

/**
 * The widget holding one row's block weights.
 *
 * @param {number} row - The row number, from one.
 * @returns {string} As `lora_2_blocks`.
 */
function blocksName(row) {
  return `lora_${row}_blocks`;
}

/**
 * Whether a node carries block weight widgets at all.
 *
 * @param {object} node - The node.
 * @returns {boolean} True where row 1 has a blocks widget.
 */
export function hasBlockWeights(node) {
  return widgetOf(node, blocksName(1)) !== null;
}

/**
 * A LoRA file's name without its folder or extension.
 *
 * @param {string} file - The file as the list names it.
 * @returns {string} As `turbo_8step`.
 */
function stem(file) {
  const base = String(file ?? "").split(/[\\/]/).pop();
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(0, dot) : base;
}

/**
 * The curve a row had when it was switched off this session.
 *
 * @param {object} node - The node.
 * @param {number} row - The row number, from one.
 * @returns {string} The curve text, or an empty string.
 */
export function parkedCurve(node, row) {
  return PARKED.get(`${nodeKey(node)}:${row}`) ?? "";
}

/**
 * Keep a row's switched off curve for this session, or forget it.
 *
 * @param {object} node - The node.
 * @param {number} row - The row number, from one.
 * @param {string} text - The curve text, or an empty string to forget.
 * @returns {void}
 */
export function setParkedCurve(node, row, text) {
  const key = `${nodeKey(node)}:${row}`;
  if (text) PARKED.set(key, String(text));
  else PARKED.delete(key);
}

/**
 * The block weights a row had when they were switched off this session.
 *
 * @param {object} node - The node.
 * @param {number} row - The row number, from one.
 * @returns {string} The block text, or an empty string.
 */
export function parkedBlocks(node, row) {
  return PARKED_BLOCKS.get(`${nodeKey(node)}:${row}`) ?? "";
}

/**
 * Keep a row's switched off block weights for this session, or forget them.
 *
 * @param {object} node - The node.
 * @param {number} row - The row number, from one.
 * @param {string} text - The block text, or an empty string to forget.
 * @returns {void}
 */
export function setParkedBlocks(node, row, text) {
  const key = `${nodeKey(node)}:${row}`;
  if (text) PARKED_BLOCKS.set(key, String(text));
  else PARKED_BLOCKS.delete(key);
}

/**
 * Draw the plate a header mark sits on: a dark fill and a thin frame.
 *
 * @param {CanvasRenderingContext2D} ctx - The header's context.
 * @param {number} x - Left edge.
 * @param {number} y - Top edge.
 * @param {number} width - Width.
 * @param {number} height - Height.
 * @param {object|null} tint - The header's colours, or null.
 * @returns {void}
 */
function markPlate(ctx, x, y, width, height, tint) {
  ctx.fillStyle = "rgba(0, 0, 0, 0.32)";
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") ctx.roundRect(x, y, width, height, 3);
  else ctx.rect(x, y, width, height);
  ctx.fill();
  ctx.strokeStyle = tint?.text ?? MARK_LINE;
  ctx.globalAlpha = 0.45;
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.globalAlpha = 1;
}

/**
 * A row's strength curve drawn small on its header, and a block mark beside it while the row
 * has block weights, each opening its tab.
 *
 * @param {object} node - The node the header is on.
 * @param {number} row - The row number, from one.
 * @returns {object|null} A header mark on every row holding a LoRA: its curve, or a faint flat
 *   line where it has none. Null for an empty row.
 */
export function curveMark(node, row) {
  const text = String(widgetOf(node, curveName(row))?.value ?? "");
  const blocks = String(widgetOf(node, blocksName(row))?.value ?? "").trim() !== "";
  const file = String(widgetOf(node, `lora_${row}`)?.value ?? "None");
  const set = text.trim() !== "";
  if (!set && !blocks && (!file || file === "None")) return null;
  const extra = blocks ? BLOCK_MARK_WIDTH + MARK_GAP : 0;
  return {
    key: `${set ? "curve" : "flat"}:${blocks ? "blocks" : ""}:${text}`,
    width: MARK_WIDTH + extra,
    draw(ctx, x, y, full, height, tint) {
      if (!(full > 4 + extra) || !(height > 4)) return;
      const width = full - extra;
      if (blocks) {
        // The block mark: three small bars on a plate of its own at the right end.
        const left = x + width + MARK_GAP;
        markPlate(ctx, left, y, BLOCK_MARK_WIDTH, height, tint);
        ctx.fillStyle = tint?.text ?? MARK_LINE;
        ctx.globalAlpha = 0.9;
        const pitch = (BLOCK_MARK_WIDTH - 4) / BLOCK_MARK_BARS.length;
        BLOCK_MARK_BARS.forEach((share, index) => {
          const tall = Math.max(1, (height - 4) * share);
          ctx.fillRect(left + 2 + index * pitch + 0.5, y + height - 2 - tall, Math.max(1, pitch - 1), tall);
        });
        ctx.globalAlpha = 1;
      }
      markPlate(ctx, x, y, width, height, tint);
      if (!set) {
        // A row with no curve names what the mark opens.
        ctx.globalAlpha = 0.85;
        ctx.fillStyle = tint?.text ?? MARK_LINE;
        ctx.font = `${Math.max(8, Math.round(height * 0.62))}px sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("curve", x + width / 2, y + height / 2 + 0.5);
        ctx.globalAlpha = 1;
        return;
      }
      const values = curveSamples(parseCurvePoints(text, FULL), Math.max(2, Math.round(width - 4)));
      ctx.globalAlpha = 1;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      values.forEach((value, index) => {
        const px = x + 2 + (index / (values.length - 1)) * (width - 4);
        const py = y + height - 2 - (Math.min(MAX_LEVEL, Math.max(0, value)) / MAX_LEVEL) * (height - 4);
        if (index === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    },
    onClick: (host, event, fromRight) => {
      const onBlocks = blocks && Number.isFinite(fromRight) && fromRight <= BLOCK_MARK_WIDTH + MARK_GAP + 4;
      openLoraWindow(host, row, onBlocks ? "blocks" : "curve");
    },
  };
}

/**
 * A small drawing of a curve, in the text colour.
 *
 * @param {string} text - The curve text, or an empty string for full strength throughout.
 * @param {number} width - Pixels across.
 * @param {number} height - Pixels down.
 * @returns {SVGElement} The drawing.
 */
function curveGlyph(text, width, height) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("width", String(width));
  svg.setAttribute("height", String(height));
  svg.setAttribute("aria-hidden", "true");
  svg.style.cssText = "flex:none;display:block;overflow:visible";
  const values = curveSamples(parseCurvePoints(text, FULL), width);
  const line = values.map((value, index) => {
    const px = (index / (values.length - 1)) * width;
    const py = height - 1 - (value / MAX_LEVEL) * (height - 2);
    return `${index ? "L" : "M"}${px.toFixed(1)},${py.toFixed(1)}`;
  }).join("");
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", line);
  path.setAttribute("fill", "none");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "1.5");
  path.setAttribute("stroke-linejoin", "round");
  svg.appendChild(path);
  return svg;
}

/**
 * A small drawing of a block preset as bars, in the text colour.
 *
 * @param {object} preset - An entry of `BLOCK_PRESETS`.
 * @param {number} width - Pixels across.
 * @param {number} height - Pixels down.
 * @returns {SVGElement} The drawing.
 */
function presetGlyph(preset, width, height) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("width", String(width));
  svg.setAttribute("height", String(height));
  svg.setAttribute("aria-hidden", "true");
  svg.style.cssText = "flex:none;display:block;overflow:visible";
  const weights = presetWeights(preset, 6);
  const pitch = width / weights.length;
  weights.forEach((weight, index) => {
    const tall = Math.max(1, (weight / NEUTRAL) * (height - 1));
    const bar = document.createElementNS(SVG_NS, "rect");
    bar.setAttribute("x", (index * pitch + 0.5).toFixed(1));
    bar.setAttribute("y", (height - tall).toFixed(1));
    bar.setAttribute("width", Math.max(1, pitch - 1).toFixed(1));
    bar.setAttribute("height", tall.toFixed(1));
    bar.setAttribute("fill", "currentColor");
    bar.setAttribute("opacity", weight > 0 ? "0.95" : "0.3");
    svg.appendChild(bar);
  });
  return svg;
}

/**
 * The tab a request names, or the overview.
 *
 * @param {string} id - A tab id.
 * @returns {string} `overview`, `curve` or `blocks`.
 */
function tabOf(id) {
  return TABS.some(([known]) => known === id) ? id : "overview";
}

/**
 * An element with a style and a text.
 *
 * @param {string} tag - The tag.
 * @param {string} [css] - Its inline style.
 * @param {string} [text] - Its text.
 * @returns {HTMLElement} The element.
 */
function make(tag, css = "", text = "") {
  const element = document.createElement(tag);
  if (css) element.style.cssText = css;
  if (text) element.textContent = text;
  return element;
}

/**
 * A sub-card with a small capitals title over its rule.
 *
 * @param {string} title - The title.
 * @param {HTMLElement} [aside] - Something drawn at the right of the title.
 * @returns {{element: HTMLElement, body: HTMLElement}} The card and the element its content
 *   goes in.
 */
function section(title, aside) {
  const element = make("div", "display:flex;flex-direction:column;gap:6px;padding:9px 10px;min-width:0;"
    + `border-radius:8px;background:${CARD_LOOK.surface};border:1px solid ${CARD_LOOK.edge};`
    + `box-shadow:${CARD_LOOK.shine}`);
  const head = make("div", "display:flex;align-items:center;gap:8px;min-width:0");
  head.append(make("span", `flex:1 1 auto;min-width:0;font:650 10.5px ${SANS};letter-spacing:0.06em;`
    + `text-transform:uppercase;color:${CARD_LOOK.title}`, title));
  if (aside) head.append(aside);
  const body = make("div", "display:flex;flex-direction:column;gap:6px;min-width:0");
  element.append(head, cardRule(), body);
  return { element, body };
}

/**
 * One segment of a joined toolbar group.
 *
 * @param {object} options - Settings.
 * @param {string} options.label - The word on it.
 * @param {string} options.hint - What its hover says.
 * @param {() => void} options.onPress - Called when it is pressed.
 * @param {Node} [options.glyph] - A drawing before the word.
 * @returns {HTMLButtonElement} The segment.
 */
function segment({ label, hint, onPress, glyph }) {
  const button = make("button", "flex:1 1 0;min-width:0;display:flex;align-items:center;justify-content:center;"
    + "gap:5px;height:26px;padding:0 8px;border:none;margin:0;cursor:pointer;background:transparent;"
    + `color:${CARD_LOOK.text};font:600 11px/1 ${SANS};white-space:nowrap`);
  button.type = "button";
  button.title = hint;
  if (glyph) button.append(glyph);
  const word = make("span", "min-width:0;overflow:hidden;text-overflow:ellipsis", label);
  button.append(word);
  button.word = word;
  button.onmouseenter = () => {
    if (!button.on && !button.disabled) button.style.background = `color-mix(in srgb, ${CARD_LOOK.text} 7%, transparent)`;
  };
  button.onmouseleave = () => {
    if (!button.on) button.style.background = "transparent";
  };
  button.addEventListener("click", (event) => {
    event.stopPropagation();
    if (!button.disabled) onPress();
  });
  return button;
}

/**
 * Draw a segment as chosen or not, and as usable or not.
 *
 * @param {HTMLButtonElement} button - The segment.
 * @param {boolean} on - Whether it is chosen.
 * @param {boolean} [disabled] - Whether it is greyed out.
 * @returns {void}
 */
function setSegment(button, on, disabled = false) {
  button.on = on;
  button.disabled = disabled;
  button.style.background = on ? CHIP_TONES.accent.background : "transparent";
  button.style.color = on ? CHIP_TONES.accent.color : CARD_LOOK.text;
  button.style.opacity = disabled ? "0.45" : "1";
  button.style.cursor = disabled ? "default" : "pointer";
}

/**
 * Segments joined into one inset bar with hairlines between them.
 *
 * @param {HTMLElement[]} segments - The segments.
 * @param {number} grow - The group's share of the row's width.
 * @returns {HTMLElement} The group.
 */
function group(segments, grow) {
  const element = make("div", `flex:${grow} 1 0;min-width:0;display:flex;align-items:stretch;border-radius:6px;`
    + `overflow:hidden;background:${CARD_LOOK.inset};border:1px solid ${CARD_LOOK.edge};box-shadow:${CARD_LOOK.shine}`);
  segments.forEach((one, index) => {
    if (index) element.append(make("span", `flex:none;width:1px;background:${CARD_LOOK.edge}`));
    element.append(one);
  });
  return element;
}

/**
 * The node a window was opened on, or the one standing in its place after the graph reloaded.
 *
 * @param {object} entry - The window's record.
 * @returns {object|null} The node, or null when it is not in the graph on screen.
 */
function liveNode(entry) {
  if ((app?.rootGraph?.id ?? "") !== entry.graphId) return null;
  // Looks in the node's own graph first, then in the graph on screen.
  for (const graph of [entry.node?.graph, app?.canvas?.graph, app?.graph]) {
    let found = null;
    try {
      found = graph?.getNodeById?.(entry.nodeId) ?? null;
    } catch {
      found = null;
    }
    if (found && found.type === entry.type) {
      entry.node = found;
      return found;
    }
  }
  return null;
}

/**
 * Where a node stands in the page, title bar included.
 *
 * @param {object} node - The node.
 * @returns {{left: number, top: number, right: number}|null} Viewport pixels, or null off a canvas.
 */
function nodeArea(node) {
  const canvas = app?.canvas;
  const element = canvas?.canvas;
  const ds = canvas?.ds;
  if (!element || !ds || !node?.pos || !node?.size) return null;
  const box = element.getBoundingClientRect();
  const title = Number(globalThis.LiteGraph?.NODE_TITLE_HEIGHT) || 30;
  const scale = Number(ds.scale) || 1;
  const left = box.left + (node.pos[0] + ds.offset[0]) * scale;
  const top = box.top + (node.pos[1] - title + ds.offset[1]) * scale;
  return { left, top, right: left + node.size[0] * scale };
}

/**
 * Open the LoRA info window for one row of a node, beside the node.
 *
 * @param {object} node - The Power LoRA node.
 * @param {number} row - The row number, from one.
 * @param {string} [tab] - `overview`, `curve` or `blocks`.
 * @returns {void}
 */
export function openLoraWindow(node, row, tab = "overview") {
  if (!node || !hasCurves(node)) return;
  try {
    const key = nodeKey(node);
    let entry = WINDOWS.get(key);
    if (!entry) {
      entry = buildWindow(node, key);
      WINDOWS.set(key, entry);
    }
    const shown = entry.window.isOpen();
    entry.node = node;
    entry.useRow(Number(row));
    entry.show(tabOf(tab));
    entry.window.open();
    if (!shown) entry.window.placeBeside(nodeArea(node));
  } catch (error) {
    console.error(`[${LOG_NAME}] Failed to open the LoRA info window:`, error);
  }
}

/**
 * Read a node's window again, after its rows were rewritten.
 *
 * @param {object} node - The node.
 * @returns {void}
 */
export function refreshLoraWindow(node) {
  WINDOWS.get(nodeKey(node))?.refresh();
}

/**
 * Keep a node's window on the LoRA it showed after the rows moved, closing it where that LoRA
 * was taken off.
 *
 * @param {object} node - The node.
 * @param {Object<string, number>} moves - New row number by old row number.
 * @returns {void}
 */
export function followRows(node, moves) {
  const entry = WINDOWS.get(nodeKey(node));
  if (!entry) return;
  const next = Number(moves?.[String(entry.row)]);
  if (Number.isFinite(next) && next > 0) {
    if (next !== entry.row) entry.useRow(next);
    else entry.refresh();
  } else {
    entry.close();
  }
}

/**
 * Close a node's window, for a node taken off the graph.
 *
 * @param {object} node - The node.
 * @returns {void}
 */
export function closeLoraWindow(node) {
  WINDOWS.get(nodeKey(node))?.close();
}

/**
 * Build the window for one node.
 *
 * @param {object} node - The node.
 * @param {string} key - The key it is kept under.
 * @returns {object} The window's record, with the calls that drive it.
 */
function buildWindow(node, key) {
  const entry = {
    node,
    nodeId: node.id,
    type: node.type,
    graphId: app?.rootGraph?.id ?? "",
    row: 1,
    tab: "overview",
    editor: null,
    seen: null,
    infoFor: null,
    request: null,
    drawn: null,
    blocksFor: null,
    blocksDrawn: null,
    blocksSeen: null,
    localWords: [],
    lookupButton: null,
    groups: [],
    bars: [],
    sliders: [],
    civitai: null,
    timer: 0,
    closed: false,
  };

  const win = createFloatingWindow({
    title: "LoRA info",
    width: 600,
    height: 560,
    minWidth: 380,
    minHeight: 380,
    storageKey: WINDOW_KEY,
    logName: LOG_NAME,
    onClose: () => entry.close(),
  });
  entry.window = win;

  const tabs = tabStrip(TABS, (id) => entry.show(id));
  const panes = make("div", "flex:1 1 auto;min-height:0;display:flex;flex-direction:column");
  win.body.append(tabs.element, panes);

  // Overview.
  const overview = make("div", "flex:1 1 auto;min-height:0;overflow:auto;display:flex;flex-direction:column;"
    + "gap:10px;padding:12px;scrollbar-width:thin");
  // Curve.
  const curvePane = make("div", "flex:1 1 auto;min-height:0;display:none;flex-direction:column;gap:8px;padding:12px");
  // Blocks.
  const blocksPane = make("div", "flex:1 1 auto;min-height:0;display:none;flex-direction:column;gap:8px;padding:12px");
  panes.append(overview, curvePane, blocksPane);

  /**
   * The node, and the row's widgets on it.
   *
   * @returns {{node: object, file: string, curve: object|null, blocks: object|null, weight: number}|null}
   *   The row, or null when the node is not on screen.
   */
  function rowState() {
    const live = liveNode(entry);
    if (!live) return null;
    const file = String(widgetOf(live, `lora_${entry.row}`)?.value ?? EMPTY);
    const weight = Number(widgetOf(live, `lora_${entry.row}_weight`)?.value);
    return {
      node: live,
      file,
      curve: widgetOf(live, curveName(entry.row)),
      blocks: widgetOf(live, blocksName(entry.row)),
      weight: Number.isFinite(weight) ? weight : 1,
    };
  }

  // The node the editor reads and writes, resolved again at every use.
  const handle = {
    get widgets() {
      return liveNode(entry)?.widgets ?? [];
    },
    setDirtyCanvas(...args) {
      liveNode(entry)?.setDirtyCanvas?.(...args);
    },
  };

  // Curve pane: switch, reset, presets, plot, readout, note.
  const switchOn = segment({
    label: "On",
    hint: "Restore the curve switched off",
    onPress: () => switchCurve(true),
  });
  const switchOff = segment({
    label: "Off",
    hint: "Full strength, curve kept",
    onPress: () => switchCurve(false),
  });
  const reset = segment({
    label: "Reset",
    hint: "Full strength, nothing kept",
    onPress: () => {
      const state = rowState();
      if (state) setParkedCurve(state.node, entry.row, "");
      writeCurve("");
    },
  });
  const presetButtons = PRESETS.map((preset) => {
    const button = segment({
      label: preset.label,
      hint: preset.text ? `${preset.label}: ${preset.text}` : "Flat: full strength",
      glyph: curveGlyph(preset.text, 22, 12),
      onPress: () => writeCurve(preset.text),
    });
    button.preset = preset.text;
    return button;
  });
  const controls = make("div", "flex:none;display:flex;gap:8px;min-width:0");
  controls.append(group([switchOn, switchOff], 2), make("span", "flex:1 1 0"), group([reset], 1));
  const presetRow = make("div", "flex:none;display:flex;min-width:0");
  presetRow.append(group(presetButtons, 1));

  const stateChip = cardChip("", "plain");
  const weightNote = make("span", `min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;`
    + `font:12px ${SANS};color:${CARD_LOOK.muted}`);
  const headRow = make("div", "flex:none;display:flex;align-items:center;gap:8px;min-width:0");
  headRow.append(stateChip, weightNote);

  const well = make("div", "flex:1 1 auto;min-height:0;position:relative;border-radius:8px;overflow:hidden;"
    + `background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well};border:1px solid ${CARD_LOOK.edge}`);
  well.title = "Click adds, right-click removes";

  const readout = make("div", `flex:none;min-height:18px;display:flex;align-items:baseline;gap:6px;flex-wrap:wrap;`
    + `font:12px ${SANS};color:${CARD_LOOK.muted};font-variant-numeric:tabular-nums`);
  const note = make("div", `flex:none;display:flex;align-items:center;gap:6px;flex-wrap:wrap;`
    + `font:12px ${SANS};color:${CARD_LOOK.muted}`);
  curvePane.append(headRow, controls, presetRow, well, readout, note);

  // Words drop off the preset bar when it is too narrow for them.
  const presetWatch = typeof ResizeObserver === "function"
    ? new ResizeObserver(() => {
      const words = presetRow.clientWidth >= PRESET_WORDS_WIDTH;
      for (const button of presetButtons) button.word.style.display = words ? "" : "none";
    })
    : null;
  presetWatch?.observe(presetRow);

  // Blocks pane: state, switch and reset, presets, the groups, the entries kept as written, note.
  const blocksChip = cardChip("", "plain");
  const blocksWeightNote = make("span", `min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;`
    + `font:12px ${SANS};color:${CARD_LOOK.muted}`);
  const blocksHead = make("div", "flex:none;display:flex;align-items:center;gap:8px;min-width:0");
  blocksHead.append(blocksChip, blocksWeightNote);
  const blocksOn = segment({
    label: "On",
    hint: "Restore the block weights switched off",
    onPress: () => switchBlocks(true),
  });
  const blocksOff = segment({
    label: "Off",
    hint: "Every block at 1, weights kept",
    onPress: () => switchBlocks(false),
  });
  const blocksReset = segment({
    label: "Reset",
    hint: "Every block at 1, nothing kept",
    onPress: () => {
      const state = rowState();
      if (state) setParkedBlocks(state.node, entry.row, "");
      writeBlocks("");
    },
  });
  const blocksControls = make("div", "flex:none;display:flex;gap:8px;min-width:0");
  blocksControls.append(group([blocksOn, blocksOff], 2), make("span", "flex:1 1 0"), group([blocksReset], 1));
  const blockPresetButtons = BLOCK_PRESETS.map((preset) => {
    const button = segment({
      label: preset.label,
      hint: `${preset.label}: ${preset.hint}, on every group of bars`,
      glyph: presetGlyph(preset, 18, 11),
      onPress: () => applyBlockPreset(preset),
    });
    button.preset = preset;
    return button;
  });
  const blockPresetRow = make("div", "flex:none;display:flex;min-width:0");
  blockPresetRow.append(group(blockPresetButtons, 1));
  const groupsArea = make("div", "flex:1 1 auto;min-height:0;overflow:auto;display:flex;flex-direction:column;"
    + "gap:8px;scrollbar-width:thin");
  const keptNote = make("div", `flex:none;display:none;font:12px ${SANS};color:${themeVar("warning")}`);
  const blocksNote = make("div", `flex:none;font:12px ${SANS};color:${CARD_LOOK.muted}`, BLOCKS_NOTE);
  blocksPane.append(blocksHead, blocksControls, blockPresetRow, groupsArea, keptNote, blocksNote);

  // Words drop off the block preset bar when it is too narrow for them.
  const blockPresetWatch = typeof ResizeObserver === "function"
    ? new ResizeObserver(() => {
      const words = blockPresetRow.clientWidth >= PRESET_WORDS_WIDTH;
      for (const button of blockPresetButtons) button.word.style.display = words ? "" : "none";
    })
    : null;
  blockPresetWatch?.observe(blockPresetRow);

  /**
   * The row's block text and what it says about the groups drawn.
   *
   * @returns {{state: object|null, text: string, parsed: object}} The row, its text, and the text
   *   read by `parseBlockText`.
   */
  function blocksReading() {
    const state = rowState();
    const text = String(state?.blocks?.value ?? "");
    return { state, text, parsed: parseBlockText(text, entry.groups) };
  }

  /**
   * Write the row's block text as one undo step, and draw it.
   *
   * @param {string} text - The block text, or an empty string for every block at 1.
   * @returns {void}
   */
  function writeBlocks(text) {
    const state = rowState();
    if (!state?.blocks) return;
    const next = String(text ?? "");
    if (state.blocks.value !== next) {
      withGraphChange(() => {
        state.blocks.value = next;
        state.blocks.callback?.(next, app.canvas, state.node);
      });
      state.node.setDirtyCanvas?.(true, true);
    }
    syncBlocks();
  }

  /**
   * Write some blocks' weights over the row's text, keeping every entry this window does not own.
   *
   * @param {Map<string, number>} changes - New weights by `blockKey`.
   * @returns {void}
   */
  function commitBlocks(changes) {
    const { parsed } = blocksReading();
    for (const [key, weight] of changes) parsed.values.set(key, roundWeight(weight));
    writeBlocks(formatBlockText(entry.groups, parsed.values, parsed.kept));
  }

  /**
   * Put one preset on every group of bars.
   *
   * @param {object} preset - An entry of `BLOCK_PRESETS`.
   * @returns {void}
   */
  function applyBlockPreset(preset) {
    const changes = new Map();
    for (const one of entry.groups) {
      if (!one.indices) continue;
      const weights = presetWeights(preset, one.indices.length);
      one.indices.forEach((index, at) => changes.set(blockKey(one.group, index), weights[at]));
    }
    if (changes.size) commitBlocks(changes);
  }

  /**
   * Switch the row's block weights off, keeping them for the session, or back on from what was kept.
   *
   * @param {boolean} on - True for on.
   * @returns {void}
   */
  function switchBlocks(on) {
    const state = rowState();
    if (!state?.blocks) return;
    const current = String(state.blocks.value ?? "");
    if (on) {
      const kept = parkedBlocks(state.node, entry.row);
      if (!current.trim() && kept) writeBlocks(kept);
      return;
    }
    if (!current.trim()) return;
    setParkedBlocks(state.node, entry.row, current);
    writeBlocks("");
  }

  /**
   * How many of a group's blocks are off 1, for its title when no bar is hovered.
   *
   * @param {string[]} keys - The group's block keys.
   * @param {Map<string, number>} values - Every block's weight.
   * @returns {string} As `3 of 50 changed`.
   */
  function changedText(keys, values) {
    const changed = keys.filter((key) => (values.get(key) ?? NEUTRAL) !== NEUTRAL).length;
    return changed ? `${changed} of ${keys.length} changed` : `${keys.length} at 1`;
  }

  /**
   * Draw the row's block text into the bars, sliders, switch, presets and counts.
   *
   * @returns {void}
   */
  function syncBlocks() {
    const { state, text, parsed } = blocksReading();
    const kept = state ? parkedBlocks(state.node, entry.row) : "";
    entry.blocksSeen = [text, kept, state?.weight ?? ""].join("\u0000");
    for (const bar of entry.bars) {
      bar.editor.setWeights(bar.keys.map((key) => parsed.values.get(key) ?? NEUTRAL));
      bar.summary = changedText(bar.keys, parsed.values);
      if (!bar.hovered) bar.readout.textContent = bar.summary;
    }
    for (const slider of entry.sliders) slider.set(parsed.values.get(slider.group) ?? NEUTRAL);
    const on = text.trim() !== "";
    setSegment(blocksOn, on, !on && !kept);
    setSegment(blocksOff, !on);
    setSegment(blocksReset, false, !on && !kept);
    const indexed = entry.groups.filter((one) => one.indices);
    for (const button of blockPresetButtons) {
      const match = indexed.length > 0 && indexed.every((one) => {
        const weights = presetWeights(button.preset, one.indices.length);
        return one.indices.every((index, at) => (parsed.values.get(blockKey(one.group, index)) ?? NEUTRAL) === weights[at]);
      });
      setSegment(button, match, !indexed.length);
    }
    blocksChip.textContent = on ? "Block weights on" : "Every block at 1";
    const tone = on ? CHIP_TONES.accent : CHIP_TONES.plain;
    blocksChip.style.background = tone.background;
    blocksChip.style.color = tone.color;
    blocksWeightNote.textContent = state ? `Row strength ${short(state.weight)}` : "";
    const parts = [];
    if (parsed.unreadable) parts.push(`${parsed.unreadable} ${parsed.unreadable === 1 ? "entry" : "entries"} the node cannot read`);
    if (parsed.foreign) parts.push(`${parsed.foreign} naming blocks this LoRA does not have`);
    keptNote.textContent = parts.length ? `${parts.join(" and ")}, kept as written.` : "";
    keptNote.style.display = parts.length ? "block" : "none";
  }

  /**
   * Release every bar editor and slider the pane holds.
   *
   * @returns {void}
   */
  function disposeBlockEditors() {
    for (const bar of entry.bars) {
      try {
        bar.editor.dispose();
      } catch (error) {
        console.error(`[${LOG_NAME}] Failed to release a bar editor:`, error);
      }
    }
    entry.bars = [];
    entry.sliders = [];
  }

  /**
   * Draw the blocks pane's message in place of the groups.
   *
   * @param {string} text - What it says.
   * @param {boolean} [warning] - Draw it in the warning colour.
   * @returns {void}
   */
  function blocksMessage(text, warning = false) {
    disposeBlockEditors();
    entry.groups = [];
    entry.blocksDrawn = null;
    groupsArea.replaceChildren(make("div", `padding:18px 6px;font:13px ${SANS};`
      + `color:${warning ? themeVar("warning") : CARD_LOOK.muted}`, text));
    for (const part of [blocksHead, blocksControls, blockPresetRow, keptNote, blocksNote]) part.style.display = "none";
  }

  /**
   * Draw one bar graph per indexed group and one slider per other part.
   *
   * @param {Array<{group: string, indices: number[]|null}>} groups - From `readBlockList`.
   * @param {string} file - The LoRA they were read from.
   * @returns {void}
   */
  function drawBlocks(groups, file) {
    disposeBlockEditors();
    entry.groups = groups;
    entry.blocksDrawn = file;
    groupsArea.replaceChildren();
    const indexed = groups.filter((one) => one.indices);
    const parts = groups.filter((one) => !one.indices);
    for (const part of [blocksHead, blocksControls, blocksNote]) part.style.display = "flex";
    blockPresetRow.style.display = indexed.length ? "flex" : "none";

    for (const one of indexed) {
      const readout = make("span", `flex:none;font:12px ${SANS};font-variant-numeric:tabular-nums;color:${CARD_LOOK.muted}`);
      const card = section(one.group, readout);
      const bar = { group: one.group, keys: one.indices.map((index) => blockKey(one.group, index)), readout, summary: "", hovered: false };
      bar.editor = createBlockBars({
        group: one.group,
        indices: one.indices,
        logName: LOG_NAME,
        onCommit: (weights) => commitBlocks(new Map(bar.keys.map((key, at) => [key, weights[at]]))),
        onHover: (text) => {
          bar.hovered = text !== null;
          readout.textContent = text ?? bar.summary;
          readout.style.color = text ? CARD_LOOK.title : CARD_LOOK.muted;
          readout.style.fontWeight = text ? "650" : "400";
        },
      });
      const well = bar.editor.element;
      well.title = "Drag paints, double-click resets";
      Object.assign(well.style, {
        flex: "none",
        height: `${BARS_HEIGHT}px`,
        borderRadius: "6px",
        background: CARD_LOOK.inset,
        boxShadow: CARD_LOOK.well,
        border: `1px solid ${CARD_LOOK.edge}`,
      });
      if (indexed.length === 1) {
        // A lone group takes the pane's spare height.
        card.element.style.flex = "1 1 auto";
        card.body.style.flex = "1 1 auto";
        Object.assign(well.style, { flex: "1 1 auto", height: "auto", minHeight: `${BARS_FLOOR}px` });
      }
      card.body.append(well);
      groupsArea.append(card.element);
      entry.bars.push(bar);
    }

    if (parts.length) {
      const card = section("Other parts", cardChip(`${parts.length}`, "plain"));
      const grid = make("div", "display:grid;grid-template-columns:fit-content(40%) minmax(0,1fr) auto;gap:6px 12px;"
        + `align-items:center;font:12.5px ${SANS}`);
      for (const one of parts) {
        const input = document.createElement("input");
        input.type = "range";
        input.min = "0";
        input.max = String(MAX_WEIGHT);
        input.step = "0.01";
        input.title = "Double-click resets to 1";
        input.style.cssText = `min-width:0;width:100%;margin:0;accent-color:${themeVar("cardAccent")}`;
        const value = make("span", `min-width:34px;text-align:right;font-variant-numeric:tabular-nums;`
          + `font-weight:650;color:${CARD_LOOK.title}`);
        input.addEventListener("input", () => { value.textContent = roundWeight(input.value).toFixed(2); });
        input.addEventListener("change", () => commitBlocks(new Map([[one.group, roundWeight(input.value)]])));
        input.addEventListener("dblclick", () => commitBlocks(new Map([[one.group, NEUTRAL]])));
        grid.append(
          make("span", `min-width:60px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:${CARD_LOOK.text}`, one.group),
          input,
          value,
        );
        entry.sliders.push({
          group: one.group,
          set(weight) {
            input.value = String(weight);
            value.textContent = weight.toFixed(2);
          },
        });
      }
      card.body.append(grid);
      groupsArea.append(card.element);
    }
    syncBlocks();
  }

  /**
   * Ask the route about the row's LoRA and draw its blocks.
   *
   * @param {boolean} [again] - Ask even when the blocks for this file are already drawn.
   * @returns {Promise<void>} Settled once something is drawn.
   */
  async function loadBlocks(again = false) {
    const state = rowState();
    const file = state?.file ?? EMPTY;
    if (!again && entry.blocksFor === file) return;
    entry.blocksFor = file;
    if (!state) return;
    if (!state.blocks) {
      blocksMessage("This node has no block weights yet. Restart ComfyUI and reload the page to update it.");
      return;
    }
    if (!file || file === EMPTY) {
      blocksMessage("Pick a LoRA in this row to weight its blocks.");
      return;
    }
    blocksMessage("Reading the LoRA file…");
    const { info, problem } = await requestInfo(file, again);
    if (entry.closed || entry.blocksFor !== file) return;
    if (problem) {
      blocksMessage(problem, true);
      return;
    }
    const groups = readBlockList(info?.blocks);
    if (!groups.length) {
      blocksMessage("This LoRA names no blocks that can be weighted. Block weights read safetensors LoRA files.");
      return;
    }
    drawBlocks(groups, file);
  }

  /**
   * Write the row's curve as one undo step, and draw it.
   *
   * @param {string} text - The curve text, or an empty string for full strength throughout.
   * @returns {void}
   */
  function writeCurve(text) {
    const state = rowState();
    if (!state?.curve) return;
    const next = String(text ?? "");
    if (state.curve.value !== next) {
      withGraphChange(() => {
        state.curve.value = next;
        state.curve.callback?.(next, app.canvas, state.node);
      });
      state.node.setDirtyCanvas?.(true, true);
    }
    entry.seen = next;
    entry.editor?.handlePointsChanged();
    drawCurveState();
  }

  /**
   * Switch the row's curve off, keeping it for the session, or back on from what was kept.
   *
   * @param {boolean} on - True for on.
   * @returns {void}
   */
  function switchCurve(on) {
    const state = rowState();
    if (!state?.curve) return;
    const current = String(state.curve.value ?? "");
    if (on) {
      const kept = parkedCurve(state.node, entry.row);
      if (!current && kept) writeCurve(kept);
      return;
    }
    if (!current) return;
    setParkedCurve(state.node, entry.row, current);
    writeCurve("");
  }

  /**
   * Draw the readout for the point the editor names.
   *
   * @param {{index: number, x: number, y: number}|null} point - The point, or null.
   * @returns {void}
   */
  function drawReadout(point) {
    readout.replaceChildren();
    if (!point) {
      readout.append(make("span", "", "No point selected"));
      return;
    }
    const state = rowState();
    const strong = `font-weight:650;color:${CARD_LOOK.title}`;
    readout.append(
      make("span", "", `Point ${point.index + 1}`),
      make("span", "", "at"),
      make("span", strong, progressText(point.x)),
      make("span", "", "of sampling, strength"),
      make("span", strong, strengthText(point.y)),
    );
    if (state) readout.append(make("span", "", `(${short((point.y / MAX_LEVEL) * state.weight)} at weight ${short(state.weight)})`));
  }

  /**
   * Draw the switch, the presets, the weight and the axis note for the row's curve.
   *
   * @returns {void}
   */
  function drawCurveState() {
    const state = rowState();
    const text = String(state?.curve?.value ?? "");
    const kept = state ? parkedCurve(state.node, entry.row) : "";
    entry.drawn = [text, kept, state?.weight ?? "", widgetOf(state?.node, AXIS_WIDGET)?.value ?? ""].join("\u0000");
    const on = text.trim() !== "";
    setSegment(switchOn, on, !on && !kept);
    setSegment(switchOff, !on);
    setSegment(reset, false, !on && !kept);
    for (const button of presetButtons) setSegment(button, button.preset === text);
    stateChip.textContent = on ? "Curve on" : "Full strength";
    const tone = on ? CHIP_TONES.accent : CHIP_TONES.plain;
    stateChip.style.background = tone.background;
    stateChip.style.color = tone.color;
    weightNote.textContent = state ? `Row strength ${short(state.weight)}` : "";
    const axis = String(widgetOf(state?.node, AXIS_WIDGET)?.value ?? "steps");
    note.replaceChildren(
      make("span", "", "Progress is counted in"),
      make("span", `font-weight:650;color:${CARD_LOOK.title}`, axis),
      make("span", "", "as set by the node's curve_axis."),
    );
  }

  /**
   * Put a new editor on the row's curve widget.
   *
   * @returns {void}
   */
  function buildEditor() {
    entry.editor?.dispose();
    entry.editor = createCurveEditor(handle, {
      pointsWidget: curveName(entry.row),
      channels: false,
      identity: FULL,
      footer: false,
      inWindow: true,
      logName: LOG_NAME,
      axes: {
        x: { title: "Sampling progress", format: progressText },
        y: { title: "Strength (x row strength)", format: strengthText },
      },
      onSelect: drawReadout,
    });
    well.replaceChildren(entry.editor.element);
    drawReadout(null);
    entry.editor.schedulePaint();
  }

  /**
   * Draw the overview's message in place of a card.
   *
   * @param {string} text - What it says.
   * @param {boolean} [warning] - Draw it in the warning colour.
   * @returns {void}
   */
  function overviewMessage(text, warning = false) {
    overview.replaceChildren(make("div", `padding:18px 6px;font:13px ${SANS};`
      + `color:${warning ? themeVar("warning") : CARD_LOOK.muted}`, text));
  }

  /**
   * Draw what the route answered about the row's LoRA.
   *
   * @param {object} info - The route's answer.
   * @param {string} file - The file it was asked about.
   * @returns {void}
   */
  function drawOverview(info, file) {
    overview.replaceChildren();
    const head = make("div", "display:flex;align-items:center;gap:8px;flex-wrap:wrap;min-width:0");
    head.append(make("span", `flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;`
      + `font:650 15px ${SANS};color:${CARD_LOOK.title}`, String(info.name ?? stem(file))));
    if (info.format) head.append(cardChip(String(info.format), "plain"));
    if (info.model) head.append(cardChip(String(info.model), "accent"));
    const refresh = segment({ label: "Read again", hint: "Read the file again", onPress: () => loadInfo(true) });
    refresh.style.flex = "none";
    const lookup = segment({
      label: "Civitai Lookup",
      hint: "Hash the file and look it up on Civitai",
      onPress: () => lookUp(file),
    });
    lookup.style.flex = "none";
    entry.lookupButton = lookup;
    const actions = group([refresh, lookup], 0);
    actions.style.flex = "none";
    head.append(actions);
    overview.append(head, cardRule());

    const facts = section("File");
    const grid = make("div", "display:grid;grid-template-columns:fit-content(50%) minmax(0,1fr);gap:4px 14px;"
      + `font:12.5px ${SANS};font-variant-numeric:tabular-nums`);
    const ranks = Array.isArray(info.ranks) ? info.ranks.map(Number).filter(Number.isFinite) : [];
    const rows = [
      ["File", file],
      ["Size", readableBytes(info.file_size)],
      ["Format", info.format],
      ["Rank", ranks.length ? (ranks[0] === ranks[ranks.length - 1] ? String(ranks[0]) : `${ranks[0]} to ${ranks[ranks.length - 1]}`) : ""],
      ["Layers", info.layers !== null && info.layers !== "" && Number.isFinite(Number(info.layers)) ? String(info.layers) : ""],
      ["Model", info.model],
      ["Trained on", info.trained_on],
    ];
    for (const [name, value] of rows) {
      const text = value === null || value === undefined || value === "" ? "Not recorded" : String(value);
      grid.append(
        make("span", `min-width:70px;color:${CARD_LOOK.muted}`, name),
        make("span", `min-width:0;overflow-wrap:anywhere;color:${text === "Not recorded" ? CARD_LOOK.muted : CARD_LOOK.text}`, text),
      );
    }
    facts.body.append(grid);
    overview.append(facts.element);

    entry.localWords = Array.isArray(info.trigger_words)
      ? info.trigger_words.slice(0, MAX_TRIGGERS).map((word) => String(word))
      : [];
    overview.append(triggerHost, civitaiHost);
    if (entry.civitai?.file !== file) {
      entry.civitai = { file, status: "loading", result: null };
      loadCachedCivitai(file);
    }
    drawTriggers();
    drawCivitai();
    drawLookupButton();

    const entries = info.metadata && typeof info.metadata === "object" ? Object.entries(info.metadata) : [];
    const meta = section("Metadata", cardChip(`${entries.length} keys`, "plain"));
    if (!entries.length) {
      meta.body.append(make("span", `font:12.5px ${SANS};color:${CARD_LOOK.muted}`, "No metadata in the file"));
    } else {
      const details = document.createElement("details");
      details.append(make("summary", `cursor:pointer;font:12.5px ${SANS};color:${CARD_LOOK.text}`,
        entries.length > MAX_METADATA_ROWS ? `Show the first ${MAX_METADATA_ROWS} of ${entries.length}` : "Show"));
      const table = make("div", "display:grid;grid-template-columns:fit-content(40%) minmax(0,1fr);gap:3px 12px;"
        + `margin-top:6px;padding:8px;border-radius:6px;background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well};`
        + `font:11.5px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace`);
      for (const [name, value] of entries.slice(0, MAX_METADATA_ROWS)) {
        let text = typeof value === "string" ? value : JSON.stringify(value);
        if (text.length > MAX_VALUE_CHARS) text = `${text.slice(0, MAX_VALUE_CHARS)}…`;
        table.append(
          make("span", `min-width:0;overflow-wrap:anywhere;color:${CARD_LOOK.title}`, String(name)),
          make("span", `min-width:0;max-height:9em;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;color:${CARD_LOOK.text}`, text),
        );
      }
      details.append(table);
      meta.body.append(details);
    }
    overview.append(meta.element);
  }

  /**
   * A trigger word that copies itself when pressed.
   *
   * @param {string} word - The word.
   * @param {boolean} [civitai] - Draw it as one Civitai lists.
   * @returns {HTMLButtonElement} The chip.
   */
  function triggerChip(word, civitai = false) {
    const rest = civitai ? CHIP_TONES.accent.background : CARD_LOOK.inset;
    const edge = civitai ? CARD_LOOK.rule : CARD_LOOK.edge;
    const chip = make("button", `max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;`
      + `padding:3px 9px;border-radius:999px;cursor:copy;font:12px ${SANS};color:${CARD_LOOK.text};`
      + `background:${rest};border:1px solid ${edge}`, word);
    chip.type = "button";
    chip.title = civitai ? "From Civitai, click copies" : "Click to copy";
    chip.onmouseenter = () => { chip.style.borderColor = CARD_LOOK.title; };
    chip.onmouseleave = () => { chip.style.borderColor = edge; };
    chip.addEventListener("click", async (event) => {
      event.stopPropagation();
      let copied = false;
      try {
        await navigator.clipboard.writeText(word);
        copied = true;
      } catch (error) {
        console.error(`[${LOG_NAME}] Failed to copy a trigger word:`, error);
      }
      chip.textContent = copied ? "Copied" : "Copy failed";
      chip.style.background = copied ? CHIP_TONES.success.background : CHIP_TONES.error.background;
      setTimeout(() => {
        chip.textContent = word;
        chip.style.background = rest;
      }, 1100);
    });
    return chip;
  }

  /**
   * Ask the route about the row's LoRA and draw the answer.
   *
   * @param {boolean} [again] - Ask even when the answer for this file is already drawn.
   * @returns {Promise<void>} Settled once something is drawn.
   */
  async function loadInfo(again = false) {
    const state = rowState();
    const file = state?.file ?? EMPTY;
    if (!again && entry.infoFor === file) return;
    entry.infoFor = file;
    if (!state || !file || file === EMPTY) {
      overviewMessage("Pick a LoRA in this row to see what the file holds.");
      return;
    }
    // The blocks pane reads the new answer the next time it is shown.
    if (again) entry.blocksFor = null;
    overviewMessage("Reading the LoRA file…");
    const { info, problem } = await requestInfo(file, again);
    if (entry.closed || entry.infoFor !== file) return;
    if (problem) overviewMessage(problem, true);
    else drawOverview(info, file);
  }

  /**
   * The route's answer about one LoRA, asked once and shared by the overview and the blocks pane.
   *
   * @param {string} file - The file as the LoRA list names it.
   * @param {boolean} [again] - Ask even when an answer for this file is held.
   * @returns {Promise<{info: object|null, problem: string}>} The answer, or what went wrong.
   */
  function requestInfo(file, again = false) {
    if (!again && entry.request?.file === file) return entry.request.promise;
    const promise = (async () => {
      let info = null;
      let problem = "";
      try {
        const response = await fetchWithin(`${INFO_ROUTE}?name=${encodeURIComponent(file)}`, { cache: "no-store" });
        info = await response.json().catch(() => null);
        if (!response.ok || !info || typeof info !== "object" || info.error) {
          problem = typeof info?.error === "string" && info.error
            ? info.error.slice(0, MAX_FIELD)
            : `The server could not read this LoRA (status ${response.status}).`;
        }
      } catch (error) {
        console.error(`[${LOG_NAME}] Failed to read ${file}:`, error);
        problem = "The server did not answer. Check that ComfyUI is still running.";
      }
      // A failed answer is asked for again next time.
      if (problem && entry.request?.promise === promise) entry.request = null;
      return { info, problem };
    })();
    entry.request = { file, promise };
    return promise;
  }

  // Overview hosts drawn again as the Civitai answer arrives.
  const triggerHost = make("div", "display:flex;flex-direction:column;min-width:0");
  const civitaiHost = make("div", "display:flex;flex-direction:column;min-width:0");

  // Clips playing in the Civitai card.
  const playing = new Set();

  /**
   * Stop a clip and let go of its download.
   *
   * @param {HTMLVideoElement} video - The clip.
   * @returns {void}
   */
  function releaseVideo(video) {
    playing.delete(video);
    try {
      video.pause();
      video.removeAttribute("src");
      video.load();
    } catch (error) {
      console.error(`[${LOG_NAME}] Failed to stop a preview clip:`, error);
    }
    video.remove();
  }

  /**
   * Stop every clip the Civitai card is playing.
   *
   * @returns {void}
   */
  function releaseVideos() {
    for (const video of [...playing]) releaseVideo(video);
  }

  /**
   * A muted, looping clip, tracked so it is stopped when the card is drawn again.
   *
   * @param {string} url - The clip's address on the pack's own route.
   * @param {string} css - Its inline style.
   * @returns {HTMLVideoElement} The clip, playing.
   */
  function loopingVideo(url, css) {
    const video = document.createElement("video");
    video.muted = true;
    video.loop = true;
    video.playsInline = true;
    video.preload = "auto";
    video.style.cssText = css;
    playing.add(video);
    video.addEventListener("error", () => releaseVideo(video));
    video.src = url;
    video.play().catch((error) => {
      if (error?.name !== "AbortError") console.error(`[${LOG_NAME}] A preview clip would not play:`, error);
    });
    return video;
  }

  /**
   * The address of one Civitai preview on the pack's own route.
   *
   * @param {string} file - The LoRA file.
   * @param {number} index - The preview's index.
   * @param {boolean} [clip] - The clip rather than the still.
   * @returns {string} The address.
   */
  function previewUrl(file, index, clip = false) {
    return api.apiURL(`${CIVITAI_IMAGE_ROUTE}?name=${encodeURIComponent(file)}&index=${index}${clip ? "&clip=1" : ""}`);
  }

  /**
   * A Civitai page address, kept only where it is a model page on civitai.com.
   *
   * @param {unknown} raw - The address the route answered.
   * @returns {string} The address, or an empty string.
   */
  function civitaiPage(raw) {
    if (typeof raw !== "string" || raw.length > 400 || !raw.startsWith(CIVITAI_PAGE)) return "";
    try {
      const url = new URL(raw);
      return url.origin === CIVITAI_ORIGIN && url.pathname.startsWith("/models/") ? url.href : "";
    } catch {
      return "";
    }
  }

  /**
   * A Civitai answer, checked and bounded.
   *
   * @param {object} body - The route's answer.
   * @returns {object} The fields the card draws.
   */
  function readCivitai(body) {
    const text = (value, limit = MAX_FIELD) => (typeof value === "string" ? value.slice(0, limit) : "");
    const wordsOf = (list) => (Array.isArray(list) ? list : []).filter((word) => typeof word === "string")
      .map((word) => word.trim().slice(0, MAX_FIELD)).filter(Boolean).slice(0, MAX_CIVITAI_WORDS);
    const count = (value) => (Number.isFinite(Number(value)) && Number(value) >= 0 && value !== null && value !== "" ? Number(value) : null);
    const statsOf = (stats) => (stats && typeof stats === "object"
      ? { downloads: count(stats.downloads), likes: count(stats.likes), dislikes: count(stats.dislikes), comments: count(stats.comments) }
      : null);
    const model = body?.model && typeof body.model === "object" ? body.model : {};
    const version = body?.version && typeof body.version === "object" ? body.version : {};
    const images = Array.isArray(body?.images) ? body.images : [];
    const license = model.license && typeof model.license === "object" ? model.license : null;
    return {
      sha256: text(body?.sha256, 128),
      modelName: text(model.name),
      type: text(model.type, 40),
      nsfw: model.nsfw === true,
      creator: text(model.creator, 80),
      modelDescription: text(model.description, MAX_MODEL_DESCRIPTION),
      tags: wordsOf(model.tags).map((tag) => tag.slice(0, 60)).slice(0, MAX_TAGS),
      stats: statsOf(model.stats) ?? statsOf(version.stats),
      license: license
        ? {
          commercial: Array.isArray(license.commercial) ? wordsOf(license.commercial).map((kind) => kind.slice(0, 40)).slice(0, 8) : null,
          derivatives: typeof license.derivatives === "boolean" ? license.derivatives : null,
          credit: typeof license.credit === "boolean" ? license.credit : null,
        }
        : null,
      versions: (Array.isArray(model.versions) ? model.versions : []).filter((one) => one && typeof one === "object")
        .slice(0, MAX_VERSIONS)
        .map((one) => ({
          name: text(one.name),
          published: text(one.published, 64),
          baseModel: text(one.baseModel, 60),
          current: one.current === true,
          words: wordsOf(one.trainedWords),
          notes: text(one.description, MAX_DESCRIPTION),
        })),
      newer: text(body?.newer),
      versionName: text(version.name),
      baseModel: text(version.baseModel, 60),
      baseModelType: text(version.baseModelType, 40),
      words: wordsOf(version.trainedWords),
      description: text(version.description, MAX_DESCRIPTION),
      createdAt: text(version.publishedAt, 64) || text(version.createdAt, 64),
      page: civitaiPage(body?.page),
      images: images.filter((image) => Number.isInteger(image?.index) && image.index >= 0 && image.index < 1000)
        .slice(0, MAX_PREVIEWS)
        .map((image) => ({
          index: image.index,
          width: Number(image.width) > 0 ? Number(image.width) : 0,
          height: Number(image.height) > 0 ? Number(image.height) : 0,
          clip: image.clip === true,
        })),
      lookedUp: text(body?.looked_up, 64),
    };
  }

  /**
   * A time the route answered, in the reader's own format.
   *
   * @param {string} text - An ISO time.
   * @returns {string} The time, or the text as given when it does not read as one.
   */
  function timeText(text) {
    const date = new Date(text);
    return Number.isNaN(date.getTime()) ? text : date.toLocaleString();
  }

  /**
   * Take what a Civitai route answered for a file and draw it.
   *
   * @param {string} file - The file asked about.
   * @param {number} status - The HTTP status.
   * @param {object|null} body - The answer's JSON.
   * @returns {void}
   */
  function applyCivitai(file, status, body) {
    if (entry.closed || entry.civitai?.file !== file) return;
    const error = typeof body?.error === "string" ? body.error.slice(0, MAX_FIELD) : "";
    if (status === 200 && body?.found === true) {
      entry.civitai = { file, status: "found", result: readCivitai(body) };
    } else if ((status === 200 && body?.found === false) || status === 404) {
      entry.civitai = { file, status: "missing", sha256: typeof body?.sha256 === "string" ? body.sha256.slice(0, 128) : "" };
    } else if (status === 403) {
      entry.civitai = { file, status: "refused", message: error || "Civitai lookups are switched off in the pack's settings." };
    } else if (status === 502) {
      entry.civitai = { file, status: "failed", message: error || "Civitai could not be reached." };
    } else {
      entry.civitai = { file, status: "failed", message: error || `The lookup failed (status ${status}).` };
    }
    drawCivitaiState();
  }

  /**
   * Draw the trigger words, the Civitai card and the lookup button for the file on show.
   *
   * @returns {void}
   */
  function drawCivitaiState() {
    if (entry.infoFor !== entry.civitai?.file) return;
    drawTriggers();
    drawCivitai();
    drawLookupButton();
  }

  /**
   * Ask the server for a lookup it already holds for a file, which never reaches Civitai.
   *
   * @param {string} file - The file as the LoRA list names it.
   * @returns {Promise<void>} Settled once the answer is drawn.
   */
  async function loadCachedCivitai(file) {
    let status = 0;
    let body = null;
    try {
      const response = await fetchWithin(`${CIVITAI_ROUTE}?name=${encodeURIComponent(file)}`, { cache: "no-store" });
      status = response.status;
      if (status === 200) body = await response.json().catch(() => null);
    } catch (error) {
      console.error(`[${LOG_NAME}] Failed to read the held Civitai lookup for ${file}:`, error);
    }
    if (entry.closed || entry.civitai?.file !== file || entry.civitai.status !== "loading") return;
    if (status === 200 && body && typeof body === "object") applyCivitai(file, status, body);
    else {
      entry.civitai = { file, status: "none", result: null };
      drawCivitaiState();
    }
  }

  /**
   * Hash a file and ask Civitai about it, through the server.
   *
   * @param {string} file - The file as the LoRA list names it.
   * @returns {Promise<void>} Settled once the answer is drawn.
   */
  async function lookUp(file) {
    if (entry.civitai?.file === file && entry.civitai.status === "running") return;
    const held = entry.civitai?.file === file ? entry.civitai.result ?? null : null;
    entry.civitai = { file, status: "running", result: held };
    drawCivitaiState();
    let status = 0;
    let body = null;
    try {
      const response = await fetchWithin(CIVITAI_ROUTE, {
        method: "POST",
        cache: "no-store",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: file }),
      }, LOOKUP_TIMEOUT);
      status = response.status;
      body = await response.json().catch(() => null);
    } catch (error) {
      console.error(`[${LOG_NAME}] The Civitai lookup for ${file} failed:`, error);
      if (entry.closed || entry.civitai?.file !== file) return;
      entry.civitai = {
        file,
        status: "failed",
        message: timedOut(error)
          ? "The lookup did not finish within three minutes."
          : "The server did not answer. Check that ComfyUI is still running.",
      };
      drawCivitaiState();
      return;
    }
    applyCivitai(file, status, body);
  }

  /**
   * Draw the lookup button's word and whether it can be pressed.
   *
   * @returns {void}
   */
  function drawLookupButton() {
    const button = entry.lookupButton;
    if (!button) return;
    const status = entry.civitai?.status;
    const running = status === "running";
    button.word.textContent = running
      ? "Looking up…"
      : ["found", "missing", "refused", "failed"].includes(status) ? "Look up again" : "Civitai Lookup";
    setSegment(button, false, running);
  }

  /**
   * Draw the file's trigger words with the ones Civitai lists, each word once.
   *
   * @returns {void}
   */
  function drawTriggers() {
    const words = new Map();
    for (const word of entry.localWords ?? []) {
      const key = word.toLowerCase();
      if (!words.has(key)) words.set(key, { word, civitai: false });
    }
    for (const word of entry.civitai?.result?.words ?? []) {
      const key = word.toLowerCase();
      if (words.has(key)) words.get(key).civitai = true;
      else words.set(key, { word, civitai: true });
    }
    const list = [...words.values()].slice(0, MAX_TRIGGERS);
    const listed = list.filter((one) => one.civitai).length;
    const aside = make("span", "flex:none;display:flex;gap:4px");
    if (list.length) aside.append(cardChip(`${list.length}`, "plain"));
    if (listed) aside.append(cardChip(`${listed} on Civitai`, "accent"));
    const triggers = section("Trigger words", aside);
    if (!list.length) {
      triggers.body.append(make("span", `font:12.5px ${SANS};color:${CARD_LOOK.muted}`, "None recorded in the file"));
    } else {
      const chips = make("div", "display:flex;flex-wrap:wrap;gap:6px;min-width:0");
      for (const one of list) chips.append(triggerChip(one.word, one.civitai));
      triggers.body.append(chips);
    }
    triggerHost.replaceChildren(triggers.element);
  }

  /**
   * Draw the Civitai card for the state the lookup is in.
   *
   * @returns {void}
   */
  function drawCivitai() {
    releaseVideos();
    civitaiHost.replaceChildren();
    const civitai = entry.civitai;
    if (!civitai || civitai.status === "none" || civitai.status === "loading") return;
    const card = section("Civitai", civitai.status === "found" && civitai.result?.lookedUp
      ? make("span", `flex:none;font:11px ${SANS};color:${CARD_LOOK.muted}`, `Looked up ${timeText(civitai.result.lookedUp)}`)
      : null);
    civitaiHost.append(card.element);
    const line = (text, colour = CARD_LOOK.muted) => make("div", `font:12.5px ${SANS};color:${colour};overflow-wrap:anywhere`, text);
    if (civitai.status === "running") {
      card.body.append(line("Hashing the file and asking Civitai…"));
      if (!civitai.result) return;
    }
    if (civitai.status === "refused" || civitai.status === "failed") {
      card.body.append(line(civitai.message, themeVar("warning")));
      return;
    }
    if (civitai.status === "missing") {
      card.body.append(line("Not found on Civitai", CARD_LOOK.text));
      if (civitai.sha256) {
        card.body.append(make("div", `font:11.5px ${MONO};color:${CARD_LOOK.muted};user-select:text;cursor:text;`
          + "overflow-wrap:anywhere", civitai.sha256));
      }
      return;
    }
    drawCivitaiResult(card.body, civitai.result, civitai.file);
  }

  /**
   * A count in a few characters.
   *
   * @param {number} value - The count.
   * @returns {string} As `950`, `1.2k` or `3.4M`.
   */
  function compactCount(value) {
    const scaled = (number, unit) => `${String(Number(number.toFixed(1)))}${unit}`;
    if (value >= 1e6) return scaled(value / 1e6, "M");
    if (value >= 1e3) return scaled(value / 1e3, "k");
    return String(Math.round(value));
  }

  /**
   * A small capitals label over part of the Civitai card.
   *
   * @param {string} text - The label.
   * @param {HTMLElement} [aside] - Something drawn at its right.
   * @returns {HTMLElement} The label row.
   */
  function subLabel(text, aside) {
    const row = make("div", "display:flex;align-items:center;gap:8px;min-width:0;margin-top:2px");
    row.append(make("span", `flex:1 1 auto;min-width:0;font:650 10px ${SANS};letter-spacing:0.06em;`
      + `text-transform:uppercase;color:${CARD_LOOK.muted}`, text));
    if (aside) row.append(aside);
    return row;
  }

  /**
   * A block of text kept folded under a label, opened and closed by a Show and Hide pill.
   *
   * @param {string} label - The label.
   * @param {string} text - The text, line breaks kept.
   * @returns {HTMLElement} The block.
   */
  function foldBlock(label, text) {
    const holder = make("div", "display:flex;flex-direction:column;gap:4px;min-width:0");
    const toggle = make("button", `flex:none;padding:1px 9px;border-radius:999px;cursor:pointer;font:600 11px ${SANS};`
      + `color:${CARD_LOOK.text};background:${CARD_LOOK.inset};border:1px solid ${CARD_LOOK.edge}`, "Show");
    toggle.type = "button";
    toggle.onmouseenter = () => { toggle.style.borderColor = CARD_LOOK.rule; };
    toggle.onmouseleave = () => { toggle.style.borderColor = CARD_LOOK.edge; };
    const content = make("div", `display:none;padding:8px;border-radius:6px;max-height:18em;overflow:auto;`
      + `white-space:pre-wrap;overflow-wrap:anywhere;user-select:text;background:${CARD_LOOK.inset};`
      + `box-shadow:${CARD_LOOK.well};font:12.5px/1.45 ${SANS};color:${CARD_LOOK.text}`, text);
    toggle.addEventListener("click", (event) => {
      event.stopPropagation();
      const open = content.style.display === "none";
      content.style.display = open ? "block" : "none";
      toggle.textContent = open ? "Hide" : "Show";
    });
    holder.append(subLabel(label, toggle), content);
    return holder;
  }

  /**
   * A row of trigger words that copy themselves when pressed.
   *
   * @param {string[]} words - The words.
   * @returns {HTMLElement} The row.
   */
  function wordChips(words) {
    const chips = make("div", "display:flex;flex-wrap:wrap;gap:6px;min-width:0");
    for (const word of words) chips.append(triggerChip(word, true));
    return chips;
  }

  /**
   * The license terms as one line.
   *
   * @param {object} license - From `readCivitai`.
   * @returns {string} As `Commercial: Image, RentCivit · Derivatives allowed · Credit required`.
   */
  function licenseText(license) {
    const parts = [];
    if (Array.isArray(license.commercial)) {
      parts.push(license.commercial.length ? `Commercial: ${license.commercial.join(", ")}` : "No commercial use");
    }
    if (license.derivatives !== null) parts.push(license.derivatives ? "Derivatives allowed" : "No derivatives");
    if (license.credit !== null) parts.push(license.credit ? "Credit required" : "No credit required");
    return parts.join(" · ");
  }

  /**
   * The model's versions, newest first, the file's own marked, each opening to its words and notes.
   *
   * @param {object} result - From `readCivitai`.
   * @returns {HTMLElement} The list.
   */
  function versionList(result) {
    const list = make("div", "display:flex;flex-direction:column;gap:3px;min-width:0");
    for (const version of result.versions) {
      const own = version.current || (version.name !== "" && version.name === result.versionName);
      const item = make("div", `display:flex;flex-direction:column;gap:6px;min-width:0;padding:5px 8px;border-radius:6px;`
        + `background:${own ? CHIP_TONES.accent.background : CARD_LOOK.inset};border:1px solid ${own ? CARD_LOOK.rule : CARD_LOOK.edge}`);
      const head = make("div", "display:flex;align-items:center;gap:8px;flex-wrap:wrap;min-width:0;cursor:pointer");
      const arrow = make("span", `flex:none;width:10px;font:10px ${SANS};color:${CARD_LOOK.muted}`, "▸");
      head.append(arrow, make("span", `min-width:0;overflow-wrap:anywhere;font:650 12.5px ${SANS};color:${CARD_LOOK.text}`,
        version.name || "Unnamed version"));
      if (own) head.append(cardChip("this file", "accent"));
      if (version.baseModel) head.append(cardChip(version.baseModel, "plain"));
      if (version.published) {
        head.append(make("span", `margin-left:auto;font:11.5px ${SANS};font-variant-numeric:tabular-nums;color:${CARD_LOOK.muted}`,
          dateText(version.published)));
      }
      const detail = make("div", "display:none;flex-direction:column;gap:6px;min-width:0;padding-left:18px");
      detail.append(subLabel("Trigger words"));
      detail.append(version.words.length
        ? wordChips(version.words)
        : make("span", `font:12px ${SANS};color:${CARD_LOOK.muted}`, "None listed on Civitai"));
      if (version.notes) {
        detail.append(subLabel("Notes"), make("div", `padding:8px;border-radius:6px;max-height:14em;overflow:auto;`
          + `white-space:pre-wrap;overflow-wrap:anywhere;user-select:text;background:${CARD_LOOK.inset};`
          + `font:12px/1.45 ${SANS};color:${CARD_LOOK.text}`, version.notes));
      }
      head.addEventListener("click", (event) => {
        event.stopPropagation();
        const open = detail.style.display === "none";
        detail.style.display = open ? "flex" : "none";
        arrow.textContent = open ? "▾" : "▸";
      });
      item.append(head, detail);
      list.append(item);
    }
    return list;
  }

  /**
   * A date the route answered, in the reader's own format and without the time.
   *
   * @param {string} text - An ISO time.
   * @returns {string} The date, or the text as given when it does not read as one.
   */
  function dateText(text) {
    const date = new Date(text);
    return Number.isNaN(date.getTime()) ? text : date.toLocaleDateString();
  }

  /**
   * Draw what Civitai knows about the file: names, creator, figures, tags, terms, words, notes,
   * versions, previews and its page.
   *
   * @param {HTMLElement} body - The card's body.
   * @param {object} result - From `readCivitai`.
   * @param {string} file - The LoRA file, for the preview addresses.
   * @returns {void}
   */
  function drawCivitaiResult(body, result, file) {
    const title = make("div", "display:flex;align-items:baseline;gap:8px;flex-wrap:wrap;min-width:0");
    title.append(make("span", `min-width:0;overflow-wrap:anywhere;font:650 14px ${SANS};color:${CARD_LOOK.title}`,
      result.modelName || "Untitled model"));
    if (result.versionName) {
      title.append(make("span", `min-width:0;overflow-wrap:anywhere;font:12.5px ${SANS};color:${CARD_LOOK.muted}`, result.versionName));
    }
    if (result.creator) {
      title.append(make("span", `min-width:0;overflow-wrap:anywhere;font:12.5px ${SANS};color:${CARD_LOOK.muted}`, `by ${result.creator}`));
    }
    body.append(title);

    const chips = make("div", "display:flex;gap:6px;flex-wrap:wrap;min-width:0");
    if (result.type) chips.append(cardChip(result.type, "plain"));
    if (result.baseModel) chips.append(cardChip(result.baseModel, "accent"));
    if (result.baseModelType) chips.append(cardChip(result.baseModelType, "plain"));
    if (result.nsfw) chips.append(cardChip("NSFW", "warning"));
    if (chips.childElementCount) body.append(chips);

    if (result.stats) {
      const figures = make("div", "display:flex;gap:6px;flex-wrap:wrap;min-width:0");
      for (const [key, word] of [["downloads", "downloads"], ["likes", "likes"], ["dislikes", "dislikes"], ["comments", "comments"]]) {
        const value = result.stats[key];
        if (value === null || value === undefined) continue;
        const chip = cardChip(`${compactCount(value)} ${word}`, "plain");
        chip.title = `${value.toLocaleString()} ${word}`;
        figures.append(chip);
      }
      if (figures.childElementCount) body.append(figures);
    }

    if (result.tags.length) {
      const tags = make("div", "display:flex;gap:4px;flex-wrap:wrap;min-width:0");
      for (const tag of result.tags) {
        tags.append(make("span", `padding:1px 7px;border-radius:999px;font:11px ${SANS};color:${CARD_LOOK.muted};`
          + `background:${CARD_LOOK.inset};border:1px solid ${CARD_LOOK.edge};white-space:nowrap`, tag));
      }
      body.append(tags);
    }

    if (result.newer) {
      const newer = make("div", `padding:5px 9px;border-radius:6px;font:600 12.5px ${SANS};overflow-wrap:anywhere;`
        + `color:${CHIP_TONES.warning.color};background:${CHIP_TONES.warning.background}`);
      newer.textContent = `Newer version on Civitai: ${result.newer}`;
      body.append(newer);
    }

    const grid = make("div", "display:grid;grid-template-columns:fit-content(50%) minmax(0,1fr);gap:4px 14px;"
      + `font:12.5px ${SANS};font-variant-numeric:tabular-nums`);
    if (result.createdAt) {
      grid.append(make("span", `min-width:70px;color:${CARD_LOOK.muted}`, "Published"),
        make("span", `min-width:0;color:${CARD_LOOK.text}`, timeText(result.createdAt)));
    }
    const terms = result.license ? licenseText(result.license) : "";
    if (terms) {
      grid.append(make("span", `min-width:70px;color:${CARD_LOOK.muted}`, "License"),
        make("span", `min-width:0;overflow-wrap:anywhere;color:${CARD_LOOK.text}`, terms));
    }
    if (result.sha256) {
      grid.append(make("span", `min-width:70px;color:${CARD_LOOK.muted}`, "SHA256"),
        make("span", `min-width:0;overflow-wrap:anywhere;user-select:text;font:11.5px ${MONO};color:${CARD_LOOK.text}`, result.sha256));
    }
    if (grid.childElementCount) body.append(grid);

    body.append(subLabel("Trigger words", result.words.length ? cardChip(`${result.words.length}`, "plain") : null));
    body.append(result.words.length
      ? wordChips(result.words)
      : make("span", `font:12.5px ${SANS};color:${CARD_LOOK.muted}`, "None listed on Civitai"));

    if (result.modelDescription) body.append(foldBlock("About this model", result.modelDescription));
    if (result.description) body.append(foldBlock("Version notes", result.description));

    if (result.versions.length) {
      body.append(subLabel("Versions", cardChip(`${result.versions.length}`, "plain")), versionList(result));
    }

    if (result.images.length) body.append(previewStrip(result, file));

    if (result.page) {
      const link = document.createElement("a");
      link.textContent = "Open on Civitai";
      link.href = result.page;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.style.cssText = `align-self:flex-start;padding:4px 11px;border-radius:999px;text-decoration:none;`
        + `font:600 12px ${SANS};color:${CARD_LOOK.title};background:${CARD_LOOK.inset};border:1px solid ${CARD_LOOK.edge}`;
      link.onmouseenter = () => { link.style.borderColor = CARD_LOOK.rule; };
      link.onmouseleave = () => { link.style.borderColor = CARD_LOOK.edge; };
      body.append(link);
    }
  }

  /**
   * The preview thumbnails, a clip playing under the pointer, and a larger view of the one pressed.
   *
   * @param {object} result - From `readCivitai`.
   * @param {string} file - The LoRA file.
   * @returns {HTMLElement} The strip and its view.
   */
  function previewStrip(result, file) {
    const holder = make("div", "display:flex;flex-direction:column;gap:6px;min-width:0");
    const strip = make("div", "display:flex;flex-wrap:wrap;gap:6px;min-width:0");
    const view = make("div", "display:none;justify-content:center;min-width:0;border-radius:6px;overflow:hidden;"
      + `background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well}`);
    holder.append(strip, view);
    let revealed = !result.nsfw;
    let shown = -1;
    const tiles = [];

    const closeView = () => {
      for (const video of view.querySelectorAll("video")) releaseVideo(video);
      view.replaceChildren();
      view.style.display = "none";
      shown = -1;
    };

    for (const image of result.images) {
      const ratio = image.width && image.height ? image.width / image.height : 1;
      const width = Math.round(Math.min(220, Math.max(60, PREVIEW_HEIGHT * ratio)));
      const tile = make("div", `position:relative;flex:0 1 ${width}px;min-width:48px;height:${PREVIEW_HEIGHT}px;`
        + `border-radius:6px;overflow:hidden;cursor:pointer;background:${CARD_LOOK.inset};border:1px solid ${CARD_LOOK.edge}`);
      tile.title = revealed ? (image.clip ? "Hover plays, click enlarges" : "Click enlarges") : "Marked NSFW. Click to show";
      const still = document.createElement("img");
      still.alt = "";
      still.draggable = false;
      still.decoding = "async";
      still.style.cssText = "position:absolute;inset:0;width:100%;height:100%;object-fit:cover;"
        + (revealed ? "" : "filter:blur(14px)");
      still.addEventListener("error", () => tile.remove());
      still.src = previewUrl(file, image.index);
      tile.append(still);
      if (image.clip) {
        const badge = cardChip("clip", "plain");
        badge.style.cssText += ";position:absolute;left:4px;bottom:4px;pointer-events:none";
        tile.append(badge);
      }
      let timer = 0;
      let hovered = null;
      tile.onmouseenter = () => {
        tile.style.borderColor = CARD_LOOK.rule;
        if (!image.clip || !revealed) return;
        clearTimeout(timer);
        timer = setTimeout(() => {
          if (!tile.isConnected || hovered) return;
          hovered = loopingVideo(previewUrl(file, image.index, true),
            "position:absolute;inset:0;width:100%;height:100%;object-fit:cover;pointer-events:none");
          tile.insertBefore(hovered, still.nextSibling);
        }, HOVER_PLAY_MS);
      };
      tile.onmouseleave = () => {
        tile.style.borderColor = CARD_LOOK.edge;
        clearTimeout(timer);
        if (hovered) releaseVideo(hovered);
        hovered = null;
      };
      tile.addEventListener("click", (event) => {
        event.stopPropagation();
        if (!revealed) {
          revealed = true;
          for (const one of tiles) {
            one.still.style.filter = "";
            one.tile.title = one.image.clip ? "Hover plays, click enlarges" : "Click enlarges";
          }
          return;
        }
        if (shown === image.index) {
          closeView();
          return;
        }
        closeView();
        shown = image.index;
        const css = `display:block;max-width:100%;max-height:${VIEW_HEIGHT}px;object-fit:contain;cursor:pointer`;
        let large;
        if (image.clip) {
          large = loopingVideo(previewUrl(file, image.index, true), css);
          large.controls = true;
        } else {
          large = document.createElement("img");
          large.alt = "";
          large.style.cssText = css;
          large.src = previewUrl(file, image.index);
          large.addEventListener("click", closeView);
        }
        view.append(large);
        view.style.display = "flex";
      });
      tiles.push({ tile, still, image });
      strip.append(tile);
    }
    return holder;
  }

  /**
   * Draw the title, the badge and the shown tab for the row as it stands.
   *
   * @returns {void}
   */
  function drawTitle() {
    const state = rowState();
    const named = state ? rowName(state.node, entry.row) : null;
    const file = state?.file && state.file !== EMPTY ? stem(state.file) : "";
    win.setTitle(named ?? (file || `LoRA ${entry.row}`));
    win.setBadge(`LoRA info · row ${entry.row}`);
  }

  /**
   * Read the row again and draw whatever changed.
   *
   * @returns {void}
   */
  entry.refresh = () => {
    if (entry.closed) return;
    const state = rowState();
    if (!state) {
      if (!graphLoading()) entry.close();
      return;
    }
    drawTitle();
    const text = String(state.curve?.value ?? "");
    if (text !== entry.seen) {
      entry.seen = text;
      entry.editor?.handlePointsChanged();
    }
    const look = [text, parkedCurve(state.node, entry.row), state.weight,
      widgetOf(state.node, AXIS_WIDGET)?.value ?? ""].join("\u0000");
    if (look !== entry.drawn) drawCurveState();
    if (entry.blocksDrawn !== null && entry.blocksDrawn === state.file) {
      const blockLook = [String(state.blocks?.value ?? ""), parkedBlocks(state.node, entry.row), state.weight].join("\u0000");
      if (blockLook !== entry.blocksSeen) syncBlocks();
    }
    if (entry.tab === "overview") loadInfo();
    else if (entry.tab === "blocks") loadBlocks();
  };

  /**
   * Point the window at another row.
   *
   * @param {number} row - The row number, from one.
   * @returns {void}
   */
  entry.useRow = (row) => {
    entry.row = Number.isFinite(row) && row > 0 ? row : 1;
    entry.seen = null;
    entry.infoFor = null;
    entry.drawn = null;
    entry.blocksFor = null;
    entry.blocksSeen = null;
    blocksMessage("");
    buildEditor();
    entry.refresh();
  };

  /**
   * Show one tab.
   *
   * @param {string} id - `overview`, `curve` or `blocks`.
   * @returns {void}
   */
  entry.show = (id) => {
    entry.tab = tabOf(id);
    tabs.show(entry.tab);
    overview.style.display = entry.tab === "overview" ? "flex" : "none";
    curvePane.style.display = entry.tab === "curve" ? "flex" : "none";
    blocksPane.style.display = entry.tab === "blocks" ? "flex" : "none";
    // Preview clips pause while another tab is on show.
    for (const video of playing) {
      if (entry.tab !== "overview") video.pause();
      else {
        video.play().catch((error) => {
          if (error?.name !== "AbortError") console.error(`[${LOG_NAME}] A preview clip would not resume:`, error);
        });
      }
    }
    if (entry.tab === "overview") loadInfo();
    else if (entry.tab === "blocks") {
      loadBlocks();
      for (const bar of entry.bars) bar.editor.schedulePaint();
    } else entry.editor?.schedulePaint();
  };

  /**
   * Take the window down and forget it.
   *
   * @returns {void}
   */
  entry.close = () => {
    if (entry.closed) return;
    entry.closed = true;
    clearInterval(entry.timer);
    presetWatch?.disconnect();
    blockPresetWatch?.disconnect();
    releaseVideos();
    disposeBlockEditors();
    try {
      entry.editor?.dispose();
    } catch (error) {
      console.error(`[${LOG_NAME}] Failed to release the curve editor:`, error);
    }
    win.dispose();
    if (WINDOWS.get(key) === entry) WINDOWS.delete(key);
  };

  // Reads the row again while the window is open, which follows an undo or a change made on the node.
  entry.timer = setInterval(() => {
    if (!win.isOpen() || document.hidden) return;
    try {
      entry.refresh();
    } catch (error) {
      console.error(`[${LOG_NAME}] Failed to read the row again:`, error);
    }
  }, WATCH_MS);

  return entry;
}
