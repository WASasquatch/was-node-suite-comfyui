/**
 * The Conditioning Stem Builder window: the stem library and the readable files beside the
 * prompt as blocks. Stems are dragged in, moved and blended; files dropped on typed text become
 * its references. The prompt widget holds all of its state.
 */

import { api } from "../../../scripts/api.js";
import { app } from "../../../scripts/app.js";
import {
  DRAG_TYPE as FILE_TYPE, carriesFiles, createAssetBrowser, kindOf as fileKind, thumbnailUrl,
} from "./asset_browser.mjs";
import { CARD_LOOK, CHIP_TONES, cardChip, cardRule } from "./card.mjs";
import { createFloatingWindow } from "./floating_window.mjs";
import { emphasisEditor, presetOf, summaryOf } from "./stem_emphasis.mjs";
import {
  FIELD, FLOATING_PANEL, LOOK, SANS, SCROLLBARS, SELECTED_FILL, STRONG_BORDER, button, createSplitter, el,
} from "./window_kit.mjs";

/** CSS of a block's weight, boost and curve controls. */
const EMPHASIS_FIELD = `${FIELD};flex:0 0 auto;padding:3px 6px;text-align:right`;

const WINDOW_NAME = "Conditioning Stem Builder";
const STORAGE_KEY = "was.conditioning_stems.window";
const SIDE_KEY = "was.conditioning_stems.side";
const OPENED_KEY = "was.conditioning_stems.opened";
const TAB_KEY = "was.conditioning_stems.tab";

// Where whole prompts are kept as templates, inside the user's ComfyUI data folder.
const TEMPLATE_DIR = "was-node-suite/stem_templates";
const TEMPLATE_EXT = ".txt";

// How long a button waits for the second press that confirms a replace or a delete, in ms.
const CONFIRM_MS = 3000;

// The most reference files one block carries: nine pictures, three clips and three sounds.
const MAX_FILES = 15;

// A file tile's picture in the Files tab, and a reference's picture on a block, in CSS pixels.
const TILE_WIDTH = 84;
const TILE_HEIGHT = 64;
const REFERENCE_EDGE = 40;

// What the prompt calls each kind of reference, and the glyph drawn for one with no picture.
const REFERENCE_NAMES = { picture: "Picture", clip: "Video", sound: "Audio" };
const REFERENCE_GLYPHS = { clip: "▶", sound: "♪" };

// The folder and name a block is first saved under when a reference lands on it unnamed.
const NEW_KEYS = { picture: "subjects/New subject", clip: "subjects/New subject", sound: "sound/New sound" };

// The window's size when first opened and the least it may be dragged to, in CSS pixels.
const WIDTH = 980;
const HEIGHT = 640;
const MIN_WIDTH = 560;
const MIN_HEIGHT = 360;

// The library column's width: as opened, and the range it may be dragged across.
const SIDE_WIDTH = 280;
const SIDE_MIN = 180;
const SIDE_MAX = 520;

// What a drag carries: a stem's key from the library, or the index of a block being moved.
const STEM_TYPE = "application/x-was-stem";
const BLOCK_TYPE = "application/x-was-stem-block";
const TEMPLATE_TYPE = "application/x-was-stem-template";

// The most blocks a template's preview strip draws.
const PREVIEW_BLOCKS = 24;

// The share of a stem block's width, at each side, that takes a drop as a blend.
const BLEND_EDGE = 0.3;

// How many folders are offered under a name being typed, and the tallest their list grows.
const FOLDER_OFFERS = 12;
const FOLDER_OFFERS_HEIGHT = 220;

// The window's icon: three stacked blocks, in a 24 unit box.
const ICON = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" '
  + 'stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="4" rx="1.5"/>'
  + '<rect x="3" y="10" width="8" height="4" rx="1.5"/><rect x="13" y="10" width="8" height="4" rx="1.5"/>'
  + '<rect x="3" y="16" width="18" height="4" rx="1.5"/></svg>';

// One window per builder node.
const open = new Map();

/**
 * A value kept in the browser between sessions.
 *
 * @param {string} key - Its name.
 * @param {*} fallback - What is answered when nothing usable is kept.
 * @returns {*} The kept value.
 */
function kept(key, fallback) {
  try {
    const raw = window.localStorage.getItem(key);
    return raw === null ? fallback : JSON.parse(raw);
  } catch (error) {
    return fallback;
  }
}

/**
 * Keep a value in the browser.
 *
 * @param {string} key - Its name.
 * @param {*} value - What to keep.
 * @returns {void}
 */
function keep(key, value) {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch (error) {
    // A browser that refuses storage keeps the default next time.
  }
}

/**
 * A stem's name without its folder.
 *
 * @param {string} key - The stem's key.
 * @returns {string} The last part of the key.
 */
function leaf(key) {
  return String(key).slice(String(key).lastIndexOf("/") + 1);
}

/**
 * A stem's folder, or empty for one at the top of the library.
 *
 * @param {string} key - The stem's key.
 * @returns {string} The key without its last part.
 */
function folderOf(key) {
  const at = String(key).lastIndexOf("/");
  return at < 0 ? "" : String(key).slice(0, at);
}

/**
 * One segment of a joined toolbar.
 *
 * @param {string} label - The words on it.
 * @param {string} hint - Its tooltip.
 * @param {(event: Event) => void} onPress - Called when pressed.
 * @param {string} [logName] - The name errors are logged under.
 * @returns {HTMLButtonElement} The segment.
 */
export function segment(label, hint, onPress, logName = WINDOW_NAME) {
  const press = el("button", "flex:1 1 0;min-width:0;display:flex;align-items:center;justify-content:center;gap:5px;"
    + "height:28px;padding:0 10px;border:none;margin:0;cursor:pointer;background:transparent;"
    + `color:${CARD_LOOK.text};font:600 11.5px/1 ${SANS};white-space:nowrap;overflow:hidden;text-overflow:ellipsis`,
  label);
  press.type = "button";
  press.title = hint;
  press.tone = CARD_LOOK.text;
  press.addEventListener("mouseenter", () => {
    if (!press.on) press.style.background = `color-mix(in srgb, ${CARD_LOOK.text} 8%, transparent)`;
  });
  press.addEventListener("mouseleave", () => {
    if (!press.on) press.style.background = "transparent";
  });
  press.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    try {
      onPress(event);
    } catch (error) {
      console.error(`[${logName}] ${label} failed:`, error);
    }
  });
  return press;
}

/**
 * Show a segment as chosen, or at rest, in a chip tone.
 *
 * @param {HTMLButtonElement} press - The segment.
 * @param {boolean} on - Whether it is chosen.
 * @param {string} [tone] - A key of `CHIP_TONES`.
 * @returns {void}
 */
export function setSegment(press, on, tone = "accent") {
  const look = CHIP_TONES[tone] ?? CHIP_TONES.accent;
  press.on = on;
  press.style.background = on ? look.background : "transparent";
  press.style.color = on ? look.color : press.tone;
}

/**
 * Segments joined into one bar in an inset well, with hairlines between them.
 *
 * @param {HTMLElement[]} parts - The segments, or a field taking the first place.
 * @param {number} [grow] - The bar's share of its row.
 * @returns {HTMLElement} The bar.
 */
export function segmentGroup(parts, grow = 1) {
  const group = el("div", `flex:${grow} 1 0;min-width:0;display:flex;align-items:stretch;border-radius:7px;`
    + `overflow:hidden;background:${CARD_LOOK.inset};border:1px solid ${CARD_LOOK.edge};box-shadow:${CARD_LOOK.shine}`);
  parts.forEach((part, index) => {
    if (index) group.append(el("span", `flex:none;width:1px;background:${CARD_LOOK.edge}`));
    group.append(part);
  });
  return group;
}

/**
 * A text field sunk into a toolbar well.
 *
 * @param {string} placeholder - What it shows when empty.
 * @param {string} hint - Its tooltip.
 * @returns {HTMLInputElement} The field.
 */
function wellField(placeholder, hint) {
  const box = el("input", `flex:3 1 0;min-width:0;height:28px;box-sizing:border-box;padding:0 10px;border:none;`
    + `outline:none;background:transparent;box-shadow:${CARD_LOOK.well};color:${CARD_LOOK.text};font:13px ${SANS}`);
  box.placeholder = placeholder;
  box.title = hint;
  return box;
}

/**
 * A strip of a prompt's blocks, one coloured segment per block in its kind's colour.
 *
 * @param {object[]} blocks - The blocks, in order.
 * @param {(block: object) => string} colourOf - A block's colour.
 * @returns {HTMLElement} The strip.
 */
function blockStrip(blocks, colourOf) {
  const strip = el("div", `display:flex;gap:2px;height:6px;min-width:0;border-radius:3px;overflow:hidden;`
    + `background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well}`);
  for (const block of blocks.slice(0, PREVIEW_BLOCKS)) {
    const weight = block.type === "text" || block.type === "save" ? Math.min(4, 1 + String(block.text).length / 160) : 1;
    strip.append(el("span", `flex:${weight.toFixed(2)} 1 0;min-width:3px;background:${colourOf(block)}`));
  }
  return strip;
}

/**
 * A template name made safe to keep: folders split by `/`, unsafe characters dropped.
 *
 * @param {string} name - The name as typed, such as `dialogue/Two at a table`.
 * @returns {string} The cleaned name without its extension, or empty when nothing usable is left.
 */
function templateName(name) {
  return String(name ?? "").replace(/\\/g, "/").split("/")
    .map((part) => part.replace(/[<>:"|?*\x00-\x1f]/g, "").trim())
    .filter((part) => part && part !== "." && part !== "..")
    .join("/")
    .replace(new RegExp(`\\${TEMPLATE_EXT}$`, "i"), "");
}

/**
 * The user data address of a template.
 *
 * @param {string} name - The cleaned name.
 * @returns {string} The request path.
 */
function templateUrl(name) {
  return `/userdata/${encodeURIComponent(`${TEMPLATE_DIR}/${name}${TEMPLATE_EXT}`)}`;
}

/**
 * The names of the saved templates.
 *
 * @returns {Promise<string[]>} Their names without the extension, sorted.
 */
async function listTemplates() {
  const response = await api.fetchApi(`/userdata?dir=${encodeURIComponent(TEMPLATE_DIR)}&recurse=true&split=false`);
  if (response.status === 404) return [];
  if (!response.ok) throw new Error(`listing templates failed with ${response.status}`);
  const files = await response.json();
  return (Array.isArray(files) ? files : [])
    .map((file) => String(file).replace(/\\/g, "/"))
    .filter((file) => file.toLowerCase().endsWith(TEMPLATE_EXT))
    .map((file) => file.slice(0, -TEMPLATE_EXT.length))
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" }));
}

/**
 * A template's prompt text.
 *
 * @param {string} name - Its name.
 * @returns {Promise<string>} The text.
 */
async function readTemplate(name) {
  const response = await api.fetchApi(templateUrl(name));
  if (!response.ok) throw new Error(`reading template ${name} failed with ${response.status}`);
  return response.text();
}

/**
 * Keep a prompt as a template, replacing one of the same name.
 *
 * @param {string} name - Its name.
 * @param {string} text - The prompt text.
 * @returns {Promise<void>}
 */
async function writeTemplate(name, text) {
  const response = await api.fetchApi(`${templateUrl(name)}?overwrite=true`, { method: "POST", body: text });
  if (!response.ok) throw new Error(`saving template ${name} failed with ${response.status}`);
}

/**
 * Remove a template.
 *
 * @param {string} name - Its name.
 * @returns {Promise<void>}
 */
async function deleteTemplate(name) {
  const response = await api.fetchApi(templateUrl(name), { method: "DELETE" });
  if (!response.ok && response.status !== 404) throw new Error(`deleting template ${name} failed with ${response.status}`);
}

/**
 * The builder's library column and block lane, for a window or a tab to hold.
 *
 * @param {object} options - What the builder works on.
 * @param {() => object[]} options.read - The prompt as blocks.
 * @param {(blocks: object[]) => void} options.commit - Writes blocks back as the prompt.
 * @param {() => string} options.text - The prompt as it is held.
 * @param {(text: string) => object[]} options.parse - A prompt's text as blocks.
 * @param {() => string[]} options.library - The keys of the stems the library holds.
 * @param {(key: string) => string} options.kindOf - The kind a key's top folder names.
 * @param {Object<string, string>} options.colours - A colour for each kind, and for `text`.
 * @param {string} options.logName - The name errors are logged under.
 * @param {HTMLElement[]} [options.tools] - Controls placed at the start of the lane's bar.
 * @returns {{element: HTMLElement, refresh: () => void, dispose: () => void}} The builder.
 */
export function createStemBuilder({ read, commit, text, parse, library, kindOf, colours, logName, tools = [] }) {
  let disposed = false;
  let search = "";
  let sideWidth = Math.max(SIDE_MIN, Math.min(SIDE_MAX, Number(kept(SIDE_KEY, SIDE_WIDTH)) || SIDE_WIDTH));
  const opened = new Set(Array.isArray(kept(OPENED_KEY, [])) ? kept(OPENED_KEY, []) : []);

  const root = el("div", "display:flex;flex-direction:row;flex:1 1 auto;width:100%;height:100%;min-width:0;min-height:0;"
    + `box-sizing:border-box;background:${LOOK.body};font:13px ${SANS};color:${LOOK.text}`);

  // ---------------------------------------------------------------------------- library
  const side = el("div", "flex:0 0 auto;display:flex;flex-direction:column;min-width:0;min-height:0;gap:9px;"
    + `margin:10px 4px 10px 10px;padding:9px;box-sizing:border-box;border-radius:8px;background:${CARD_LOOK.surface};`
    + `border:1px solid ${CARD_LOOK.edge};box-shadow:${CARD_LOOK.shine}`);
  /**
   * A list's summary line: figures in the title colour over the card's rule.
   *
   * @returns {{element: HTMLElement, set: (text: string) => void}} The line.
   */
  const summaryLine = () => {
    const holder = el("div", "flex:0 0 auto;display:flex;flex-direction:column;gap:5px;min-width:0");
    const words = el("div", `min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;`
      + `font:650 11px ${SANS};letter-spacing:0.05em;text-transform:uppercase;color:${CARD_LOOK.title}`);
    holder.append(words, cardRule());
    return { element: holder, set: (text) => { words.textContent = text; } };
  };
  const searchBox = wellField("Search stems", "Search the stem library by name or folder");
  searchBox.type = "search";
  searchBox.addEventListener("input", () => {
    search = searchBox.value.trim().toLowerCase();
    drawLibrary();
  });
  const sideHead = segmentGroup([searchBox, segment("↻", "Read the stem library again", () => refreshLibrary(), logName)]);
  sideHead.style.flex = "0 0 auto";
  const countLine = summaryLine();
  const count = { set textContent(text) { countLine.set(text); } };
  const tree = el("div", `flex:1 1 auto;min-height:0;overflow-y:auto;display:flex;flex-direction:column;gap:5px;`
    + `padding-right:4px;${SCROLLBARS}`);
  const stemsPane = el("div", "flex:1 1 auto;display:flex;flex-direction:column;min-width:0;min-height:0;gap:8px");
  stemsPane.append(sideHead, countLine.element, tree);

  // The files the pack may read, dragged onto a block as its references.
  const browser = createAssetBrowser({
    logName, roles: [], acceptFiles: true, thumbWidth: TILE_WIDTH, thumbHeight: TILE_HEIGHT,
  });
  const filesPane = el("div", `flex:1 1 auto;min-width:0;min-height:0;border-radius:8px;overflow:hidden;`
    + `border:1px solid ${CARD_LOOK.edge};background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well}`);
  filesPane.append(browser.element);

  // Whole prompts kept by name, loaded back as blocks.
  const templateBox = wellField("folder/name", "Template name; / makes folders");
  const saveTemplate = segment("Save", "Keep the whole prompt as a template under this name", () => keepTemplate(), logName);
  saveTemplate.style.flex = "0 0 auto";
  templateBox.addEventListener("keydown", (event) => {
    if (event.key === "Enter") keepTemplate();
  });
  const templateHead = segmentGroup([templateBox, saveTemplate,
    segment("↻", "Read the templates again", () => refreshTemplates(), logName)]);
  templateHead.style.flex = "0 0 auto";
  const templateLine = summaryLine();
  const templateCount = { set textContent(text) { templateLine.set(text); } };
  const templateList = el("div", `flex:1 1 auto;min-height:0;overflow-y:auto;display:flex;flex-direction:column;gap:7px;`
    + `padding:2px 4px 2px 0;${SCROLLBARS}`);
  const templatesPane = el("div", "flex:1 1 auto;display:flex;flex-direction:column;min-width:0;min-height:0;gap:8px");
  templatesPane.append(templateHead, templateLine.element, templateList);
  let templates = [];
  const templateBlocks = new Map();
  let templatesRead = false;
  let pending = { name: "", action: "", until: 0 };

  const tabButtons = new Map();
  /**
   * Show one of the column's three lists.
   *
   * @param {string} id - `stems`, `templates` or `files`.
   * @returns {void}
   */
  const showTab = (id) => {
    const chosen = ["files", "templates"].includes(id) ? id : "stems";
    stemsPane.style.display = chosen === "stems" ? "flex" : "none";
    templatesPane.style.display = chosen === "templates" ? "flex" : "none";
    filesPane.style.display = chosen === "files" ? "block" : "none";
    if (chosen === "templates" && !templatesRead) refreshTemplates();
    for (const [name, tab] of tabButtons) setSegment(tab, name === chosen);
    keep(TAB_KEY, chosen);
  };
  for (const [id, label, hint] of [
    ["stems", "Stems", "Saved stems by folder"],
    ["templates", "Templates", "Whole prompts kept by name, to load back as blocks"],
    ["files", "Files", "Pictures, clips and sounds to drop on a block as references"],
  ]) {
    const tab = segment(label, hint, () => showTab(id), logName);
    tab.tone = CARD_LOOK.muted;
    tabButtons.set(id, tab);
  }
  const tabs = segmentGroup([...tabButtons.values()]);
  tabs.style.flex = "0 0 auto";
  side.append(tabs, stemsPane, templatesPane, filesPane);
  showTab(kept(TAB_KEY, "stems"));

  const splitter = createSplitter(() => "x", (delta) => {
    sideWidth = Math.max(SIDE_MIN, Math.min(SIDE_MAX, sideWidth + delta));
    side.style.width = `${sideWidth}px`;
  }, () => keep(SIDE_KEY, sideWidth));

  // ----------------------------------------------------------------------------- prompt
  const main = el("div", "flex:1 1 0;display:flex;flex-direction:column;min-width:0;min-height:0;gap:8px;"
    + "padding:10px 10px 10px 4px;box-sizing:border-box");
  const bar = el("div", "display:flex;align-items:center;gap:8px;min-width:0;flex:0 0 auto");
  const summary = el("div", `flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;`
    + `font:650 11px ${SANS};letter-spacing:0.05em;text-transform:uppercase;color:${CARD_LOOK.title}`);
  const addText = segmentGroup([segment("+ Text", "Add a block of typed text at the end, encoded when the node runs",
    () => commit([...read(), { type: "text", key: "", text: "new text" }]), logName)], 0);
  const clearAll = segment("Clear", "Remove every block from the prompt", () => commit([]), logName);
  clearAll.tone = LOOK.danger;
  clearAll.style.color = LOOK.danger;
  const clearGroup = segmentGroup([clearAll], 0);
  addText.style.flex = "0 0 auto";
  clearGroup.style.flex = "0 0 auto";
  bar.append(...tools, addText, summary, clearGroup);
  const lane = el("div", `flex:1 1 auto;min-height:0;overflow-y:auto;display:flex;flex-direction:column;`
    + `padding:4px 6px 12px 2px;${SCROLLBARS}`);
  main.append(bar, lane);
  root.append(side, splitter.element, main);
  side.style.width = `${sideWidth}px`;

  // ------------------------------------------------------------------------------ drags
  /**
   * What a drag event carries, if it is one of this window's.
   *
   * @param {DragEvent} event - The event.
   * @returns {boolean} Whether it carries a stem or a block.
   */
  const ours = (event) => {
    const types = Array.from(event.dataTransfer?.types ?? []);
    return types.includes(STEM_TYPE) || types.includes(BLOCK_TYPE) || types.includes(TEMPLATE_TYPE);
  };

  /**
   * Whether a drag carries a template.
   *
   * @param {DragEvent} event - The event.
   * @returns {boolean} True for a template from the Templates tab.
   */
  const carriesTemplate = (event) => Array.from(event.dataTransfer?.types ?? []).includes(TEMPLATE_TYPE);

  /**
   * The stem key or block index a drop delivers.
   *
   * @param {DragEvent} event - The drop.
   * @returns {{key: string, from: number}} `key` for a library stem, `from` for a moved block, -1 otherwise.
   */
  const carried = (event) => {
    const key = event.dataTransfer.getData(STEM_TYPE);
    const from = event.dataTransfer.getData(BLOCK_TYPE);
    return { key: key || "", from: from === "" ? -1 : Number(from) };
  };

  /**
   * Put what was dropped at a position in the prompt.
   *
   * @param {DragEvent} event - The drop.
   * @param {number} index - The position, counted in blocks before the move.
   * @returns {void}
   */
  const placeAt = (event, index) => {
    const template = event.dataTransfer.getData(TEMPLATE_TYPE);
    if (template) {
      placeTemplate(template, index);
      return;
    }
    const { key, from } = carried(event);
    const blocks = read();
    if (from >= 0 && from < blocks.length) {
      const [moved] = blocks.splice(from, 1);
      blocks.splice(from < index ? index - 1 : index, 0, moved);
      commit(blocks);
    } else if (key) {
      blocks.splice(index, 0, { type: "stem", key, text: "", weight: 1 });
      commit(blocks);
    }
  };

  /**
   * Turn a stem block and what was dropped on its side into a blend.
   *
   * @param {DragEvent} event - The drop.
   * @param {number} index - The stem block dropped on.
   * @param {boolean} before - Whether the dropped stem goes first.
   * @returns {void}
   */
  const blendAt = (event, index, before) => {
    const { key, from } = carried(event);
    const blocks = read();
    const target = blocks[index];
    const moved = from >= 0 && from < blocks.length ? blocks[from] : null;
    const other = moved?.type === "stem" ? moved.key : key;
    if (!target || target.type !== "stem" || !other || from === index) return;
    blocks[index] = {
      type: "blend", key: before ? other : target.key, second: before ? target.key : other, text: "", weight: 0.5,
    };
    if (moved) blocks.splice(from, 1);
    commit(blocks);
  };

  /**
   * The strip between two blocks that a drop lands in.
   *
   * @param {number} index - The position a drop here takes.
   * @param {boolean} last - Whether it is the strip under the final block, which fills the rest.
   * @returns {HTMLElement} The strip.
   */
  const gap = (index, last) => {
    const strip = el("div", `flex:${last ? "1 0 46px" : "0 0 10px"};display:flex;flex-direction:column;`
      + "box-sizing:border-box;transition:flex-basis 90ms");
    // The place a drop takes, drawn inset like a block so it never touches its neighbours.
    const slot = el("div", "flex:0 0 34px;margin:6px 0;border-radius:8px;box-sizing:border-box;display:none;"
      + `align-items:center;justify-content:center;font:600 11px ${SANS};letter-spacing:0.05em;`
      + `text-transform:uppercase;color:${CARD_LOOK.title};pointer-events:none`);
    strip.append(slot);
    strip.lit = (on, words = "") => {
      const resting = last && strip.resting;
      slot.style.display = on || resting ? "flex" : "none";
      slot.style.background = on ? SELECTED_FILL : "transparent";
      slot.style.border = on ? `1px dashed ${LOOK.accent}` : `1px dashed ${CARD_LOOK.edge}`;
      slot.style.boxShadow = on ? CARD_LOOK.shine : "none";
      slot.style.color = on ? CARD_LOOK.title : CARD_LOOK.muted;
      slot.textContent = on ? words : resting || "";
      if (!last) strip.style.flexBasis = on ? "46px" : "10px";
    };
    gaps[index] = strip;
    strip.addEventListener("dragover", (event) => {
      if (!ours(event)) return;
      event.preventDefault();
      event.stopPropagation();
      lightGap(index, event);
    });
    strip.addEventListener("drop", (event) => {
      if (!ours(event)) return;
      event.preventDefault();
      event.stopPropagation();
      lightGap(-1);
      placeAt(event, index);
    });
    return strip;
  };

  // The strips of the current draw, by the position each takes, and the one lit.
  let gaps = [];
  let cards = [];
  let litGap = -1;

  /**
   * Light the strip a drop would land in, and only that one.
   *
   * @param {number} index - Its position, or -1 for none.
   * @param {DragEvent} [event] - The drag, which names what is being placed.
   * @returns {void}
   */
  const lightGap = (index, event) => {
    if (litGap === index) return;
    gaps[litGap]?.lit(false);
    litGap = index;
    if (index < 0) return;
    const types = Array.from(event?.dataTransfer?.types ?? []);
    const words = types.includes(TEMPLATE_TYPE) ? "Insert template here"
      : types.includes(BLOCK_TYPE) ? "Move here" : "Place stem here";
    gaps[index]?.lit(true, words);
  };

  /**
   * The position a drop at a height in the lane lands in: before the first block whose middle is below it.
   *
   * @param {number} y - The pointer's height on the page.
   * @returns {number} The position.
   */
  const positionAt = (y) => {
    const below = cards.findIndex((each) => {
      const box = each.getBoundingClientRect();
      return y < box.top + box.height / 2;
    });
    return below < 0 ? cards.length : below;
  };

  // A drop anywhere in the lane lands at the nearest position between blocks.
  lane.addEventListener("dragover", (event) => {
    if (!ours(event)) return;
    event.preventDefault();
    lightGap(positionAt(event.clientY), event);
  });
  lane.addEventListener("dragleave", (event) => {
    if (!lane.contains(event.relatedTarget)) lightGap(-1);
  });
  lane.addEventListener("drop", (event) => {
    if (!ours(event)) return;
    event.preventDefault();
    const index = positionAt(event.clientY);
    lightGap(-1);
    placeAt(event, index);
  });

  // A template dragged over the window may also take the whole prompt's place.
  const replaceZone = el("div", "flex:0 0 auto;display:none;align-items:center;justify-content:center;gap:8px;"
    + `height:44px;border-radius:8px;box-sizing:border-box;font:650 12px ${SANS};letter-spacing:0.05em;`
    + `text-transform:uppercase;color:${LOOK.danger};border:1px dashed ${LOOK.danger};`
    + `background:color-mix(in srgb, ${LOOK.danger} 8%, transparent)`, "Drop here to replace the whole prompt");
  main.insertBefore(replaceZone, lane);
  const zoneLit = (on) => {
    replaceZone.style.background = `color-mix(in srgb, ${LOOK.danger} ${on ? 22 : 8}%, transparent)`;
    replaceZone.style.borderStyle = on ? "solid" : "dashed";
  };
  replaceZone.addEventListener("dragover", (event) => {
    if (!carriesTemplate(event)) return;
    event.preventDefault();
    lightGap(-1);
    zoneLit(true);
  });
  replaceZone.addEventListener("dragleave", () => zoneLit(false));
  replaceZone.addEventListener("drop", (event) => {
    if (!carriesTemplate(event)) return;
    event.preventDefault();
    zoneLit(false);
    placeTemplate(event.dataTransfer.getData(TEMPLATE_TYPE), -1);
  });
  /**
   * Show the replace strip while a template is being dragged.
   *
   * @param {boolean} on - Whether a template drag is under way.
   * @returns {void}
   */
  const templateDragging = (on) => {
    replaceZone.style.display = on ? "flex" : "none";
    zoneLit(false);
    if (!on) lightGap(-1);
  };

  // ------------------------------------------------------------------------- references
  /**
   * Whether a drag carries a file from the Files tab or from outside the page.
   *
   * @param {DragEvent} event - The event.
   * @returns {boolean} Whether a block of text can take it as a reference.
   */
  const carriesReference = (event) => Array.from(event.dataTransfer?.types ?? []).includes(FILE_TYPE)
    || carriesFiles(event);

  /**
   * A name no stem or block has yet, for a block a reference lands on unnamed.
   *
   * @param {string} label - The reference's file label.
   * @param {object[]} blocks - Every block.
   * @returns {string} The key, as `subjects/New subject 2`.
   */
  const freshKey = (label, blocks) => {
    const base = NEW_KEYS[fileKind({ label })] ?? NEW_KEYS.picture;
    const taken = new Set([...library(), ...blocks.map((block) => block.key)].map((key) => String(key).toLowerCase()));
    let key = base;
    for (let number = 2; taken.has(key.toLowerCase()); number += 1) key = `${base} ${number}`;
    return key;
  };

  /**
   * Give a block of text the references dropped on it, saving it as a stem.
   *
   * @param {DragEvent} event - The drop.
   * @param {number} index - The block dropped on.
   * @returns {Promise<void>}
   */
  const referenceAt = async (event, index) => {
    let labels = [];
    const dragged = event.dataTransfer.getData(FILE_TYPE);
    if (dragged) labels = [dragged];
    else {
      const placed = await browser.upload(Array.from(event.dataTransfer.files ?? []));
      labels = placed.map((file) => file.label);
    }
    if (disposed || !labels.length) return;
    const blocks = read();
    const block = blocks[index];
    if (!block || (block.type !== "text" && block.type !== "save")) return;
    const files = [...new Set([...(block.files ?? []), ...labels])].slice(0, MAX_FILES);
    blocks[index] = {
      type: "save", key: block.type === "save" && block.key ? block.key : freshKey(labels[0], blocks),
      text: block.text, files,
    };
    commit(blocks);
  };

  /**
   * A block's references as a row of tiles, each named as the prompt names it.
   *
   * @param {object} block - A `save` block.
   * @param {(next: object) => void} replace - Writes the block back.
   * @returns {HTMLElement} The row.
   */
  const referenceRow = (block, replace) => {
    const strip = el("div", "display:flex;flex-wrap:wrap;gap:6px;min-width:0");
    const seen = { picture: 0, clip: 0, sound: 0 };
    (block.files ?? []).forEach((label, at) => {
      const kind = fileKind({ label }) ?? "picture";
      seen[kind] += 1;
      const named = `${REFERENCE_NAMES[kind]} ${seen[kind]}`;
      const tile = el("div", `flex:0 1 auto;display:flex;align-items:center;gap:7px;min-width:0;max-width:240px;`
        + `padding:3px 4px 3px 3px;border-radius:7px;background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well};`
        + `border:1px solid ${CARD_LOOK.edge}`);
      tile.title = `<${named}>\n${label}`;
      const face = el("div", `flex:0 0 auto;width:${REFERENCE_EDGE}px;height:${REFERENCE_EDGE}px;border-radius:5px;`
        + `overflow:hidden;display:flex;align-items:center;justify-content:center;background:${LOOK.body};`
        + `color:${LOOK.muted};font:16px ${SANS}`);
      if (kind === "picture") {
        const picture = el("img", "width:100%;height:100%;object-fit:cover;display:block");
        picture.alt = "";
        picture.draggable = false;
        picture.src = thumbnailUrl({ label });
        face.append(picture);
      } else face.textContent = REFERENCE_GLYPHS[kind];
      const words = el("div", "flex:1 1 auto;min-width:0;display:flex;flex-direction:column");
      words.append(
        el("span", `font:600 12px ${SANS};white-space:nowrap`, named),
        el("span", `min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font:11px ${SANS};color:${LOOK.muted}`,
          label.replace(/\s\[[^\]]*\]$/, "").split("/").pop()),
      );
      tile.append(face, words, button("✕", () => replace({ ...block, files: block.files.filter((_, each) => each !== at) }),
        { kind: "ghost", hint: "Take this reference off the block", logName }));
      strip.append(tile);
    });
    return strip;
  };

  // ----------------------------------------------------------------------------- blocks
  /**
   * A number box bound to a block's strength or blend.
   *
   * @param {number} value - The value shown.
   * @param {string} hint - Its hover text.
   * @param {(value: number) => void} onSet - Called with the typed value, held to 0 to 1.
   * @returns {HTMLInputElement} The box.
   */
  const amount = (value, hint, onSet) => {
    const box = el("input", `${FIELD};flex:0 0 auto;width:64px;padding:3px 6px;text-align:right`);
    box.type = "number";
    box.min = "0";
    box.max = "1";
    box.step = "0.05";
    box.value = String(value);
    box.title = hint;
    box.addEventListener("change", () => {
      const typed = Number(box.value);
      onSet(Number.isFinite(typed) ? Math.max(0, Math.min(1, typed)) : value);
    });
    return box;
  };

  /**
   * A small tag naming a block's kind, in its colour.
   *
   * @param {string} text - The word shown.
   * @param {string} colour - The kind's colour.
   * @returns {HTMLElement} The tag.
   */
  const tag = (text, colour) => el("span", `flex:0 0 auto;padding:1px 8px;border-radius:999px;`
    + `font:600 10px ${SANS};letter-spacing:0.06em;text-transform:uppercase;color:${LOOK.text};`
    + `background:color-mix(in srgb, ${colour} 26%, transparent);border:1px solid color-mix(in srgb, ${colour} 60%, transparent)`,
  text);

  /**
   * One block of the prompt as a card.
   *
   * @param {object} block - The block.
   * @param {number} index - Its position.
   * @param {object[]} blocks - Every block, in order.
   * @returns {HTMLElement} The card.
   */
  // Which blocks show their emphasis editor, by index, for as long as the window is open.
  const emphasisOpen = new Map();
  // Which blocks show the More section of their editor, by index.
  const moreOpen = new Map();

  /**
   * Whether a block's emphasis editor is showing: open where emphasis is set, unless folded by hand.
   *
   * @param {object} block - The block.
   * @param {number} index - Its place in the prompt.
   * @returns {boolean} Whether the editor shows.
   */
  const showsEmphasis = (block, index) => (emphasisOpen.has(index) ? emphasisOpen.get(index)
    : presetOf(block) !== "normal" || Boolean(block.curve || block.points));

  /**
   * The button in a block's head naming its emphasis, which folds the editor in and out.
   *
   * @param {object} block - The block.
   * @param {number} index - Its place in the prompt.
   * @param {() => void} redraw - Draws the prompt again.
   * @returns {HTMLElement} The button.
   */
  const emphasisToggle = (block, index, redraw) => {
    const open = showsEmphasis(block, index);
    const label = presetOf(block) === "normal" && !block.curve && !block.points ? "Emphasis" : summaryOf(block);
    const toggle = button(`${open ? "▾" : "▸"} ${label}`, () => {
      emphasisOpen.set(index, !open);
      redraw();
    }, { kind: "ghost", hint: "Strength, boost and how the stem changes over the clip", logName });
    toggle.style.flex = "0 1 auto";
    toggle.style.minWidth = "0";
    toggle.style.overflow = "hidden";
    toggle.style.textOverflow = "ellipsis";
    toggle.style.whiteSpace = "nowrap";
    return toggle;
  };

  /** Colours, fonts and the button maker the emphasis editor draws with. */
  const EMPHASIS_LOOK = {
    text: LOOK.text, muted: LOOK.muted, accent: LOOK.accent, edge: CARD_LOOK.edge, inset: CARD_LOOK.inset,
    warn: LOOK.warning, font: SANS, field: EMPHASIS_FIELD,
    button: (label, onPress, hint, on) => {
      const pick = button(label, onPress, { kind: "ghost", hint, logName });
      if (on) {
        pick.style.background = SELECTED_FILL;
        pick.style.outline = `1px solid ${LOOK.accent}`;
      }
      return pick;
    },
  };

  const card = (block, index, blocks) => {
    const kind = block.type === "text" || block.type === "save" && !block.key ? "text" : kindOf(block.key);
    const colour = colours[block.type === "text" ? "text" : kind] ?? LOOK.muted;
    const row = el("div", `flex:0 0 auto;display:flex;flex-direction:column;gap:6px;padding:8px 10px;border-radius:8px;`
      + `min-width:0;background:${CARD_LOOK.surface};border:1px solid ${CARD_LOOK.edge};box-shadow:${CARD_LOOK.shine};`
      + `border-left:4px solid ${colour};position:relative`);
    const replace = (next) => commit(blocks.map((each, at) => (at === index ? next : each)));
    const remove = () => commit(blocks.filter((_, at) => at !== index));

    const head = el("div", "display:flex;align-items:center;gap:8px;min-width:0");
    const grip = el("span", `flex:0 0 auto;cursor:grab;color:${LOOK.muted};font:14px ${SANS};user-select:none`, "⠿");
    grip.title = "Drag to move this block";
    grip.draggable = true;
    grip.addEventListener("dragstart", (event) => {
      event.dataTransfer.setData(BLOCK_TYPE, String(index));
      event.dataTransfer.effectAllowed = "move";
      event.dataTransfer.setDragImage(row, 12, 12);
    });
    head.append(grip);

    if (block.type === "blend") {
      // The two stems stand side by side, each as wide as its share of the mix.
      const half = (key, share) => {
        const tone = colours[kindOf(key)] ?? LOOK.muted;
        const side = el("div", `flex:${(0.35 + share).toFixed(2)} 1 0;min-width:0;display:flex;flex-direction:column;gap:2px;`
          + `padding:6px 9px;border-radius:7px;background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well};`
          + `border:1px solid color-mix(in srgb, ${tone} 55%, transparent);border-top:3px solid ${tone};`
          + "transition:flex-grow 120ms");
        side.title = key;
        const line = el("div", "display:flex;align-items:center;gap:6px;min-width:0");
        line.append(
          tag(kindOf(key), tone),
          el("span", "flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:600", leaf(key)),
          el("span", `flex:0 0 auto;font:600 12px ${SANS};color:${LOOK.muted}`, `${Math.round(share * 100)}%`),
        );
        side.append(line, el("span", `min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;`
          + `font:11px ${SANS};color:${LOOK.muted}`, folderOf(key)));
        return side;
      };
      const pair = el("div", "display:flex;align-items:stretch;gap:6px;min-width:0;order:2");
      const join = el("span", `flex:0 0 auto;align-self:center;font:600 14px ${SANS};color:${LOOK.accent}`, "⟷");
      pair.append(half(block.key, 1 - block.weight), join, half(block.second, block.weight));
      const first = colours[kindOf(block.key)] ?? LOOK.muted;
      const second = colours[kindOf(block.second)] ?? LOOK.muted;
      const slider = el("input", `flex:1 1 auto;min-width:80px;accent-color:${LOOK.accent}`);
      slider.type = "range";
      slider.min = "0";
      slider.max = "1";
      slider.step = "0.05";
      slider.value = String(block.weight);
      slider.title = "Blend toward the second stem";
      slider.addEventListener("change", () => replace({ ...block, weight: Number(slider.value) }));
      const mix = el("div", "display:flex;align-items:center;gap:8px;min-width:0;order:3");
      mix.append(
        slider,
        amount(block.weight, "Blend, 0 to 1: 0 = the first stem, 1 = the second", (value) => replace({ ...block, weight: value })),
      );
      row.append(pair, mix);
      row.style.borderLeft = `4px solid ${first}`;
      row.style.borderRight = `4px solid ${second}`;
      head.append(
        tag("blend", LOOK.accent),
        el("span", `flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:${LOOK.muted}`,
          `${Math.round((1 - block.weight) * 100)} / ${Math.round(block.weight * 100)}`),
        button("⇄", () => replace({ ...block, key: block.second, second: block.key, weight: Math.round((1 - block.weight) * 100) / 100 }),
          { kind: "ghost", hint: "Swap the two stems", logName }),
        button("Split", () => commit([
          ...blocks.slice(0, index),
          { type: "stem", key: block.key, text: "", weight: 1 },
          { type: "stem", key: block.second, text: "", weight: 1 },
          ...blocks.slice(index + 1),
        ]), { kind: "ghost", hint: "Place the two stems one after the other, unblended", logName }),
      );
    } else if (block.type === "stem") {
      const name = el("span", "flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"
        + "font-weight:600", leaf(block.key));
      name.title = block.key;
      const where = el("span", `flex:0 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;`
        + `font:11px ${SANS};color:${LOOK.muted}`, folderOf(block.key));
      head.append(tag(kind, colour), name, where, emphasisToggle(block, index, refresh));
      // A stem dropped on either side of this one blends the two.
      const edge = (before) => {
        const zone = el("div", `position:absolute;top:0;bottom:0;${before ? "left" : "right"}:0;width:${BLEND_EDGE * 100}%;`
          + "border-radius:8px;display:none;align-items:center;justify-content:center;pointer-events:none;"
          + `background:${SELECTED_FILL};outline:1px dashed ${LOOK.accent};font:600 11px ${SANS};`
          + "letter-spacing:0.06em;text-transform:uppercase", "Blend");
        return zone;
      };
      const left = edge(true);
      const right = edge(false);
      row.append(left, right);
      const side = (event) => {
        const box = row.getBoundingClientRect();
        const share = (event.clientX - box.left) / Math.max(1, box.width);
        return share < BLEND_EDGE ? "left" : share > 1 - BLEND_EDGE ? "right" : "";
      };
      const light = (which) => {
        left.style.display = which === "left" ? "flex" : "none";
        right.style.display = which === "right" ? "flex" : "none";
      };
      row.addEventListener("dragover", (event) => {
        if (!ours(event) || carriesTemplate(event)) return;
        const which = side(event);
        light(which);
        if (!which) return;
        event.preventDefault();
        event.stopPropagation();
        lightGap(-1);
      });
      row.addEventListener("dragleave", (event) => {
        if (!row.contains(event.relatedTarget)) light("");
      });
      row.addEventListener("drop", (event) => {
        const which = ours(event) && !carriesTemplate(event) ? side(event) : "";
        light("");
        if (!which) return;
        event.preventDefault();
        event.stopPropagation();
        blendAt(event, index, which === "left");
      });
    } else {
      const keyBox = el("input", `${FIELD};flex:1 1 auto;width:0;padding:3px 8px`);
      keyBox.type = "text";
      keyBox.placeholder = "folder/name to keep it as a stem";
      keyBox.value = block.type === "save" ? block.key : "";
      keyBox.title = "Name to keep as stem";
      keyBox.addEventListener("change", () => {
        const key = keyBox.value.replace(/[<>|:]/g, "").trim();
        replace(key
          ? { type: "save", key, text: block.text, files: block.files ?? [],
            weight: block.weight ?? 1, boost: block.boost ?? 1, curve: block.curve ?? "",
            sharp: block.sharp ?? 1, taper: block.taper ?? 0, start: block.start ?? 0, end: block.end ?? 1,
            points: block.points ?? "" }
          : { type: "text", key: "", text: block.text });
      });
      // A file dropped on the block becomes one of its references.
      const lit = (on) => { row.style.outline = on ? `2px dashed ${LOOK.accent}` : "none"; };
      row.addEventListener("dragover", (event) => {
        if (!carriesReference(event)) return;
        event.preventDefault();
        event.stopPropagation();
        lit(true);
      });
      row.addEventListener("dragleave", (event) => {
        if (!row.contains(event.relatedTarget)) lit(false);
      });
      row.addEventListener("drop", (event) => {
        if (!carriesReference(event)) return;
        event.preventDefault();
        event.stopPropagation();
        lit(false);
        referenceAt(event, index).catch((error) => console.error(`[${logName}] Failed to add a reference:`, error));
      });
      head.append(tag(block.type === "save" ? `saves as ${kind}` : "typed text", colour), keyBox);
      if (block.type === "save") {
        head.append(emphasisToggle(block, index, refresh));
      }
      // Folders the library already has, offered under the box as the name is typed.
      const offers = el("div", `position:absolute;z-index:3;display:none;flex-direction:column;gap:1px;padding:4px;`
        + `max-height:${FOLDER_OFFERS_HEIGHT}px;overflow-y:auto;${FLOATING_PANEL};${SCROLLBARS}`);
      row.append(offers);
      const offer = () => {
        const typed = keyBox.value.replace(/[<>|:]/g, "");
        const cut = typed.lastIndexOf("/");
        const name = cut < 0 ? "" : typed.slice(cut + 1);
        const wanted = (cut < 0 ? typed : typed.slice(0, cut)).trim().toLowerCase();
        const folders = new Set();
        for (const key of library()) {
          const parts = folderOf(key).split("/").filter(Boolean);
          parts.forEach((_, depth) => folders.add(parts.slice(0, depth + 1).join("/")));
        }
        const matches = [...folders].sort().filter((folder) => !wanted || folder.toLowerCase().includes(wanted));
        offers.replaceChildren();
        if (!matches.length || document.activeElement !== keyBox) {
          offers.style.display = "none";
          return;
        }
        for (const folder of matches.slice(0, FOLDER_OFFERS)) {
          const tone = colours[kindOf(`${folder}/x`)] ?? LOOK.muted;
          const pick = el("div", "display:flex;align-items:center;gap:8px;padding:4px 8px;border-radius:5px;cursor:pointer;"
            + "white-space:nowrap");
          pick.append(
            el("span", `flex:0 0 auto;width:8px;height:8px;border-radius:50%;background:${tone}`),
            el("span", "flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis", `${folder}/`),
          );
          pick.addEventListener("mouseenter", () => { pick.style.background = SELECTED_FILL; });
          pick.addEventListener("mouseleave", () => { pick.style.background = "transparent"; });
          // The press keeps the box focused, so the name is typed straight after the folder.
          pick.addEventListener("mousedown", (event) => {
            event.preventDefault();
            keyBox.value = `${folder}/${name}`;
            keyBox.setSelectionRange(keyBox.value.length, keyBox.value.length);
            offer();
          });
          offers.append(pick);
        }
        offers.style.left = `${keyBox.offsetLeft}px`;
        offers.style.top = `${keyBox.offsetTop + keyBox.offsetHeight + 4}px`;
        offers.style.width = `${keyBox.offsetWidth}px`;
        offers.style.display = "flex";
      };
      keyBox.addEventListener("focus", offer);
      keyBox.addEventListener("input", offer);
      keyBox.addEventListener("blur", () => { offers.style.display = "none"; });
      keyBox.addEventListener("keydown", (event) => {
        if (event.key === "Escape") offers.style.display = "none";
        if (event.key === "Enter") keyBox.blur();
      });
    }
    head.append(button("✕", remove, { kind: "ghost", hint: "Remove this block", logName }));
    row.append(head);
    if ((block.type === "stem" || (block.type === "save" && block.key)) && showsEmphasis(block, index)) {
      row.append(emphasisEditor(block, (change) => replace({ ...block, ...change }), EMPHASIS_LOOK,
        { open: moreOpen.get(index), onToggle: (open) => moreOpen.set(index, open) }));
    }

    if (block.type === "text" || block.type === "save") {
      const box = el("textarea", `${FIELD};width:100%;min-height:72px;resize:vertical;font:13px/1.45 ${SANS};`
        + `background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well}`);
      box.value = block.text;
      box.spellcheck = false;
      box.addEventListener("change", () => {
        const typed = box.value.replace(/<\/?(?:save|stem|blend)[^>]*>/gi, "").trim();
        if (typed) replace({ ...block, text: typed });
        else remove();
      });
      if (block.type === "save" && block.files?.length) row.append(referenceRow(block, replace));
      row.append(box);
    }
    return row;
  };

  // -------------------------------------------------------------------------- templates
  /**
   * Whether this press confirms the one before it, or arms the next.
   *
   * @param {string} name - The template pressed on.
   * @param {string} action - What the press does.
   * @returns {boolean} True when the same press came within the confirm time.
   */
  function confirmed(name, action) {
    const now = Date.now();
    if (pending.name === name && pending.action === action && now < pending.until) {
      pending = { name: "", action: "", until: 0 };
      return true;
    }
    pending = { name, action, until: now + CONFIRM_MS };
    setTimeout(() => {
      if (!disposed && pending.until <= Date.now()) drawTemplates();
    }, CONFIRM_MS + 50);
    return false;
  }

  /**
   * Keep the prompt as a template under the typed name; a name in use asks for a second press.
   *
   * @returns {Promise<void>}
   */
  async function keepTemplate() {
    const name = templateName(templateBox.value);
    if (!name) {
      templateCount.textContent = "Type a name first";
      return;
    }
    const prompt = String(text() ?? "");
    if (!prompt.trim()) {
      templateCount.textContent = "The prompt is empty";
      return;
    }
    if (templates.includes(name) && !confirmed(name, "replace")) {
      saveTemplate.textContent = "Replace?";
      setTimeout(() => { saveTemplate.textContent = "Save"; }, CONFIRM_MS);
      return;
    }
    try {
      await writeTemplate(name, prompt);
      saveTemplate.textContent = "Save";
      templateBox.value = "";
      await refreshTemplates();
    } catch (error) {
      console.error(`[${logName}] Failed to save the template:`, error);
      templateCount.textContent = "Saving failed";
    }
  }

  /**
   * Read the template list again and redraw it.
   *
   * @returns {Promise<void>}
   */
  async function refreshTemplates() {
    try {
      templates = await listTemplates();
      templatesRead = true;
      const contents = await Promise.all(templates.map((name) => readTemplate(name).then(parse).catch(() => [])));
      templateBlocks.clear();
      templates.forEach((name, at) => templateBlocks.set(name, contents[at]));
    } catch (error) {
      console.error(`[${logName}] Failed to list the templates:`, error);
      templates = [];
    }
    if (!disposed) drawTemplates();
  }

  /**
   * Put a dropped template's blocks into the prompt.
   *
   * @param {string} name - The template.
   * @param {number} index - The position its blocks go in, or -1 to replace the prompt.
   * @returns {Promise<void>}
   */
  async function placeTemplate(name, index) {
    templateDragging(false);
    if (!name) return;
    try {
      const incoming = parse(await readTemplate(name));
      if (index < 0) commit(incoming);
      else {
        const blocks = read();
        blocks.splice(Math.min(index, blocks.length), 0, ...incoming);
        commit(blocks);
      }
    } catch (error) {
      console.error(`[${logName}] Failed to place the template:`, error);
      templateCount.textContent = "Loading failed";
    }
  }

  /**
   * Put a template's blocks into the prompt.
   *
   * @param {string} name - The template.
   * @param {boolean} replace - True replaces the prompt; false adds the blocks at the end.
   * @returns {Promise<void>}
   */
  async function useTemplate(name, replace) {
    try {
      if (replace && read().length && !confirmed(name, "load")) {
        drawTemplates();
        return;
      }
      const blocks = parse(await readTemplate(name));
      commit(replace ? blocks : [...read(), ...blocks]);
      drawTemplates();
    } catch (error) {
      console.error(`[${logName}] Failed to load the template:`, error);
      templateCount.textContent = "Loading failed";
    }
  }

  /**
   * Remove a template after a second press.
   *
   * @param {string} name - The template.
   * @returns {Promise<void>}
   */
  async function removeTemplate(name) {
    if (!confirmed(name, "delete")) {
      drawTemplates();
      return;
    }
    try {
      await deleteTemplate(name);
      await refreshTemplates();
    } catch (error) {
      console.error(`[${logName}] Failed to delete the template:`, error);
      templateCount.textContent = "Deleting failed";
    }
  }

  /**
   * A block's colour: its kind's, or typed text's.
   *
   * @param {object} block - The block.
   * @returns {string} The colour.
   */
  const colourOf = (block) => (block.type === "text" || (block.type === "save" && !block.key)
    ? colours.text : colours[kindOf(block.key)]) ?? LOOK.muted;

  /**
   * One template as a card: its name, what it holds, a strip of its blocks and its actions.
   *
   * @param {string} name - The template.
   * @param {{name: string, action: string}} armed - The press waiting for its second.
   * @returns {HTMLElement} The card.
   */
  function templateCard(name, armed) {
    const blocks = templateBlocks.get(name) ?? [];
    const shell = el("div", `flex:0 0 auto;display:flex;flex-direction:column;gap:7px;padding:9px 10px;min-width:0;`
      + `border-radius:8px;cursor:grab;background:${CARD_LOOK.surface};border:1px solid ${CARD_LOOK.edge};`
      + `box-shadow:${CARD_LOOK.shine};transition:border-color 80ms`);
    shell.title = `${name}\nDrag into the prompt, or double-click to load it in place of the prompt`;
    shell.draggable = true;
    shell.addEventListener("dragstart", (event) => {
      event.dataTransfer.setData(TEMPLATE_TYPE, name);
      event.dataTransfer.effectAllowed = "copy";
      templateDragging(true);
    });
    shell.addEventListener("dragend", () => templateDragging(false));
    shell.addEventListener("mouseenter", () => { shell.style.borderColor = STRONG_BORDER; });
    shell.addEventListener("mouseleave", () => { shell.style.borderColor = CARD_LOOK.edge; });
    shell.addEventListener("dblclick", (event) => {
      if (!event.target.closest("button")) useTemplate(name, true);
    });

    const head = el("div", "display:flex;align-items:center;gap:7px;min-width:0");
    head.append(
      el("span", `flex:1 1 auto;min-width:0;overflow-wrap:anywhere;font:650 13px/1.3 ${SANS};color:${CARD_LOOK.text}`,
        leaf(name)),
      cardChip(`${blocks.length} block${blocks.length === 1 ? "" : "s"}`, "accent"),
    );
    const stems = blocks.filter((block) => block.type === "stem").length;
    const blends = blocks.filter((block) => block.type === "blend").length;
    const typed = blocks.length - stems - blends;
    const parts = [`${stems} stem${stems === 1 ? "" : "s"}`, blends ? `${blends} blend${blends === 1 ? "" : "s"}` : "",
      typed ? `${typed} typed` : ""].filter(Boolean);
    const meta = el("div", `min-width:0;font:11px ${SANS};color:${CARD_LOOK.muted}`, parts.join(" · "));

    const loading = armed.name === name && armed.action === "load";
    const deleting = armed.name === name && armed.action === "delete";
    const load = segment(loading ? "Replace?" : "Load", "Load in place of the prompt's blocks",
      () => useTemplate(name, true), logName);
    const add = segment("Add", "Add its blocks after the prompt's own", () => useTemplate(name, false), logName);
    const drop = segment(deleting ? "Delete?" : "✕", "Delete this template; press twice", () => removeTemplate(name), logName);
    drop.tone = LOOK.danger;
    drop.style.color = LOOK.danger;
    drop.style.flex = deleting ? "0 0 auto" : "0 0 34px";
    if (loading) setSegment(load, true, "warning");
    if (deleting) setSegment(drop, true, "error");
    const actions = el("div", "display:flex;align-items:stretch;gap:6px;min-width:0");
    actions.append(segmentGroup([load, add], 1), segmentGroup([drop], 0));
    actions.lastChild.style.flex = "0 0 auto";

    shell.append(head, meta, blockStrip(blocks, colourOf), actions);
    return shell;
  }

  /**
   * Draw the template list by folder.
   *
   * @returns {void}
   */
  function drawTemplates() {
    try {
      const folders = new Map();
      for (const name of templates) {
        const folder = folderOf(name);
        if (!folders.has(folder)) folders.set(folder, []);
        folders.get(folder).push(name);
      }
      templateCount.textContent = `${templates.length} template${templates.length === 1 ? "" : "s"}`
        + `${folders.size > 1 ? ` · ${folders.size} folders` : ""}`;
      templateList.replaceChildren();
      if (!templates.length) {
        templateList.append(el("div", `margin:4px 0;padding:16px 12px;text-align:center;line-height:1.5;border-radius:8px;`
          + `color:${CARD_LOOK.muted};background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well}`,
        "No templates yet. Name the prompt above and press Save"));
        return;
      }
      const armed = Date.now() < pending.until ? pending : { name: "", action: "" };
      for (const [folder, members] of folders) {
        if (folder) {
          const title = el("div", "flex:0 0 auto;display:flex;flex-direction:column;gap:4px;padding:4px 2px 0");
          title.append(el("span", `font:650 10.5px ${SANS};letter-spacing:0.06em;text-transform:uppercase;`
            + `color:${CARD_LOOK.title}`, folder), cardRule());
          templateList.append(title);
        }
        for (const name of members) templateList.append(templateCard(name, armed));
      }
    } catch (error) {
      console.error(`[${logName}] Failed to draw the templates:`, error);
    }
  }

  // ------------------------------------------------------------------------------ draws
  /**
   * Draw the library column from the stems the caller lists.
   *
   * @returns {void}
   */
  function drawLibrary() {
    try {
      const keys = library().filter((key) => !search || key.toLowerCase().includes(search));
      const folders = new Map();
      for (const key of keys) {
        const folder = folderOf(key);
        if (!folders.has(folder)) folders.set(folder, []);
        folders.get(folder).push(key);
      }
      count.textContent = `${keys.length} stem${keys.length === 1 ? "" : "s"} · ${folders.size} folder${folders.size === 1 ? "" : "s"}`;
      tree.replaceChildren();
      if (!keys.length) {
        tree.append(el("div", `margin:4px 0;padding:16px 12px;text-align:center;border-radius:8px;color:${CARD_LOOK.muted};`
          + `background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well}`, search ? "No stem matches" : "No stems saved"));
        return;
      }
      let family = null;
      for (const [folder, members] of folders) {
        // A model family's folder heads its own section; the folders under it are named from there.
        const cut = folder.indexOf("/");
        const root = cut < 0 ? "" : folder.slice(0, cut);
        const rest = cut < 0 ? folder : folder.slice(cut + 1);
        if (root !== family) {
          family = root;
          if (root) {
            const title = el("div", "flex:0 0 auto;display:flex;flex-direction:column;gap:4px;padding:6px 2px 1px");
            title.append(el("span", `font:650 10.5px ${SANS};letter-spacing:0.06em;text-transform:uppercase;`
              + `color:${CARD_LOOK.title}`, root), cardRule());
            tree.append(title);
          }
        }
        const shut = !opened.has(folder) && !search;
        const colour = colours[kindOf(members[0])] ?? LOOK.muted;
        const head = el("button", `display:flex;align-items:center;gap:8px;width:100%;box-sizing:border-box;`
          + `padding:6px 9px;border-radius:7px;border:1px solid ${CARD_LOOK.edge};background:${CARD_LOOK.surface};`
          + `box-shadow:${CARD_LOOK.shine};border-left:3px solid ${colour};color:${CARD_LOOK.text};`
          + `font:600 12px ${SANS};cursor:pointer;text-align:left;flex:0 0 auto`);
        head.type = "button";
        head.title = folder || "Top of the library";
        head.append(
          el("span", `flex:0 0 auto;width:10px;color:${CARD_LOOK.muted}`, shut ? "▸" : "▾"),
          el("span", "flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap", rest || "Library"),
          cardChip(String(members.length)),
        );
        head.addEventListener("click", () => {
          if (opened.has(folder)) opened.delete(folder);
          else opened.add(folder);
          keep(OPENED_KEY, [...opened]);
          drawLibrary();
        });
        tree.append(head);
        if (shut) continue;
        const well = el("div", "flex:0 0 auto;display:flex;flex-direction:column;gap:1px;padding:4px;margin:-1px 0 3px 8px;"
          + `border-radius:0 0 7px 7px;background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well}`);
        for (const key of members) {
          const item = el("div", "flex:0 0 auto;display:flex;align-items:center;gap:8px;padding:5px 8px;"
            + "border-radius:5px;cursor:grab;min-width:0;border:1px solid transparent");
          item.draggable = true;
          item.title = `${key}\nDrag into the prompt, or double-click to add it at the end`;
          const grip = el("span", `flex:0 0 auto;color:${CARD_LOOK.muted};font:12px ${SANS};opacity:0`, "⠿");
          item.append(
            el("span", `flex:0 0 auto;width:3px;align-self:stretch;border-radius:2px;background:${colour}`),
            el("span", "flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap", leaf(key)),
            grip,
          );
          item.addEventListener("mouseenter", () => {
            item.style.background = `color-mix(in srgb, ${colour} 12%, transparent)`;
            item.style.borderColor = `color-mix(in srgb, ${colour} 40%, transparent)`;
            grip.style.opacity = "1";
          });
          item.addEventListener("mouseleave", () => {
            item.style.background = "transparent";
            item.style.borderColor = "transparent";
            grip.style.opacity = "0";
          });
          item.addEventListener("dragstart", (event) => {
            event.dataTransfer.setData(STEM_TYPE, key);
            event.dataTransfer.effectAllowed = "copy";
          });
          item.addEventListener("dblclick", () => commit([...read(), { type: "stem", key, text: "", weight: 1 }]));
          well.append(item);
        }
        tree.append(well);
      }
    } catch (error) {
      console.error(`[${logName}] Failed to draw the stem library:`, error);
    }
  }

  /**
   * Draw the prompt's blocks.
   *
   * @returns {void}
   */
  function drawBlocks() {
    try {
      const blocks = read();
      const stems = blocks.filter((block) => block.type === "stem").length;
      const blends = blocks.filter((block) => block.type === "blend").length;
      const saves = blocks.filter((block) => block.type === "save").length;
      const typed = blocks.length - stems - blends - saves;
      summary.textContent = `${blocks.length} block${blocks.length === 1 ? "" : "s"} · ${stems} stem${stems === 1 ? "" : "s"}`
        + ` · ${blends} blended · ${typed} typed${saves ? ` · ${saves} saving` : ""}`;
      const scrolled = lane.scrollTop;
      lane.replaceChildren();
      gaps = [];
      cards = [];
      litGap = -1;
      blocks.forEach((block, index) => {
        const made = card(block, index, blocks);
        cards.push(made);
        lane.append(gap(index, false), made);
      });
      const tail = gap(blocks.length, true);
      if (!blocks.length) {
        tail.resting = "Drop stems or a template here";
        tail.lit(false);
      }
      lane.append(tail);
      lane.scrollTop = scrolled;
    } catch (error) {
      console.error(`[${logName}] Failed to draw the prompt blocks:`, error);
    }
  }

  let queued = false;
  /**
   * Redraw the blocks on the next frame, unless a box in them is being typed in.
   *
   * @returns {void}
   */
  function refresh() {
    if (disposed || queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      const typing = lane.contains(document.activeElement) && document.activeElement?.tagName === "TEXTAREA";
      if (!disposed && !typing) drawBlocks();
    });
  }

  /**
   * Ask ComfyUI for its node definitions again, which carry the stem list, and redraw.
   *
   * @returns {Promise<void>}
   */
  async function refreshLibrary() {
    try {
      await app.extensionManager?.command?.execute?.("Comfy.RefreshNodeDefinitions");
    } catch (error) {
      console.error(`[${logName}] Failed to refresh the stem library:`, error);
    }
    if (!disposed) drawLibrary();
  }

  /**
   * Let go of the builder's browser and stop drawing.
   *
   * @returns {void}
   */
  function dispose() {
    if (disposed) return;
    disposed = true;
    try {
      browser.dispose();
    } catch (error) {
      console.error(`[${logName}] Failed to close the stem builder:`, error);
    }
  }

  drawLibrary();
  drawBlocks();
  return { element: root, refresh, dispose };
}

/**
 * Open the builder window for a node, or bring the one it has to the front.
 *
 * @param {object} options - What the window works on: the options of {@link createStemBuilder}, and these.
 * @param {object} options.node - The builder node.
 * @param {(listener: () => void) => void} options.onChange - Calls `listener` when the prompt changes.
 * @returns {{refresh: () => void, close: () => void, show: () => void}} The window.
 */
export function openStemWindow({ node, onChange, logName, ...options }) {
  const existing = open.get(node);
  if (existing) {
    existing.show();
    return existing;
  }
  const win = createFloatingWindow({
    title: WINDOW_NAME,
    badge: node.title || WINDOW_NAME,
    icon: ICON,
    width: WIDTH,
    height: HEIGHT,
    minWidth: MIN_WIDTH,
    minHeight: MIN_HEIGHT,
    storageKey: STORAGE_KEY,
    logName,
    onClose: () => close(),
  });
  win.body.style.cssText += ";display:flex;flex-direction:row;min-width:0;min-height:0";
  const builder = createStemBuilder({ ...options, logName });
  win.body.append(builder.element);
  let closed = false;

  /**
   * Close the window and let go of the node.
   *
   * @returns {void}
   */
  function close() {
    if (closed) return;
    closed = true;
    open.delete(node);
    try {
      builder.dispose();
      win.dispose();
    } catch (error) {
      console.error(`[${logName}] Failed to close the builder window:`, error);
    }
  }

  const handle = { refresh: builder.refresh, close, show: () => win.open() };
  open.set(node, handle);
  onChange(builder.refresh);
  const removed = node.onRemoved;
  node.onRemoved = function (...args) {
    close();
    return removed?.apply(this, args);
  };
  win.open();
  return handle;
}
