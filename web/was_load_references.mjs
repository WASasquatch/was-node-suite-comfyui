/**
 * Load References as a grid of cards showing a picture, a filmstrip or a waveform, clips and
 * sounds trimmed by their edges, and a + card adding files. Cards live in `references` as JSON.
 */

import { app } from "../../scripts/app.js";
import {
  DRAG_TYPE, THUMB_EDGES, createAssetBrowser, mediaUrl, thumbnailUrl, uploadedLabel,
} from "./interface/asset_browser.mjs";
import { findWidget, writeWidget } from "./interface/audio_view.mjs";
import { CARD_LOOK, CHIP_TONES, cardChip, cardRule } from "./interface/card.mjs";
import { createFloatingWindow } from "./interface/floating_window.mjs";
import { registerExtension } from "./interface/loader.mjs";
import { captureWheel, wheelPixels } from "./interface/pointer.mjs";
import {
  KINDS, MIN_SPAN, SLOTS, kindOf, nameOf, readCards, spanOf, targetSize, writeCards,
} from "./interface/references.mjs";
import { UPLOAD_TIMEOUT, fetchWithin } from "./interface/request.mjs";
import { surfaceRatio, watchSurfaceRatio } from "./interface/resolution.mjs";
import { onThemeChange, readTheme, themeVar } from "./interface/theme.mjs";
import { setWidgetHidden } from "./interface/visibility.mjs";
import { appendInterfaceWidget, chainWidgetCallback, graphLoading } from "./interface/widget.mjs";
import { FLOATING_PANEL, SANS, el } from "./interface/window_kit.mjs";

const EXT_NAME = "WASNodeSuite.LoadReferencesUI";
const NODE_ID = "WASLoadReferences";

const UI_WIDGET_NAME = "was_load_references_ui";
const UI_WIDGET_TYPE = "was_load_references";

const CARDS_WIDGET = "references";
const SIZE_WIDGETS = ["max_megapixels", "aspect_ratio", "resize_mode", "scale_up", "multiple_of", "align"];

const CARD_ROUTE = "/was/interface/api/media_card";
const UPLOAD_ROUTE = "/upload/image";

// Height and width in node units the panel opens at.
const PANEL_HEIGHT = 330;
const OPEN_WIDTH = 470;

// The narrowest a card is laid out, in CSS pixels, and the shape of its picture well.
const CARD_MIN = 148;
const WELL_RATIO = "16 / 10";

// The widths the size slider sets a card's narrowest at, its step, and the node property it is saved in.
const CARD_WIDTH_MIN = 110;
const CARD_WIDTH_MAX = 640;
const CARD_WIDTH_STEP = 2;
const CARD_WIDTH_PROPERTY = "was_card_width";

// Frames a filmstrip asks for, and how tall each is drawn by the server.
const STRIP_TILES = 10;
const STRIP_HEIGHT = 72;

// Pixels either side of a trim edge that grab it.
const HANDLE_REACH = 7;

// Milliseconds a pointer rests on a clip or sound card before its kept span plays.
const HOVER_PLAY_MS = 220;

// The width a clip's hover popup is drawn at, in CSS pixels, and its gap from the card.
const POP_MIN = 220;
const POP_MAX = 360;
const POP_GAP = 8;

// Drag data type a card being reordered carries.
const CARD_DRAG = "application/x-was-reference-card";

// localStorage key the picker window keeps its place under.
const WINDOW_KEY = "was_load_references_window";

// The words each kind is shown with.
const KIND_WORDS = Object.freeze({ image: "picture", video: "clip", audio: "sound" });

// What one file's card read off the server, by label, shared by every node on the page.
const facts = new Map();

// Where a crop keeps its picture, as x and y fractions of the space left over.
const ALIGN_X = Object.freeze({ left: 0, center: 0.5, right: 1 });
const ALIGN_Y = Object.freeze({ top: 0, middle: 0.5, bottom: 1 });

/**
 * What the server says about one file, read once a page.
 *
 * @param {string} label - The file's menu label.
 * @returns {Promise<object|null>} Its facts, or null where nothing could be read.
 */
function factsOf(label) {
  if (!facts.has(label)) {
    const route = `${CARD_ROUTE}?label=${encodeURIComponent(label)}&tiles=${STRIP_TILES}&height=${STRIP_HEIGHT}`;
    const pending = fetchWithin(route, { cache: "default" })
      .then((response) => (response.status === 200 ? response.json() : null))
      .then(async (read) => {
        if (read?.strip) {
          const picture = new Image();
          picture.src = read.strip;
          try {
            await picture.decode();
            read.stripImage = picture;
          } catch {
            read.stripImage = null;
          }
        }
        return read;
      })
      .catch((error) => {
        console.error(`[${EXT_NAME}] Failed to read ${label}:`, error);
        facts.delete(label);
        return null;
      });
    facts.set(label, pending);
  }
  return facts.get(label);
}

/**
 * Seconds as minutes, seconds and hundredths.
 *
 * @param {number} seconds - The time.
 * @returns {string} `0:04.25`, or `1:02:04.25` past an hour.
 */
function clock(seconds) {
  const total = Math.max(0, Number(seconds) || 0);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const rest = (total % 60).toFixed(2).padStart(5, "0");
  return hours ? `${hours}:${String(minutes).padStart(2, "0")}:${rest}` : `${minutes}:${rest}`;
}

/**
 * The size rule the node's widgets hold.
 *
 * @param {object} node - The node.
 * @returns {object} The settings `targetSize` reads, and the alignment.
 */
function sizeRule(node) {
  const value = (name, fallback) => findWidget(node, name)?.value ?? fallback;
  return {
    megapixels: Number(value("max_megapixels", 1)) || 0,
    aspect: String(value("aspect_ratio", "source")),
    resizeMode: String(value("resize_mode", "fit and pad")),
    scaleUp: Boolean(value("scale_up", false)),
    multipleOf: Number(value("multiple_of", 16)) || 1,
    align: String(value("align", "middle center")),
  };
}

/**
 * A small round button laid over a picture well.
 *
 * @param {string} text - Its glyph.
 * @param {string} hint - What the hover says.
 * @param {() => void} onPress - What a press does.
 * @returns {HTMLButtonElement} The button.
 */
function wellButton(text, hint, onPress) {
  const control = el("button", "position:absolute;top:4px;right:4px;width:20px;height:20px;padding:0;"
    + `display:flex;align-items:center;justify-content:center;border-radius:999px;cursor:pointer;`
    + `border:1px solid ${CARD_LOOK.edge};background:color-mix(in srgb, ${themeVar("bg")} 78%, transparent);`
    + `color:${CARD_LOOK.text};font:600 13px/1 ${SANS};opacity:0;transition:opacity 120ms`, text);
  control.type = "button";
  control.title = hint;
  control.setAttribute("aria-label", hint);
  control.addEventListener("pointerdown", (event) => event.stopPropagation());
  control.addEventListener("click", (event) => {
    event.stopPropagation();
    onPress();
  });
  control.onmouseenter = () => { control.style.borderColor = themeVar("error"); };
  control.onmouseleave = () => { control.style.borderColor = CARD_LOOK.edge; };
  return control;
}

/**
 * Upload files from the desktop into ComfyUI's input folder.
 *
 * @param {File[]} files - The files; any that is no picture, clip or sound is skipped.
 * @returns {Promise<{labels: string[], failed: string[]}>} The labels the listing names them by,
 *   and the names that could not be sent.
 */
async function uploadFiles(files) {
  const labels = [];
  const failed = [];
  for (const file of files) {
    if (!kindOf(file.name)) {
      failed.push(file.name);
      continue;
    }
    try {
      const body = new FormData();
      body.append("image", file, file.name);
      body.append("type", "input");
      body.append("subfolder", "");
      body.append("overwrite", "false");
      const response = await fetchWithin(UPLOAD_ROUTE, { method: "POST", body, cache: "no-store" }, UPLOAD_TIMEOUT);
      if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
      labels.push(uploadedLabel(await response.json()));
    } catch (error) {
      console.error(`[${EXT_NAME}] Failed to upload ${file.name}:`, error);
      failed.push(file.name);
    }
  }
  return { labels, failed };
}

/**
 * Build the card grid for one node.
 *
 * @param {object} node - The Load References node.
 * @param {(mode: {replace: number|null}) => void} openPicker - Opens the file picker, adding
 *   files, or replacing the card at an index.
 * @returns {object} The panel: its element, sizes, and the calls that refresh and release it.
 */
function createPanel(node, openPicker) {
  let cards = [];
  let readable = true;
  let dragging = null;
  let disposed = false;
  let frame = 0;
  let hover = null;
  let hoverWait = 0;
  let replayCard = -1;
  let pointer = null;
  const views = [];

  /**
   * Stop the span a hovered card is playing, and any wait to start one.
   *
   * @returns {void}
   */
  function stopHover() {
    clearTimeout(hoverWait);
    hoverWait = 0;
    const playing = hover;
    hover = null;
    playing?.stop();
  }

  const root = el("div", "height:100%;display:flex;flex-direction:column;gap:6px;padding:8px 9px 9px;"
    + `box-sizing:border-box;min-height:0;font:12px/1.4 ${SANS};color:${CARD_LOOK.text}`);

  const header = el("div", "flex:0 0 auto;display:flex;align-items:center;gap:6px;flex-wrap:wrap;min-width:0");
  const title = el("div", `flex:0 0 auto;font:650 12.5px/1.3 ${SANS};color:${CARD_LOOK.title}`, "References");
  const summary = el("div", `flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:${CARD_LOOK.muted}`);
  const addButton = el("button", "flex:0 0 auto;padding:3px 11px;border-radius:999px;cursor:pointer;"
    + `font:600 11.5px/1.4 ${SANS};border:1px solid ${CARD_LOOK.edge};background:${CHIP_TONES.accent.background};`
    + `color:${CHIP_TONES.accent.color}`, "+ Add");
  addButton.type = "button";
  addButton.title = "Add pictures, clips, sounds";
  addButton.addEventListener("click", () => openPicker({ replace: null }));
  addButton.onmouseenter = () => { addButton.style.borderColor = CARD_LOOK.rule; };
  addButton.onmouseleave = () => { addButton.style.borderColor = CARD_LOOK.edge; };

  const saved = Number(node.properties?.[CARD_WIDTH_PROPERTY]);
  let cardWidth = saved >= CARD_WIDTH_MIN && saved <= CARD_WIDTH_MAX ? saved : CARD_MIN;
  const sizer = el("label", "flex:0 1 140px;min-width:84px;display:flex;align-items:center;gap:6px;"
    + `color:${CARD_LOOK.muted};font:11px ${SANS}`);
  sizer.title = "Card size";
  const sizeWord = el("span", "flex:0 0 auto", "Size");
  sizeWord.setAttribute("aria-hidden", "true");
  const sizeSlider = el("input", `flex:1 1 auto;min-width:0;margin:0;accent-color:${CHIP_TONES.accent.color};cursor:pointer`);
  sizeSlider.type = "range";
  sizeSlider.min = String(CARD_WIDTH_MIN);
  sizeSlider.max = String(CARD_WIDTH_MAX);
  sizeSlider.step = String(CARD_WIDTH_STEP);
  sizeSlider.value = String(cardWidth);
  sizeSlider.setAttribute("aria-label", "Card size");
  sizer.append(sizeWord, sizeSlider);
  header.append(title, summary, sizer, addButton);

  const grid = el("div", "flex:1 1 auto;min-height:0;overflow:auto;display:grid;align-content:start;gap:8px;"
    + "grid-template-columns:repeat(auto-fill,minmax(min(100%,var(--was-card-width)),1fr));padding:1px;"
    + `scrollbar-width:thin;scrollbar-color:${CARD_LOOK.muted} transparent`);
  grid.style.setProperty("--was-card-width", `${cardWidth}px`);

  sizeSlider.addEventListener("input", () => {
    cardWidth = Math.min(CARD_WIDTH_MAX, Math.max(CARD_WIDTH_MIN, Number(sizeSlider.value) || CARD_MIN));
    grid.style.setProperty("--was-card-width", `${cardWidth}px`);
  });
  sizeSlider.addEventListener("change", () => {
    node.properties ??= {};
    node.properties[CARD_WIDTH_PROPERTY] = cardWidth;
    node.setDirtyCanvas?.(true, true);
  });

  const status = el("div", `flex:0 0 auto;min-height:0;font-size:11px;color:${CARD_LOOK.muted};`
    + "overflow:hidden;text-overflow:ellipsis;white-space:nowrap");

  root.append(header, cardRule(), grid, status);

  const say = (text, warning = false) => {
    status.textContent = text;
    status.style.color = warning ? themeVar("warning") : CARD_LOOK.muted;
    status.title = text;
  };

  /**
   * Write the cards to the widget as one undoable edit.
   *
   * @param {object[]} next - The cards.
   * @returns {void}
   */
  function commit(next) {
    writeWidget(node, CARDS_WIDGET, writeCards(next));
    render();
  }

  /**
   * Add files as cards, past the last, refusing a kind with no output left.
   *
   * @param {string[]} labels - Menu labels.
   * @returns {void}
   */
  function addFiles(labels) {
    const next = cards.map((card) => ({ ...card }));
    const counts = { image: 0, video: 0, audio: 0 };
    next.forEach((card) => { counts[card.kind] += 1; });
    const added = [];
    const refused = [];
    for (const label of labels) {
      const kind = kindOf(label);
      if (!kind) {
        refused.push(`${nameOf(label)} is not a picture, clip or sound`);
        continue;
      }
      if (counts[kind] >= SLOTS[kind]) {
        refused.push(`every ${SLOTS[kind]} ${KIND_WORDS[kind]} outputs are taken`);
        continue;
      }
      counts[kind] += 1;
      next.push({ file: label, kind, slot: counts[kind], start: 0, end: null });
      added.push(`${nameOf(label)} as ${kind}_${counts[kind]}`);
    }
    if (added.length) commit(next);
    if (refused.length) say(refused.join("; "), true);
    else if (added.length) say(`Added ${added.join(", ")}`);
  }

  /**
   * Put a new file on one card, keeping its place.
   *
   * @param {number} index - The card.
   * @param {string} label - The file's label.
   * @returns {void}
   */
  function replaceFile(index, label) {
    const kind = kindOf(label);
    if (!kind || !cards[index]) return;
    const others = cards.filter((card, at) => at !== index && card.kind === kind).length;
    if (others >= SLOTS[kind]) {
      say(`every ${SLOTS[kind]} ${KIND_WORDS[kind]} outputs are taken`, true);
      return;
    }
    const next = cards.map((card) => ({ ...card }));
    next[index] = { file: label, kind, start: 0, end: null };
    commit(next);
    say(`Card ${index + 1} now reads ${nameOf(label)}`);
  }

  /**
   * Move a card to another place in the list.
   *
   * @param {number} from - Its index.
   * @param {number} to - The index it lands before.
   * @returns {void}
   */
  function moveCard(from, to) {
    if (from === to || from + 1 === to) return;
    const next = cards.map((card) => ({ ...card }));
    const [moved] = next.splice(from, 1);
    next.splice(to > from ? to - 1 : to, 0, moved);
    commit(next);
  }

  /**
   * The words under one card's name: its size before and after, and its kept span.
   *
   * @param {object} card - The card.
   * @param {object|null} read - What the server said about its file.
   * @param {[number, number]|null} span - The span being dragged, in place of the card's own.
   * @returns {{text: string, hint: string}} The line, and its hover.
   */
  function metaOf(card, read, span = null) {
    if (!read) return { text: "reading...", hint: "" };
    const parts = [];
    const hints = [];
    if (card.kind !== "audio" && read.width && read.height) {
      const [wide, high] = targetSize(read.width, read.height, sizeRule(node));
      parts.push(`${read.width}×${read.height} → ${wide}×${high}`);
      hints.push(`${read.width}x${read.height} in the file, ${wide}x${high} on ${card.kind}_${card.slot}`);
    }
    if (card.kind !== "image") {
      const [first, last] = span ?? spanOf(card.start, card.end, Number(read.duration) || 0);
      parts.push(`${(last - first).toFixed(2)} s`);
      hints.push(`keeps ${clock(first)} to ${clock(last)} of ${clock(read.duration)}`
        + (read.fps ? ` at ${Number(read.fps).toFixed(3).replace(/\.?0+$/, "")} fps` : "")
        + (read.sample_rate ? ` at ${read.sample_rate} Hz` : ""));
    }
    return { text: parts.join(" · "), hint: hints.join("; ") };
  }

  /**
   * One card.
   *
   * @param {object} card - The card.
   * @param {number} index - Its place in the list.
   * @returns {object} Its view: the element and the repaint of its well.
   */
  function createCard(card, index) {
    const element = el("div", "position:relative;display:flex;flex-direction:column;gap:4px;padding:5px;"
      + `min-width:0;border-radius:8px;background:${CARD_LOOK.surface};border:1px solid ${CARD_LOOK.edge};`
      + `box-shadow:${CARD_LOOK.shine}`);
    const well = el("div", `position:relative;aspect-ratio:${WELL_RATIO};border-radius:6px;overflow:hidden;`
      + `background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well};touch-action:none`);
    const canvas = el("canvas", "position:absolute;inset:0;width:100%;height:100%;display:block");
    well.appendChild(canvas);
    let picture = null;
    let pictureEdge = 0;
    /**
     * Load the picture at the smallest thumbnail edge covering `pixels`, never a smaller one than shown.
     *
     * @param {number} pixels - Device pixels the well's longer side is drawn at.
     * @returns {void}
     */
    const showPicture = (pixels) => {
      const edge = THUMB_EDGES.find((size) => size >= pixels) ?? THUMB_EDGES[THUMB_EDGES.length - 1];
      if (!picture || edge <= pictureEdge) return;
      pictureEdge = edge;
      picture.src = thumbnailUrl({ label: card.file, mtime: "" }, edge);
    };
    if (card.kind === "image") {
      picture = el("img", "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:block");
      picture.alt = nameOf(card.file);
      picture.draggable = false;
      showPicture(cardWidth);
      picture.addEventListener("load", () => repaint());
      well.insertBefore(picture, canvas);
    }
    const badge = cardChip(`${card.kind} ${card.slot}`, "accent");
    badge.style.cssText += ";position:absolute;left:4px;top:4px;pointer-events:none";
    const remove = wellButton("×", `Remove ${nameOf(card.file)}`, () => {
      commit(cards.filter((unused, at) => at !== index));
      say(`Removed ${nameOf(card.file)}`);
    });
    well.append(badge, remove);

    const name = el("div", "display:flex;align-items:center;gap:4px;min-width:0;cursor:grab");
    name.draggable = true;
    name.title = `${card.file}\nDrag to reorder; double-click to pick another file`;
    const nameText = el("div", "flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"
      + `font-weight:600;color:${CARD_LOOK.text}`, nameOf(card.file));
    name.append(nameText);
    name.addEventListener("dblclick", () => openPicker({ replace: index }));
    name.addEventListener("dragstart", (event) => {
      event.dataTransfer.setData(CARD_DRAG, String(index));
      event.dataTransfer.effectAllowed = "move";
    });
    const meta = el("div", `min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:11px;`
      + `color:${CARD_LOOK.muted};font-variant-numeric:tabular-nums`);
    element.append(well, name, meta);
    element.addEventListener("mouseenter", () => { remove.style.opacity = "1"; });
    element.addEventListener("mouseleave", () => { remove.style.opacity = "0"; });

    let read = null;
    let span = null;
    let playhead = null;

    /**
     * Loop the span the card keeps: a clip muted in a popup above the card, a sound aloud, and
     * a playhead across the well.
     *
     * @returns {void}
     */
    function startPlayback() {
      const length = Number(read?.duration) || 0;
      if (disposed || dragging || !(length > 0) || !element.isConnected) return;
      stopHover();
      const [first, last] = spanOf(card.start, card.end, length);
      const clip = card.kind === "video";
      const media = el(clip ? "video" : "audio");
      media.preload = "auto";
      media.loop = true;
      let pop = null;
      if (clip) {
        media.muted = true;
        media.playsInline = true;
        media.style.cssText = "display:block;width:100%;border-radius:5px;background:#000";
        const across = Math.min(POP_MAX, Math.max(POP_MIN, well.getBoundingClientRect().width * 1.6));
        const caption = el("div", `padding:4px 2px 0;font:11px/1.3 ${SANS};color:${CARD_LOOK.muted};`
          + "font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis",
        `${nameOf(card.file)} · ${clock(first)} to ${clock(last)}`);
        pop = el("div", `position:fixed;z-index:10000;width:${Math.round(across)}px;padding:5px;`
          + `box-sizing:border-box;pointer-events:none;${FLOATING_PANEL}`);
        if (read.width && read.height) media.style.aspectRatio = `${read.width} / ${read.height}`;
        pop.append(media, caption);
        pop.style.visibility = "hidden";
        document.body.appendChild(pop);
      }
      const state = { index, frame: 0, stop: null };
      const place = () => {
        const box = element.getBoundingClientRect();
        const wide = pop.offsetWidth;
        const high = pop.offsetHeight;
        const left = Math.min(window.innerWidth - wide - 4, Math.max(4, box.left + box.width / 2 - wide / 2));
        let top = box.top - high - POP_GAP;
        if (top < 4) top = Math.min(window.innerHeight - high - 4, box.bottom + POP_GAP);
        pop.style.left = `${Math.round(left)}px`;
        pop.style.top = `${Math.round(top)}px`;
      };
      const tick = () => {
        if (hover !== state) return;
        const box = element.getBoundingClientRect();
        const inside = pointer && pointer.x >= box.left && pointer.x <= box.right
          && pointer.y >= box.top && pointer.y <= box.bottom;
        if (!element.isConnected || !inside) {
          stopHover();
          return;
        }
        if (media.readyState >= 1) {
          if (media.currentTime >= last - 0.02 || media.currentTime < first - 0.25) media.currentTime = first;
          playhead = media.currentTime;
          repaint();
        }
        if (pop) place();
        state.frame = requestAnimationFrame(tick);
      };
      state.stop = () => {
        cancelAnimationFrame(state.frame);
        media.pause();
        media.removeAttribute("src");
        media.load();
        pop?.remove();
        playhead = null;
        if (!disposed && element.isConnected) repaint();
      };
      hover = state;
      media.addEventListener("loadedmetadata", () => {
        media.currentTime = first;
      }, { once: true });
      media.addEventListener("playing", () => {
        if (pop) pop.style.visibility = "visible";
      }, { once: true });
      media.addEventListener("error", () => {
        if (hover === state) stopHover();
      });
      media.src = mediaUrl(card.file);
      media.play().catch((error) => {
        if (error?.name !== "AbortError" && hover === state) stopHover();
      });
      state.frame = requestAnimationFrame(tick);
    }

    /**
     * Draw the well: the crop over a picture, or the strip or waveform and the trim.
     *
     * @returns {void}
     */
    function repaint() {
      const ratio = surfaceRatio(canvas);
      const width = Math.max(1, well.clientWidth);
      const height = Math.max(1, well.clientHeight);
      const wide = Math.max(1, Math.round(width * ratio));
      const high = Math.max(1, Math.round(height * ratio));
      if (width > 1) showPicture(Math.max(wide, high));
      if (canvas.width !== wide || canvas.height !== high) {
        canvas.width = wide;
        canvas.height = high;
      }
      const context = canvas.getContext("2d");
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, width, height);
      const theme = readTheme();
      const words = metaOf(card, read, span);
      meta.textContent = words.text;
      meta.title = words.hint;
      if (card.kind === "image") drawCrop(context, width, height, theme);
      else if (read) {
        drawMedia(context, width, height, theme);
        drawTrim(context, width, height, theme);
      }
    }

    /**
     * Outline the part of a picture a `fill and crop` keeps.
     *
     * @returns {void}
     */
    function drawCrop(context, width, height, theme) {
      const rule = sizeRule(node);
      if (!read?.width || !picture?.naturalWidth || rule.aspect === "source" || rule.resizeMode !== "fill and crop") return;
      const scale = Math.min(width / read.width, height / read.height);
      const shownWidth = read.width * scale;
      const shownHeight = read.height * scale;
      const left = (width - shownWidth) / 2;
      const top = (height - shownHeight) / 2;
      const [aim, aimHeight] = targetSize(read.width, read.height, rule);
      const shape = aim / aimHeight;
      const keptWidth = Math.min(shownWidth, shownHeight * shape);
      const keptHeight = keptWidth / shape;
      const [vertical, horizontal] = rule.align.split(" ");
      const x = left + (shownWidth - keptWidth) * (ALIGN_X[horizontal] ?? 0.5);
      const y = top + (shownHeight - keptHeight) * (ALIGN_Y[vertical] ?? 0.5);
      context.fillStyle = "rgba(0,0,0,0.55)";
      context.fillRect(left, top, shownWidth, y - top);
      context.fillRect(left, y + keptHeight, shownWidth, top + shownHeight - y - keptHeight);
      context.fillRect(left, y, x - left, keptHeight);
      context.fillRect(x + keptWidth, y, left + shownWidth - x - keptWidth, keptHeight);
      context.strokeStyle = theme.fg;
      context.setLineDash([4, 3]);
      context.strokeRect(x + 0.5, y + 0.5, keptWidth - 1, keptHeight - 1);
      context.setLineDash([]);
    }

    /**
     * Draw a clip's filmstrip across the well, and a waveform along its foot or over all of it.
     *
     * @returns {void}
     */
    function drawMedia(context, width, height, theme) {
      const strip = read.stripImage;
      const tiles = Number(read.tiles) || 0;
      let waveTop = 0;
      if (strip && tiles) {
        const tileWidth = strip.naturalWidth / tiles;
        const tileHeight = strip.naturalHeight;
        const slot = width / tiles;
        for (let index = 0; index < tiles; index += 1) {
          const cover = Math.max(slot / tileWidth, height / tileHeight);
          const sourceWidth = slot / cover;
          const sourceHeight = height / cover;
          context.drawImage(
            strip, index * tileWidth + (tileWidth - sourceWidth) / 2, (tileHeight - sourceHeight) / 2,
            sourceWidth, sourceHeight, index * slot, 0, Math.ceil(slot), height,
          );
        }
        waveTop = height * 0.72;
      }
      const peaks = Array.isArray(read.peaks) ? read.peaks : [];
      if (!peaks.length) return;
      const band = height - waveTop;
      const middle = waveTop + band / 2;
      if (waveTop > 0) {
        context.fillStyle = "rgba(0,0,0,0.45)";
        context.fillRect(0, waveTop, width, band);
      }
      context.fillStyle = theme.accent ?? theme.fg;
      const step = width / peaks.length;
      for (let index = 0; index < peaks.length; index += 1) {
        const reach = Math.max(0.5, peaks[index] * band * 0.46);
        context.fillRect(index * step, middle - reach, Math.max(1, step - 0.3), reach * 2);
      }
    }

    /**
     * Dim what a trim leaves out and draw its two edges.
     *
     * @returns {void}
     */
    function drawTrim(context, width, height, theme) {
      const length = Number(read.duration) || 0;
      if (!(length > 0)) return;
      const [first, last] = span ?? spanOf(card.start, card.end, length);
      const left = (first / length) * width;
      const right = (last / length) * width;
      context.fillStyle = "rgba(0,0,0,0.62)";
      context.fillRect(0, 0, left, height);
      context.fillRect(right, 0, width - right, height);
      context.strokeStyle = theme.fg;
      context.lineWidth = 1;
      context.strokeRect(left + 0.5, 0.5, Math.max(1, right - left - 1), height - 1);
      for (const x of [left, right]) {
        context.fillStyle = theme.fg;
        context.fillRect(x - 2, height / 2 - 9, 4, 18);
      }
      if (playhead !== null && !span) {
        context.fillStyle = theme.accent ?? theme.fg;
        context.fillRect((playhead / length) * width - 1, 0, 2, height);
      }
      if (span && read.stripImage && read.tiles && dragging?.edge !== "both") {
        const at = dragging?.edge === "end" ? last : first;
        const tiles = Number(read.tiles);
        const index = Math.min(tiles - 1, Math.max(0, Math.floor((at / length) * tiles)));
        const tileWidth = read.stripImage.naturalWidth / tiles;
        const tileHeight = read.stripImage.naturalHeight;
        const peekHeight = Math.min(height * 0.62, 64);
        const peekWidth = peekHeight * (tileWidth / tileHeight);
        const x = Math.min(width - peekWidth - 2, Math.max(2, (dragging?.edge === "end" ? right : left) - peekWidth / 2));
        context.drawImage(read.stripImage, index * tileWidth, 0, tileWidth, tileHeight, x, 3, peekWidth, peekHeight);
        context.strokeStyle = theme.fg;
        context.strokeRect(x + 0.5, 3.5, peekWidth - 1, peekHeight - 1);
      }
    }

    /**
     * The time under a pointer, held to the file.
     *
     * @param {PointerEvent} event - The pointer.
     * @returns {number} Seconds.
     */
    function timeAt(event) {
      const box = well.getBoundingClientRect();
      const fraction = Math.min(1, Math.max(0, (event.clientX - box.left) / Math.max(1, box.width)));
      return fraction * (Number(read?.duration) || 0);
    }

    /**
     * What a press at a pointer would take hold of: an edge, or the whole trimmed span.
     *
     * @param {PointerEvent} event - The pointer.
     * @returns {{edge: string, at: number, first: number, last: number}|null} Null for a file
     *   with no length yet.
     */
    function gripAt(event) {
      const length = Number(read?.duration) || 0;
      if (!(length > 0)) return null;
      const box = well.getBoundingClientRect();
      const [first, last] = spanOf(card.start, card.end, length);
      const pixels = box.width / length;
      const at = timeAt(event);
      const reach = HANDLE_REACH * (box.width / Math.max(1, well.clientWidth));
      const nearStart = Math.abs((at - first) * pixels);
      const nearEnd = Math.abs((at - last) * pixels);
      let edge;
      if (Math.min(nearStart, nearEnd) <= reach) edge = nearStart <= nearEnd ? "start" : "end";
      else if (at > first && at < last) edge = "both";
      else edge = at <= first ? "start" : "end";
      return { edge, at, first, last };
    }

    if (card.kind !== "image") {
      well.title = "Hover plays, edges trim";
      well.addEventListener("pointerdown", (event) => {
        if (event.button === 1) {
          app.canvas?.processMouseDown?.(event);
          return;
        }
        const grip = event.button === 0 ? gripAt(event) : null;
        if (!grip) return;
        event.preventDefault();
        event.stopPropagation();
        stopHover();
        const { edge, at, first, last } = grip;
        well.style.cursor = edge === "both" ? "grabbing" : "ew-resize";
        dragging = { edge, grab: at, first, last, pointer: event.pointerId, card: index };
        span = edge === "start" ? [Math.min(at, last - MIN_SPAN), last]
          : edge === "end" ? [first, Math.max(at, first + MIN_SPAN)] : [first, last];
        try { well.setPointerCapture(event.pointerId); } catch { /* the pointer already left */ }
        repaint();
      });
      const move = (event) => {
        if (!dragging) {
          const grip = gripAt(event);
          well.style.cursor = !grip ? "" : grip.edge === "both" ? "grab" : "ew-resize";
          return;
        }
        if (dragging.card !== index || event.pointerId !== dragging.pointer) return;
        if (!(event.buttons & 1)) {
          finish();
          return;
        }
        const length = Number(read?.duration) || 0;
        const at = timeAt(event);
        if (dragging.edge === "start") span = [Math.max(0, Math.min(at, dragging.last - MIN_SPAN)), dragging.last];
        else if (dragging.edge === "end") span = [dragging.first, Math.min(length, Math.max(at, dragging.first + MIN_SPAN))];
        else {
          const kept = dragging.last - dragging.first;
          const begin = Math.min(length - kept, Math.max(0, dragging.first + at - dragging.grab));
          span = [begin, begin + kept];
        }
        repaint();
      };
      const finish = () => {
        if (!dragging || dragging.card !== index) return;
        const length = Number(read?.duration) || 0;
        const [first, last] = span ?? [dragging.first, dragging.last];
        well.style.cursor = dragging.edge === "both" ? "grab" : "ew-resize";
        dragging = null;
        span = null;
        const next = cards.map((entry) => ({ ...entry }));
        next[index].start = first <= 0.0005 ? 0 : first;
        next[index].end = last >= length - 0.0005 ? null : last;
        if (next[index].start !== cards[index].start || next[index].end !== cards[index].end) {
          replayCard = index;
          commit(next);
        } else startPlayback();
      };
      well.addEventListener("pointermove", move);
      well.addEventListener("pointerleave", () => { if (!dragging) well.style.cursor = ""; });
      well.addEventListener("pointerup", finish);
      well.addEventListener("pointercancel", finish);
      well.addEventListener("lostpointercapture", finish);
      well.addEventListener("dblclick", (event) => {
        event.stopPropagation();
        const next = cards.map((entry) => ({ ...entry }));
        next[index].start = 0;
        next[index].end = null;
        replayCard = index;
        commit(next);
      });
      // A pointer resting on the card plays its span; one arriving by a redraw starts it on a move.
      const wait = () => {
        if (dragging || hover?.index === index || hoverWait) return;
        hoverWait = setTimeout(() => {
          hoverWait = 0;
          startPlayback();
        }, HOVER_PLAY_MS);
      };
      element.addEventListener("pointerenter", wait);
      element.addEventListener("pointermove", wait);
      element.addEventListener("pointerleave", () => {
        if (hover?.index === index || hoverWait) stopHover();
      });
    } else {
      well.title = "Double-click to pick another picture";
      well.addEventListener("dblclick", () => openPicker({ replace: index }));
    }

    element.addEventListener("dragover", (event) => {
      if (!event.dataTransfer?.types?.includes(CARD_DRAG)) return;
      event.preventDefault();
      element.style.borderColor = CARD_LOOK.rule;
    });
    element.addEventListener("dragleave", () => { element.style.borderColor = CARD_LOOK.edge; });
    element.addEventListener("drop", (event) => {
      if (!event.dataTransfer?.types?.includes(CARD_DRAG)) return;
      event.preventDefault();
      event.stopPropagation();
      element.style.borderColor = CARD_LOOK.edge;
      const from = Number(event.dataTransfer.getData(CARD_DRAG));
      const box = element.getBoundingClientRect();
      const after = event.clientX > box.left + box.width / 2;
      if (Number.isInteger(from)) moveCard(from, index + (after ? 1 : 0));
    });

    factsOf(card.file).then((answer) => {
      if (disposed) return;
      read = answer;
      if (!answer) {
        meta.textContent = "could not be read";
        meta.style.color = themeVar("warning");
        return;
      }
      repaint();
      if (replayCard === index) {
        replayCard = -1;
        startPlayback();
      }
    });
    return { element, repaint };
  }

  /**
   * The + card that adds files, by a press or by dropping them on it.
   *
   * @returns {HTMLElement} The card.
   */
  function createAddCard() {
    const element = el("button", `display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;`
      + `min-width:0;aspect-ratio:${WELL_RATIO};border-radius:8px;cursor:pointer;padding:8px;`
      + `border:1.5px dashed ${CARD_LOOK.edge};background:${CARD_LOOK.inset};color:${CARD_LOOK.muted};font:12px/1.35 ${SANS}`);
    element.type = "button";
    element.title = "Add or drop files";
    const plus = el("div", `font:300 30px/1 ${SANS};color:${CARD_LOOK.title}`, "+");
    const words = el("div", "text-align:center", cards.length ? "Add a reference" : "Add pictures, clips or sounds");
    element.append(plus, words);
    element.addEventListener("click", () => openPicker({ replace: null }));
    element.onmouseenter = () => { element.style.borderColor = CARD_LOOK.rule; };
    element.onmouseleave = () => { element.style.borderColor = CARD_LOOK.edge; };
    return element;
  }

  /**
   * Draw every card from the widget.
   *
   * @returns {void}
   */
  function render() {
    if (disposed) return;
    stopHover();
    const read = readCards(findWidget(node, CARDS_WIDGET)?.value);
    cards = read.cards;
    readable = read.readable;
    views.length = 0;
    const fragment = document.createDocumentFragment();
    cards.forEach((card, index) => {
      const view = createCard(card, index);
      views.push(view);
      fragment.appendChild(view.element);
    });
    fragment.appendChild(createAddCard());
    grid.replaceChildren(fragment);
    const counts = KINDS.map((kind) => [kind, cards.filter((card) => card.kind === kind).length]).filter(([, count]) => count);
    summary.textContent = counts.length
      ? counts.map(([kind, count]) => `${count} ${KIND_WORDS[kind]}${count === 1 ? "" : "s"}`).join(" · ")
      : "no references yet";
    if (!readable) say("Some of the saved list could not be read and is not shown; it is kept as it was.", true);
    requestAnimationFrame(() => views.forEach((view) => view.repaint()));
  }

  /**
   * Repaint every card's well once a frame, for a resize, a zoom or a settings change.
   *
   * @returns {void}
   */
  function repaintAll() {
    if (frame || disposed) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      views.forEach((view) => view.repaint());
    });
  }

  const resize = new ResizeObserver(() => repaintAll());
  resize.observe(grid);
  const stopRatio = watchSurfaceRatio(grid, () => repaintAll());
  const stopTheme = onThemeChange(() => repaintAll());
  const releaseWheel = captureWheel(root, (event) => {
    if (grid.scrollHeight <= grid.clientHeight) return false;
    const before = grid.scrollTop;
    grid.scrollTop += wheelPixels(event, grid).y;
    return grid.scrollTop !== before;
  });
  root.addEventListener("pointermove", (event) => {
    pointer = { x: event.clientX, y: event.clientY };
  });
  root.addEventListener("pointerleave", () => {
    pointer = null;
  });
  root.addEventListener("contextmenu", (event) => event.preventDefault());
  root.addEventListener("pointerdown", (event) => {
    if (event.button === 1) app.canvas?.processMouseDown?.(event);
  });

  // Files from the desktop are uploaded and added; a tile from the picker is added as it is.
  const accepts = (event) => {
    const types = Array.from(event.dataTransfer?.types ?? []);
    return types.includes("Files") || types.includes(DRAG_TYPE);
  };
  root.addEventListener("dragover", (event) => {
    if (!accepts(event)) return;
    event.preventDefault();
    event.stopPropagation();
    root.style.outline = `2px dashed ${CARD_LOOK.rule}`;
  });
  root.addEventListener("dragleave", (event) => {
    if (!root.contains(event.relatedTarget)) root.style.outline = "";
  });
  root.addEventListener("drop", async (event) => {
    root.style.outline = "";
    if (!accepts(event)) return;
    event.preventDefault();
    event.stopPropagation();
    const tile = event.dataTransfer.getData(DRAG_TYPE);
    if (tile) {
      addFiles([tile]);
      return;
    }
    const files = Array.from(event.dataTransfer.files ?? []);
    if (!files.length) return;
    say(`Uploading ${files.length} file${files.length === 1 ? "" : "s"}...`);
    const { labels, failed } = await uploadFiles(files);
    if (disposed) return;
    if (labels.length) addFiles(labels);
    if (failed.length) say(`${failed.join(", ")} could not be added`, true);
  });

  chainWidgetCallback(node, CARDS_WIDGET, () => {
    if (!dragging) render();
  }, EXT_NAME);
  for (const name of SIZE_WIDGETS) chainWidgetCallback(node, name, () => repaintAll(), EXT_NAME);

  return {
    element: root,
    height: PANEL_HEIGHT,
    minWidth: 270,
    openWidth: OPEN_WIDTH,
    addFiles,
    replaceFile,
    refresh: () => render(),
    dispose() {
      stopHover();
      disposed = true;
      if (frame) cancelAnimationFrame(frame);
      resize.disconnect();
      stopRatio();
      stopTheme();
      releaseWheel();
    },
  };
}

// The picker window open for each node, with what a pick does.
const pickers = new Map();

/**
 * Open the file picker for one node.
 *
 * @param {object} node - The node.
 * @param {object} panel - Its panel.
 * @param {{replace: number|null}} mode - Add files, or replace the card at an index.
 * @returns {void}
 */
function openPicker(node, panel, mode) {
  let entry = pickers.get(node);
  if (!entry) {
    const close = () => {
      entry?.browser.dispose();
      entry?.window.dispose();
      pickers.delete(node);
    };
    const win = createFloatingWindow({
      title: "Add references",
      badge: `${node.title ?? "Load References"} #${node.id}`,
      width: 760,
      height: 560,
      minWidth: 420,
      minHeight: 320,
      storageKey: WINDOW_KEY,
      logName: EXT_NAME,
      onClose: close,
    });
    const browser = createAssetBrowser({
      logName: EXT_NAME,
      roles: [],
      acceptFiles: true,
      pickOnPress: true,
      onChoose: (chosen) => {
        const current = pickers.get(node);
        if (current?.mode.replace !== null && current?.mode.replace !== undefined) {
          panel.replaceFile(current.mode.replace, chosen.label);
          current.window.close();
          return;
        }
        panel.addFiles([chosen.label]);
      },
      onUpload: (sent) => {
        const current = pickers.get(node);
        if (current?.mode.replace !== null && current?.mode.replace !== undefined) {
          panel.replaceFile(current.mode.replace, sent[0].label);
          current.window.close();
          return;
        }
        panel.addFiles(sent.map((entry) => entry.label));
      },
    });
    browser.element.style.flex = "1 1 auto";
    browser.element.style.minHeight = "0";
    win.body.appendChild(browser.element);
    entry = { window: win, browser, mode, close };
    pickers.set(node, entry);
  }
  entry.mode = mode;
  entry.window.open();
  entry.browser.refresh();
}

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_ID) return;
    const proto = nodeType.prototype;
    if (proto.__was_load_references_wrapped) return;
    proto.__was_load_references_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        const node = this;
        setWidgetHidden(findWidget(node, CARDS_WIDGET), true);
        let panel = null;
        panel = createPanel(node, (mode) => openPicker(node, panel, mode));
        appendInterfaceWidget(node, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });
        const originalOnConfigure = node.onConfigure;
        node.onConfigure = function (...args) {
          const configured = originalOnConfigure?.apply(this, args);
          try {
            if (!graphLoading()) panel.refresh();
          } catch (error) {
            console.error(`[${EXT_NAME}] Failed to redraw after a paste:`, error);
          }
          return configured;
        };
        const originalOnRemoved = node.onRemoved;
        node.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          try {
            if (!graphLoading()) pickers.get(node)?.close();
            panel.dispose();
          } catch (error) {
            console.error(`[${EXT_NAME}] Failed to release the panel:`, error);
          }
          return removed;
        };
        panel.refresh();
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the panel:`, error);
      }
      return result;
    };
  },
});
