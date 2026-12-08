/**
 * The block builder drawn on Conditioning Stem Builder.
 *
 * The node's `prompt` widget is its whole state: `<stem:key>` tags, plain text, and
 * `<save:key|ann.png [input]>text</save>` blocks with their reference files after the key. The
 * panel shows each as a block.
 */

import { CARD_LOOK, CHIP_TONES, cardChip, cardRule } from "./interface/card.mjs";
import { captureWheel, wheelPixels } from "./interface/pointer.mjs";
import { openPopupMenu } from "./interface/popup_menu.mjs";
import { withGraphChange } from "./interface/region.mjs";
import { openStemWindow } from "./interface/stem_window.mjs";
import { themeVar } from "./interface/theme.mjs";
import { appendInterfaceWidget, chainWidgetCallback } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.ConditioningStems";
const NODE_ID = "WASConditioningStemBuilder";
// The node whose stem menu lists the library.
const LIBRARY_NODE = "WASLoadConditioningStem";
const NO_STEMS = "No Conditioning Stems";

const UI_WIDGET_NAME = "was_conditioning_stems_ui";
const UI_WIDGET_TYPE = "was_conditioning_stems";

// Height the panel opens at, in node units, and the narrowest its blocks stay readable in.
const PANEL_HEIGHT = 300;
const PANEL_MIN_WIDTH = 340;

// A stem named, or text saved as one, inside the prompt. Matches the node's own reading.
const MARK = /<save:\s*([^<>\r\n]{1,4000}?)\s*>([\s\S]*?)<\/save>|<stem:\s*([^<>:\r\n]{1,300}?)\s*(?::\s*(\d+(?:\.\d+)?)\s*)?>|<blend:\s*([^<>:|\r\n]{1,300}?)\s*\|\s*([^<>:|\r\n]{1,300}?)\s*(?::\s*(\d+(?:\.\d+)?)\s*)?>/gi;

// The kind a stem's top folder names, and the colour each kind's block carries.
const KINDS = ["subject", "scene", "look", "motion", "sound", "music", "other"];
const KIND_COLOURS = {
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
 * The node's prompt widget.
 *
 * @param {object} node - The builder node.
 * @returns {object|undefined} The widget.
 */
function promptWidget(node) {
  return (node?.widgets ?? []).find((widget) => widget?.name === "prompt");
}

/**
 * An element with a style.
 *
 * @param {string} tag - The element's tag.
 * @param {string} css - Its inline style.
 * @param {string} [text] - Its text.
 * @returns {HTMLElement} The element.
 */
function el(tag, css, text) {
  const node = document.createElement(tag);
  node.style.cssText = css;
  if (text !== undefined) node.textContent = text;
  return node;
}

/**
 * The kind the first folder naming one gives, as `minimax-h3-video/sound/rain` is a sound.
 *
 * @param {string} key - The stem's key.
 * @returns {string} One of `KINDS`.
 */
function kindOf(key) {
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
 * @returns {{type: string, key: string, text: string, weight?: number, files?: string[]}[]} `stem`,
 *   `save`, `blend` and `text` blocks; a stem carries the strength it is placed at, and a save
 *   the labels of its reference files.
 */
function parse(prompt) {
  const text = String(prompt ?? "");
  const blocks = [];
  let at = 0;
  MARK.lastIndex = 0;
  for (let match = MARK.exec(text); match; match = MARK.exec(text)) {
    const before = text.slice(at, match.index).trim();
    if (before) blocks.push({ type: "text", key: "", text: before });
    if (match[1] !== undefined) {
      const [key, ...files] = match[1].split("|").map((part) => part.trim());
      if (key) blocks.push({ type: "save", key, text: match[2].trim(), files: files.filter(Boolean) });
      else if (match[2].trim()) blocks.push({ type: "text", key: "", text: match[2].trim() });
    } else if (match[5] !== undefined) {
      blocks.push({
        type: "blend", key: match[5].trim(), second: match[6].trim(), text: "",
        weight: match[7] ? Math.min(1, Number(match[7])) : 0.5,
      });
    } else blocks.push({ type: "stem", key: match[3].trim(), text: "", weight: match[4] ? Number(match[4]) : 1 });
    at = match.index + match[0].length;
  }
  const rest = text.slice(at).trim();
  if (rest) blocks.push({ type: "text", key: "", text: rest });
  return blocks;
}

/**
 * Blocks as the prompt text the node reads.
 *
 * @param {{type: string, key: string, text: string}[]} blocks - The blocks, in order.
 * @returns {string} The prompt.
 */
function compose(blocks) {
  return blocks.map((block) => {
    if (block.type === "stem") {
      const weight = Number(block.weight);
      return Number.isFinite(weight) && weight !== 1 ? `<stem:${block.key}:${weight}>` : `<stem:${block.key}>`;
    }
    if (block.type === "blend") {
      const bias = Number(block.weight);
      return `<blend:${block.key}|${block.second}:${Number.isFinite(bias) ? Math.max(0, Math.min(1, bias)) : 0.5}>`;
    }
    if (block.type === "save") {
      const files = (block.files ?? []).map((label) => String(label).replace(/[<>|\r\n]/g, "").trim()).filter(Boolean);
      return `<save:${[block.key, ...files].join("|")}>${block.text}</save>`;
    }
    return block.text;
  }).filter((part) => part.trim()).join("\n\n");
}

/**
 * The stems the library holds, read from the Load Conditioning Stem menu.
 *
 * @returns {string[]} Their keys.
 */
function library() {
  try {
    const spec = window.LiteGraph?.registered_node_types?.[LIBRARY_NODE]?.nodeData?.input?.required?.stem;
    const options = Array.isArray(spec?.[0]) ? spec[0] : spec?.[1]?.options;
    return (Array.isArray(options) ? options : []).map(String).filter((key) => key && key !== NO_STEMS);
  } catch (error) {
    console.error(`[${EXT_NAME}] Failed to read the stem library:`, error);
    return [];
  }
}

/**
 * A small button on a block or the header.
 *
 * @param {string} label - Its words or glyph.
 * @param {string} title - Its hover text.
 * @param {() => void} onPress - Called when pressed.
 * @param {boolean} [accent] - Drawn in the accent tone.
 * @returns {HTMLElement} The button.
 */
function button(label, title, onPress, accent = false) {
  const tone = accent ? CHIP_TONES.accent : CHIP_TONES.plain;
  const node = el("button", "flex:none;font:600 11px/1.5 system-ui,sans-serif;padding:2px 9px;border-radius:999px;"
    + `border:1px solid ${CARD_LOOK.edge};background:${tone.background};color:${tone.color};cursor:pointer;`
    + "white-space:nowrap", label);
  node.type = "button";
  node.title = title;
  node.addEventListener("pointerdown", (event) => event.stopPropagation());
  node.addEventListener("click", (event) => {
    event.stopPropagation();
    try {
      onPress(event);
    } catch (error) {
      console.error(`[${EXT_NAME}] A button failed:`, error);
    }
  });
  return node;
}

/**
 * The builder panel for one node.
 *
 * @param {object} node - The Conditioning Stem Builder node.
 * @returns {{element: HTMLElement, height: number, minWidth: number, refresh: () => void, dispose: () => void}}
 *   The panel.
 */
function createPanel(node) {
  const root = el("div", "display:flex;flex-direction:column;gap:6px;width:100%;height:100%;box-sizing:border-box;"
    + "padding:8px;font:12px/1.4 system-ui,sans-serif;min-width:0;min-height:0");
  root.tabIndex = 0;

  const header = el("div", "display:flex;align-items:center;gap:6px;flex-wrap:wrap;min-width:0");
  const title = el("span", `font:650 12px/1.3 system-ui,sans-serif;letter-spacing:0.04em;text-transform:uppercase;color:${CARD_LOOK.title}`,
    "Stems");
  const summary = el("span", `flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:${CARD_LOOK.muted}`);
  header.append(title, summary);
  const list = el("div", "flex:1 1 auto;min-height:0;overflow-y:auto;display:flex;flex-direction:column;gap:6px;"
    + "padding-right:2px");
  root.append(header, cardRule(), list);

  const read = () => parse(promptWidget(node)?.value);
  const commit = (blocks) => {
    const widget = promptWidget(node);
    const next = compose(blocks);
    if (widget && widget.value !== next) {
      withGraphChange(() => {
        widget.value = next;
        widget.callback?.(next);
      });
      node.setDirtyCanvas?.(true, true);
    }
    draw();
  };

  const addStem = (event) => {
    const keys = library();
    const items = [];
    if (!keys.length) {
      items.push({ label: "No stems saved yet", detail: "Save one with Save Conditioning Stem, then press R", disabled: true });
    }
    let folder = null;
    for (const key of keys) {
      const top = key.includes("/") ? key.slice(0, key.lastIndexOf("/")) : "";
      if (top !== folder) {
        folder = top;
        items.push({ header: top || "Library" });
      }
      items.push({
        label: key.slice(key.lastIndexOf("/") + 1),
        detail: kindOf(key),
        colour: KIND_COLOURS[kindOf(key)],
        onSelect: () => commit([...read(), { type: "stem", key, text: "", weight: 1 }]),
      });
    }
    openPopupMenu({ items, x: event.clientX, y: event.clientY, logName: EXT_NAME });
  };
  header.append(
    button("Open builder", "Open the builder in a window: stems by folder, drag and drop, blends", () => {
      openStemWindow({
        node, read, commit, library, kindOf, parse, colours: KIND_COLOURS, logName: EXT_NAME,
        text: () => String(promptWidget(node)?.value ?? ""),
        onChange: (listener) => chainWidgetCallback(node, "prompt", listener, EXT_NAME),
      });
    }, true),
    button("+ Stem", "Add a saved stem from the library", addStem),
    button("+ Text", "Add a block of typed text, encoded when the node runs",
      () => commit([...read(), { type: "text", key: "", text: "new text" }])),
  );

  function blockRow(block, index, blocks) {
    const kind = block.type === "text" ? "text" : kindOf(block.key);
    const colour = KIND_COLOURS[kind];
    const row = el("div", `display:flex;flex-direction:column;gap:4px;padding:6px 8px;border-radius:8px;min-width:0;`
      + `background:${CARD_LOOK.surface};border:1px solid ${CARD_LOOK.edge};box-shadow:${CARD_LOOK.shine};`
      + `border-left:4px solid ${colour}`);
    const top = el("div", "display:flex;align-items:center;gap:6px;min-width:0");
    const chip = cardChip(
      block.type === "save" ? `saves as ${kind}` : block.type === "blend" ? "blend" : kind,
      block.type === "text" ? "plain" : "accent");
    const shown = block.type === "text" ? "typed text"
      : block.type === "blend" ? `${block.key}  +  ${block.second}`
        : block.files?.length ? `${block.key} · ${block.files.length} reference${block.files.length === 1 ? "" : "s"}`
          : block.key;
    const name = el("span", "flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"
      + `font-weight:600;color:${CARD_LOOK.text}`, shown);
    name.title = block.type === "text" ? "Encoded every run" : shown;
    const move = (step) => {
      const next = [...blocks];
      const [taken] = next.splice(index, 1);
      next.splice(index + step, 0, taken);
      commit(next);
    };
    top.append(chip, name);
    if (block.type === "stem" || block.type === "blend") {
      const strength = el("input", `flex:none;width:52px;box-sizing:border-box;padding:2px 4px;border-radius:6px;`
        + `border:1px solid ${CARD_LOOK.edge};background:${CARD_LOOK.inset};color:${CARD_LOOK.text};`
        + "font:11px system-ui,sans-serif;text-align:right");
      strength.type = "number";
      strength.min = "0";
      strength.max = "1";
      strength.step = "0.05";
      strength.value = String(Number.isFinite(Number(block.weight)) ? Number(block.weight) : 1);
      strength.title = block.type === "blend"
        ? "Blend, 0 to 1: 0 = the first stem, 1 = the second"
        : "Strength, 0 to 1";
      strength.addEventListener("pointerdown", (event) => event.stopPropagation());
      strength.addEventListener("keydown", (event) => event.stopPropagation());
      strength.addEventListener("wheel", (event) => event.stopPropagation(), { passive: true });
      strength.addEventListener("change", () => {
        const typed = Math.max(0, Math.min(1, Number(strength.value)));
        commit(blocks.map((b, i) => (i === index ? { ...b, weight: Number.isFinite(typed) ? typed : 1 } : b)));
      });
      top.append(strength);
    }
    if (block.type === "text") {
      top.append(button("Save as stem", "Keep this text as a stem: encoded once, reused until it changes", () => {
        keyRow.style.display = "flex";
        keyBox.focus();
      }));
    }
    if (block.type === "save") {
      top.append(button("Unsave", "Go back to plain typed text; the saved stem stays in the library",
        () => commit(blocks.map((b, i) => (i === index ? { type: "text", key: "", text: b.text } : b)))));
    }
    if (index > 0) top.append(button("↑", "Move up", () => move(-1)));
    if (index < blocks.length - 1) top.append(button("↓", "Move down", () => move(1)));
    top.append(button("✕", "Remove this block", () => commit(blocks.filter((_, i) => i !== index))));
    row.append(top);

    const keyRow = el("div", "display:none;align-items:center;gap:6px;min-width:0");
    const keyBox = el("input", `flex:1 1 auto;min-width:0;box-sizing:border-box;padding:3px 6px;border-radius:6px;`
      + `border:1px solid ${CARD_LOOK.edge};background:${CARD_LOOK.inset};color:${CARD_LOOK.text};font:12px system-ui,sans-serif`);
    keyBox.type = "text";
    keyBox.placeholder = "folder/name, such as sound/Rain and jazz";
    const keep = () => {
      const key = keyBox.value.replace(/[<>|]/g, "").trim();
      if (key) commit(blocks.map((b, i) => (i === index ? { type: "save", key, text: b.text, files: b.files ?? [] } : b)));
    };
    keyBox.addEventListener("pointerdown", (event) => event.stopPropagation());
    keyBox.addEventListener("keydown", (event) => {
      event.stopPropagation();
      if (event.key === "Enter") keep();
      if (event.key === "Escape") keyRow.style.display = "none";
    });
    keyRow.append(keyBox, button("Save", "Save under this name the next time the node runs", keep, true));
    row.append(keyRow);

    if (block.type !== "stem" && block.type !== "blend") {
      const box = el("textarea", `width:100%;box-sizing:border-box;min-height:54px;resize:vertical;padding:5px 6px;`
        + `border-radius:6px;border:1px solid ${CARD_LOOK.edge};background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well};`
        + `color:${CARD_LOOK.text};font:12px/1.4 system-ui,sans-serif`);
      box.value = block.text;
      box.spellcheck = false;
      box.addEventListener("pointerdown", (event) => event.stopPropagation());
      box.addEventListener("keydown", (event) => event.stopPropagation());
      box.addEventListener("wheel", (event) => event.stopPropagation(), { passive: true });
      box.addEventListener("change", () => {
        const typed = box.value.replace(/<\/?(?:save|stem|blend)[^>]*>/gi, "").trim();
        commit(typed
          ? blocks.map((b, i) => (i === index ? { ...b, text: typed } : b))
          : blocks.filter((_, i) => i !== index));
      });
      row.append(box);
    }
    return row;
  }

  let queued = false;
  function draw() {
    try {
      const blocks = read();
      const stems = blocks.filter((block) => block.type === "stem").length;
      const saves = blocks.filter((block) => block.type === "save").length;
      const blends = blocks.filter((block) => block.type === "blend").length;
      const typed = blocks.length - stems - saves - blends;
      summary.textContent = blocks.length
        ? `${stems} stem${stems === 1 ? "" : "s"}, ${typed} typed${blends ? `, ${blends} blended` : ""}`
          + `${saves ? `, ${saves} saving` : ""}`
        : "";
      list.replaceChildren();
      if (!blocks.length) {
        list.append(el("div", `margin:auto;padding:14px;text-align:center;color:${CARD_LOOK.muted}`,
          "Add a saved stem or a block of text to start building the prompt."));
        return;
      }
      blocks.forEach((block, index) => list.append(blockRow(block, index, blocks)));
    } catch (error) {
      console.error(`[${EXT_NAME}] Failed to draw the builder:`, error);
    }
  }
  const refresh = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      // A box being typed in keeps its caret; the widget changed from outside it.
      if (!list.contains(document.activeElement)) draw();
    });
  };

  root.addEventListener("pointerdown", () => root.focus({ preventScroll: true }));
  const releaseWheel = captureWheel(root, (event) => {
    const room = list.scrollHeight - list.clientHeight;
    if (room <= 0) return false;
    const before = list.scrollTop;
    list.scrollTop = Math.max(0, Math.min(room, before + wheelPixels(event, list).y));
    return list.scrollTop !== before;
  });

  return {
    element: root,
    height: PANEL_HEIGHT,
    minWidth: PANEL_MIN_WIDTH,
    refresh,
    dispose: () => releaseWheel(),
  };
}

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_ID) return;
    const proto = nodeType.prototype;
    if (proto.__was_conditioning_stems_wrapped) return;
    proto.__was_conditioning_stems_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        const panel = createPanel(this);
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });
        chainWidgetCallback(this, "prompt", panel.refresh, EXT_NAME);
        panel.refresh();

        const originalOnConfigure = this.onConfigure;
        this.onConfigure = function (...args) {
          const configured = originalOnConfigure?.apply(this, args);
          panel.refresh();
          return configured;
        };
        const originalOnRemoved = this.onRemoved;
        this.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          try {
            panel.dispose();
          } catch (error) {
            console.error(`[${EXT_NAME}] Failed to release the builder:`, error);
          }
          return removed;
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the stem builder:`, error);
      }
      return result;
    };
  },
});
