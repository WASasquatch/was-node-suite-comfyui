/**
 * The take panel drawn on MiniMax H3 Window Director: each window of the take as a card, and the
 * buttons that set the node's `action` and `window` widgets and queue the run.
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { CARD_LOOK, CHIP_TONES, cardChip, cardRule } from "./interface/card.mjs";
import { registerExtension } from "./interface/loader.mjs";
import { captureWheel, wheelPixels } from "./interface/pointer.mjs";
import { ownOutput } from "./interface/preview.mjs";
import { onRunEnded } from "./interface/run_events.mjs";
import { themeVar } from "./interface/theme.mjs";
import { setWidgetHidden } from "./interface/visibility.mjs";
import { appendInterfaceWidget, chainWidgetCallback, graphLoading, keepOnNode } from "./interface/widget.mjs";

const EXT_NAME = "WASNodeSuite.H3WindowDirectorUI";
const NODE_ID = "WASMiniMaxH3WindowDirector";

// The key a run hands the take's state over under, and the node property it is kept in.
const STATUS_KEY = "was_h3_take";

const UI_WIDGET_NAME = "was_h3_window_director_ui";
const UI_WIDGET_TYPE = "was_h3_window_director";

// The widgets the panel drives, and the action a plain Run takes.
const ACTION_WIDGET = "action";
const WINDOW_WIDGET = "window";
const TAKE_WIDGET = "take";
const PLAIN_ACTION = "next";

// Height of the panel in node units, and the width a new node opens at.
const PANEL_HEIGHT = 250;
const PANEL_MIN_WIDTH = 640;

// Panel width under which the toolbar shows glyphs without words.
const COMPACT_WIDTH = 620;

// The output subfolder every take's folder sits in.
const TAKES_FOLDER = "was_window_director";

// The most windows a take's state is read for, matching the three digit preview names.
const MAX_WINDOWS = 999;

// The most characters of a run's message drawn.
const MAX_MESSAGE = 600;

// Narrowest a window card is drawn, for a landscape clip and for a portrait one.
const CARD_MIN_WIDE = 184;
const CARD_MIN_TALL = 132;

const SANS = "system-ui,sans-serif";
const ACCENT = themeVar("cardAccent");

// How each state of a window is drawn: the word on its chip, the chip tone and its border.
const STATES = {
  approved: { word: "approved", tone: "success", border: themeVar("success"), dashed: false },
  waiting: { word: "waiting", tone: "warning", border: themeVar("warning"), dashed: false },
  making: { word: "making", tone: "accent", border: ACCENT, dashed: false },
  empty: { word: "not made", tone: "plain", border: CARD_LOOK.edge, dashed: true },
};

// Glyph outlines on a 16 unit grid.
const GLYPHS = {
  run: "M5 3 13 8 5 13Z",
  approve: "M3 8.5 6.5 12 13 4",
  rewind: "M4 3v10M13 3 6 8 13 13Z",
  replace: "M13 8a5 5 0 0 1-8.6 3.5M3 8a5 5 0 0 1 8.6-3.5M11.8 1.6v2.9H8.9M4.2 14.4v-2.9h2.9",
  direct: "M2 3 8 8 2 13ZM8 3 14 8 8 13Z",
  stop: "M4 4h8v8H4Z",
  blend: "M6 3.5a4.5 4.5 0 1 0 0 9 4.5 4.5 0 1 0 0-9M10 3.5a4.5 4.5 0 1 0 0 9 4.5 4.5 0 1 0 0-9",
  join: "M2 4.5h5v7H2M14 4.5H9v7h5M7 8h2",
  reset: "M3 4h10M6 4V2.5h4V4M4.5 4l.7 9.5h5.6l.7-9.5",
};

// Glyphs drawn solid rather than outlined.
const SOLID = ["run", "direct", "stop"];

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
 * A glyph as an inline SVG in the current text colour.
 *
 * @param {string} name - A key of `GLYPHS`.
 * @returns {SVGElement} The glyph.
 */
function glyph(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("width", "13");
  svg.setAttribute("height", "13");
  svg.setAttribute("aria-hidden", "true");
  svg.style.cssText = "flex:none;display:block";
  const shape = document.createElementNS("http://www.w3.org/2000/svg", "path");
  const solid = SOLID.includes(name);
  shape.setAttribute("d", GLYPHS[name] ?? "");
  shape.setAttribute("fill", solid ? "currentColor" : "none");
  shape.setAttribute("stroke", "currentColor");
  shape.setAttribute("stroke-width", solid ? "0" : "1.6");
  shape.setAttribute("stroke-linecap", "round");
  shape.setAttribute("stroke-linejoin", "round");
  svg.append(shape);
  return svg;
}

/**
 * One segment of a toolbar group: a glyph and a word, filling its share of the group.
 *
 * @param {object} spec - `{icon, label, hint, onPress}`.
 * @returns {HTMLButtonElement} The segment, with its `word`, `hint` and `off` state.
 */
function tool({ icon, label, hint, onPress }) {
  const button = document.createElement("button");
  button.type = "button";
  button.title = hint;
  button.hint = hint;
  button.off = false;
  button.on = false;
  button.setAttribute("aria-label", label);
  button.style.cssText = "flex:1 1 0;min-width:0;display:flex;align-items:center;justify-content:center;gap:5px;"
    + "height:26px;padding:0 6px;border:none;margin:0;cursor:pointer;background:transparent;"
    + `color:${CARD_LOOK.text};font:600 11px/1 ${SANS};white-space:nowrap`;
  const word = el("span", "min-width:0;overflow:hidden;text-overflow:ellipsis", label);
  button.append(glyph(icon), word);
  button.word = word;
  button.onmouseenter = () => {
    if (!button.on && !button.off) button.style.background = `color-mix(in srgb, ${CARD_LOOK.text} 7%, transparent)`;
  };
  button.onmouseleave = () => {
    if (!button.on) button.style.background = "transparent";
  };
  button.addEventListener("click", (event) => {
    event.stopPropagation();
    if (!button.off) onPress(event);
  });
  return button;
}

/**
 * Show a segment as usable or not, a blocked one naming what blocks it on hover.
 *
 * @param {HTMLButtonElement} button - The segment.
 * @param {string} blocker - What stops it being pressed now; empty when nothing does.
 * @returns {void}
 */
function setUsable(button, blocker) {
  const off = Boolean(blocker);
  button.off = off;
  button.setAttribute("aria-disabled", String(off));
  button.style.opacity = off ? "0.38" : "1";
  button.style.cursor = off ? "default" : "pointer";
  if (off && !button.on) button.style.background = "transparent";
  button.title = off ? `${button.hint}\n${blocker}` : button.hint;
}

/**
 * Show a segment as switched on or off.
 *
 * @param {HTMLButtonElement} button - The segment.
 * @param {boolean} on - Whether it is on.
 * @returns {void}
 */
function setOn(button, on) {
  button.on = on;
  button.setAttribute("aria-pressed", String(on));
  button.style.background = on ? CHIP_TONES.accent.background : "transparent";
  button.style.color = on ? CHIP_TONES.accent.color : CARD_LOOK.text;
}

/**
 * Segments joined into one inset bar with hairlines between them.
 *
 * @param {HTMLElement[]} segments - The segments.
 * @param {number} grow - The group's share of the toolbar's width.
 * @param {string} label - What the group is, for assistive technology.
 * @returns {HTMLElement} The group.
 */
function toolGroup(segments, grow, label) {
  const group = el("div", `flex:${grow} 1 0;min-width:0;display:flex;align-items:stretch;border-radius:6px;`
    + `overflow:hidden;background:${CARD_LOOK.inset};border:1px solid ${CARD_LOOK.edge};box-shadow:${CARD_LOOK.shine}`);
  group.setAttribute("role", "group");
  group.setAttribute("aria-label", label);
  segments.forEach((segment, index) => {
    if (index) group.append(el("span", `flex:none;width:1px;background:${CARD_LOOK.edge}`));
    group.append(segment);
  });
  return group;
}

/**
 * A whole number from a value, held to a range.
 *
 * @param {unknown} value - What arrived.
 * @param {number} [top] - The largest it may be.
 * @returns {number} The number, 0 when the value is not one.
 */
function whole(value, top = Number.MAX_SAFE_INTEGER) {
  const number = Math.trunc(Number(value));
  return Number.isFinite(number) ? Math.min(Math.max(number, 0), top) : 0;
}

/**
 * A take's folder under ComfyUI's output folder, if it is one the node writes.
 *
 * @param {unknown} value - What arrived.
 * @returns {string} The subfolder, or an empty string for anything else.
 */
function safeFolder(value) {
  if (typeof value !== "string" || value.length > 255 || /[\\:\u0000]/.test(value)) return "";
  const parts = value.split("/");
  const named = parts.length === 2 && parts[0] === TAKES_FOLDER && parts[1] !== "" && parts[1] !== "."
    && parts[1] !== "..";
  return named ? value : "";
}

/**
 * The folder name the node's `take` widget is kept under, as the node shapes it.
 *
 * @param {object} node - The director node.
 * @returns {string} The take's name.
 */
function takeName(node) {
  const typed = String((node.widgets ?? []).find((each) => each?.name === "take")?.value ?? "");
  const name = typed.trim().replace(/[^A-Za-z0-9._-]+/g, "_").slice(0, 64).replace(/^[._]+|[._]+$/g, "");
  return name || "take1";
}

/**
 * A take's state a run handed over, if it is one the panel can draw.
 *
 * @param {unknown} value - What arrived.
 * @returns {object|null} `{run, subfolder, total, count, approved, pending, blended, joined,
 *   message, previews, windows, aspect}`, or null.
 */
function readStatus(value) {
  if (!value || typeof value !== "object" || typeof value.run !== "string") return null;
  const windows = (Array.isArray(value.windows) ? value.windows : []).slice(0, MAX_WINDOWS)
    .map((row) => (Array.isArray(row) && row.length >= 2 ? [whole(row[0]), whole(row[1])] : null));
  const total = whole(value.total, MAX_WINDOWS);
  const previews = {};
  if (value.previews && typeof value.previews === "object") {
    for (const [key, stamp] of Object.entries(value.previews).slice(0, MAX_WINDOWS)) {
      const number = whole(key, MAX_WINDOWS);
      if (number >= 1 && Number.isFinite(Number(stamp))) previews[number] = Math.trunc(Number(stamp));
    }
  }
  const aspect = Number(value.aspect);
  return {
    run: value.run.slice(0, 120),
    subfolder: safeFolder(value.subfolder),
    total,
    count: Math.max(total, windows.length),
    approved: whole(value.approved, MAX_WINDOWS),
    pending: whole(value.pending, MAX_WINDOWS),
    blended: value.blended === true,
    joined: value.joined === true,
    message: typeof value.message === "string" ? value.message.slice(0, MAX_MESSAGE) : "",
    previews,
    windows,
    aspect: aspect >= 0.2 && aspect <= 5 ? aspect : 16 / 9,
  };
}

/**
 * How many windows of a take are made, the waiting one included.
 *
 * @param {object|null} status - The take's state.
 * @returns {number} The count.
 */
function madeCount(status) {
  return status ? status.approved + (status.pending ? 1 : 0) : 0;
}

/**
 * Whether every window of a take is made.
 *
 * @param {object|null} status - The take's state.
 * @returns {boolean} True once the waiting window, if any, completes the take.
 */
function allMade(status) {
  return Boolean(status && status.count > 0 && madeCount(status) >= status.count);
}

/**
 * The address of one window's preview in ComfyUI's output folder.
 *
 * @param {object} status - The take's state.
 * @param {number} number - The window, from 1.
 * @param {string} kind - `png` for the still, `webp` for the moving one.
 * @returns {string} The address, or an empty string where the window has no preview.
 */
function previewAddress(status, number, kind) {
  const stamp = status.previews[number];
  if (stamp === undefined || !status.subfolder) return "";
  const name = `window_${String(number).padStart(3, "0")}.${kind}`;
  const query = `filename=${encodeURIComponent(name)}&subfolder=${encodeURIComponent(status.subfolder)}`
    + `&type=output&t=${encodeURIComponent(String(stamp))}`;
  const route = `/view?${query}`;
  return typeof api?.apiURL === "function" ? api.apiURL(route) : route;
}

/**
 * The take panel for one node.
 *
 * @param {object} node - The node.
 * @returns {{element: HTMLElement, height: number, minWidth: number, update: (value: unknown) => void,
 *   refresh: () => void, dispose: () => void}} The panel.
 */
function createPanel(node) {
  let kept = readStatus(node.properties?.[STATUS_KEY]);
  let status = kept;
  // The window picked on the strip, 0 for none.
  let selected = 0;
  // Windows waiting on a run that was queued from the panel.
  let making = new Set();
  // Windows made, counted when Direct queued its last run.
  let madeBefore = 0;
  let directing = false;
  let busy = false;
  // A line drawn in place of the run's message, as `{text, tone}`.
  let notice = null;
  // The queue has counted the panel's run since it was queued.
  let armed = false;
  let stopListening = null;
  let compact = false;

  const widget = (name) => (node.widgets ?? []).find((each) => each?.name === name);

  const root = el("div", "display:flex;flex-direction:column;gap:6px;width:100%;height:100%;box-sizing:border-box;"
    + `padding:8px;font:12px/1.4 ${SANS};min-width:0;min-height:0;overflow:hidden`);
  const head = el("div", "flex:0 0 auto;display:flex;flex-wrap:wrap;align-items:center;gap:4px 6px;min-width:0");
  const title = el("span", "flex:0 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"
    + `font:600 12.5px/20px ${SANS};color:${CARD_LOOK.title}`);
  const chips = el("span", "flex:0 1 auto;min-width:0;display:flex;flex-wrap:wrap;align-items:center;gap:4px");
  head.append(title, chips);
  const message = el("div", `flex:0 0 auto;min-width:0;font:11.5px/1.4 ${SANS};overflow:hidden;`
    + "display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow-wrap:anywhere");
  const bar = el("div", "flex:0 0 auto;display:flex;gap:6px;min-width:0");
  const strip = el("div", "flex:1 1 auto;min-height:0;min-width:0;overflow-y:auto;overflow-x:hidden;padding:6px;"
    + `box-sizing:border-box;border-radius:6px;background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well};`
    + "display:grid;align-content:start;gap:6px");
  root.append(head, cardRule(), message, bar, strip);

  const buttons = {
    run: tool({
      icon: "run", label: "Run",
      hint: "Run: make the waiting window again, or the next window when none is waiting.",
      onPress: () => press(PLAIN_ACTION, [nextTarget()]),
    }),
    approve: tool({
      icon: "approve", label: "Approve",
      hint: "Approve: keep the waiting window and make the next one.",
      onPress: () => press("approve", [approveTarget()]),
    }),
    rewind: tool({
      icon: "rewind", label: "Rewind",
      hint: "Rewind: make the picked window again and drop every window after it.",
      onPress: () => rewind(),
    }),
    replace: tool({
      icon: "replace", label: "Replace",
      hint: "Replace: make only the picked window again, between its neighbours, keeping the rest.",
      onPress: () => press("replace", [selected], selected),
    }),
    direct: tool({
      icon: "direct", label: "Direct",
      hint: "Direct: approve window after window until every window is made, a run fails, or Stop is pressed.",
      onPress: () => direct(),
    }),
    stop: tool({
      icon: "stop", label: "Stop",
      hint: "Stop: end Direct once the run in progress finishes. The run itself is not interrupted.",
      onPress: () => stopDirecting(),
    }),
    blend: tool({
      icon: "blend", label: "Blend",
      hint: "Blend: sample the remaining steps over all windows together to finish the take.",
      onPress: () => press("blend", allWindows()),
    }),
    join: tool({
      icon: "join", label: "Join",
      hint: "Join: put the windows together as they were made to finish the take.",
      onPress: () => press("join", allWindows()),
    }),
    reset: tool({
      icon: "reset", label: "Reset",
      hint: "Reset: delete every window of the take, so the next run starts it from window 1.",
      onPress: () => reset(),
    }),
  };
  bar.append(
    toolGroup([buttons.run, buttons.approve], 2, "Make"),
    toolGroup([buttons.rewind, buttons.replace], 2, "Go back"),
    toolGroup([buttons.direct, buttons.stop], 2, "Auto"),
    toolGroup([buttons.blend, buttons.join], 2, "Finish"),
    toolGroup([buttons.reset], 1, "Reset"),
  );

  /**
   * The window a plain Run makes.
   *
   * @returns {number} The waiting window, else the next one, held to the take.
   */
  function nextTarget() {
    if (!status || !status.count) return 1;
    return status.pending || Math.min(status.approved + 1, status.count);
  }

  /**
   * The window Approve makes.
   *
   * @returns {number} The window after the waiting one, 0 when the take has none left.
   */
  function approveTarget() {
    if (!status || !status.count) return 1;
    const target = (status.pending || status.approved) + 1;
    return target <= status.count ? target : 0;
  }

  /**
   * Every window of the take.
   *
   * @returns {number[]} The windows, from 1.
   */
  function allWindows() {
    return Array.from({ length: status?.count ?? 0 }, (_, index) => index + 1);
  }

  /**
   * Write a widget value inside one undo entry.
   *
   * @param {object} target - The widget.
   * @param {*} value - The value.
   * @returns {void}
   */
  function writeWidget(target, value) {
    if (!target || target.value === value) return;
    const canvas = app?.canvas;
    const bracket = typeof canvas?.emitBeforeChange === "function" && typeof canvas?.emitAfterChange === "function";
    if (bracket) canvas.emitBeforeChange();
    try {
      target.value = value;
    } finally {
      if (bracket) canvas.emitAfterChange();
    }
    node.setDirtyCanvas?.(true, true);
  }

  /**
   * Listen for the panel's run ending without its result, while one is on its way.
   *
   * @returns {void}
   */
  function listen() {
    if (stopListening) return;
    const stopEnded = onRunEnded(({ reason }) => {
      if (reason === "execution_success" || (!making.size && !directing)) return;
      const failed = reason === "execution_error";
      finishMaking({
        text: failed ? "The run failed: ComfyUI shows the error. Fix it, then press a button again."
          : "The run was cancelled.",
        tone: failed ? "error" : "warning",
      });
    });
    const onStatus = (event) => {
      const remaining = Number(event?.detail?.exec_info?.queue_remaining);
      if (!Number.isFinite(remaining)) return;
      if (remaining > 0) {
        armed = true;
        return;
      }
      if (!armed || !making.size) return;
      finishMaking({
        text: "The run finished without this node making a window. Check the node is not muted or bypassed.",
        tone: "warning",
      });
    };
    api.addEventListener("status", onStatus);
    stopListening = () => {
      stopEnded();
      api.removeEventListener?.("status", onStatus);
    };
  }

  /**
   * Stop listening for the end of a run.
   *
   * @returns {void}
   */
  function quiet() {
    stopListening?.();
    stopListening = null;
  }

  /**
   * Clear the windows marked as being made and end Direct, with a line saying why.
   *
   * @param {{text: string, tone: string}|null} line - What to draw in place of the run's message.
   * @returns {void}
   */
  function finishMaking(line) {
    making = new Set();
    directing = false;
    notice = line;
    quiet();
    render();
  }

  /**
   * Set the node's action, and window where one is named, queue the run, then set Run back.
   *
   * @param {string} action - One of the node's actions.
   * @param {number[]} targets - The windows the run makes, drawn as being made until it answers.
   * @param {number} [number] - The window written to the `window` widget.
   * @returns {Promise<void>} Settles once the run is queued or refused.
   */
  async function press(action, targets, number = 0) {
    if (busy) return;
    const actionWidget = widget(ACTION_WIDGET);
    if (!actionWidget) {
      notice = { text: "This node has no action widget, so the panel cannot set what a run does.", tone: "error" };
      render();
      return;
    }
    busy = true;
    notice = null;
    making = new Set(targets.filter((each) => each > 0));
    madeBefore = madeCount(status);
    armed = false;
    listen();
    render();
    let queued = true;
    try {
      if (number > 0) writeWidget(widget(WINDOW_WIDGET), number);
      actionWidget.value = action;
      queued = await app.queuePrompt(0);
    } catch (error) {
      console.error(`[${EXT_NAME}] Failed to queue the run:`, error);
      queued = false;
    } finally {
      actionWidget.value = PLAIN_ACTION;
      busy = false;
      node.setDirtyCanvas?.(true, true);
    }
    if (queued === false) {
      finishMaking({ text: "The run was not queued. ComfyUI names the reason.", tone: "warning" });
      return;
    }
    render();
  }

  /**
   * Rewind to the picked window, asking first when later windows would be deleted.
   *
   * @returns {void}
   */
  function rewind() {
    const target = selected;
    const made = madeCount(status);
    if (target < made) {
      const later = target + 1 === made ? `window ${made} is` : `windows ${target + 1} to ${made} are`;
      const asked = window.confirm(`Rewind take "${status?.run ?? ""}" to window ${target}? Window ${target} is `
        + `made again and ${later} deleted.`);
      if (!asked) return;
    }
    press("rewind", [target], target);
  }

  /**
   * Start approving window after window.
   *
   * @returns {void}
   */
  function direct() {
    directing = true;
    press("approve", [approveTarget()]);
  }

  /**
   * End Direct once the run in progress finishes.
   *
   * @returns {void}
   */
  function stopDirecting() {
    directing = false;
    if (!making.size) quiet();
    render();
  }

  /**
   * Delete the take after asking, naming the take the node will clear.
   *
   * @returns {void}
   */
  function reset() {
    const named = String(widget(TAKE_WIDGET)?.value ?? status?.run ?? "").trim() || status?.run || "";
    const asked = window.confirm(`Reset take "${named}"? Every window made for it is deleted, and the next run `
      + "starts it again from window 1.");
    if (!asked) return;
    selected = 0;
    press("reset", []);
  }

  /**
   * Pick a window on the strip, or let go of it when it is already picked.
   *
   * @param {number} number - The window, from 1.
   * @returns {void}
   */
  function select(number) {
    selected = selected === number ? 0 : number;
    if (selected) writeWidget(widget(WINDOW_WIDGET), selected);
    render();
  }

  /**
   * The state a window is drawn in.
   *
   * @param {number} number - The window, from 1.
   * @returns {string} A key of `STATES`.
   */
  function stateOf(number) {
    if (making.has(number)) return "making";
    if (status?.pending === number) return "waiting";
    if (number <= (status?.approved ?? 0)) return "approved";
    return "empty";
  }

  /**
   * One window's card.
   *
   * @param {number} number - The window, from 1.
   * @returns {HTMLElement} The card.
   */
  function card(number) {
    const state = stateOf(number);
    const look = STATES[state];
    const picked = selected === number;
    const span = status.windows[number - 1];
    const frames = span ? `frames ${span[0]} to ${Math.max(span[0], span[1] - 1)}` : "";
    const element = el("div", "position:relative;min-width:0;display:flex;flex-direction:column;gap:4px;padding:4px;"
      + `box-sizing:border-box;border-radius:7px;cursor:pointer;background:${CARD_LOOK.surface};`
      + `box-shadow:${CARD_LOOK.shine};border:1.5px ${look.dashed ? "dashed" : "solid"} ${look.border};`
      + `outline:${picked ? `2px solid ${ACCENT}` : "none"};outline-offset:1px`);
    element.tabIndex = 0;
    element.setAttribute("role", "button");
    element.setAttribute("aria-pressed", String(picked));
    element.title = `Window ${number}${frames ? `, ${frames}` : ""}: ${look.word}.\n`
      + `${picked ? "Picked for Rewind and Replace; click again to let go." : "Click to pick it for Rewind and Replace."}`;

    const well = el("div", `position:relative;width:100%;aspect-ratio:${status.aspect};border-radius:5px;`
      + `overflow:hidden;background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well};display:flex;`
      + "align-items:center;justify-content:center");
    const still = previewAddress(status, number, "png");
    const moving = previewAddress(status, number, "webp");
    const numeral = el("span", `font:600 18px/1 ${SANS};color:${CARD_LOOK.muted};opacity:0.55`, String(number));
    if (still) {
      const picture = document.createElement("img");
      picture.alt = `Window ${number}`;
      picture.draggable = false;
      picture.decoding = "async";
      picture.style.cssText = "display:block;width:100%;height:100%;object-fit:cover";
      // Addresses that answered with no picture, each asked for once.
      const missing = new Set();
      let asked = "";
      const show = (...wanted) => {
        const address = wanted.find((each) => each && !missing.has(each)) ?? "";
        if (address === asked) return;
        asked = address;
        if (address) {
          picture.src = address;
        } else {
          picture.remove();
          well.append(numeral);
        }
      };
      let hovered = false;
      const settle = () => (hovered ? show(moving, still) : show(still, moving));
      picture.onerror = () => {
        missing.add(asked);
        settle();
      };
      well.append(picture);
      settle();
      element.onmouseenter = () => {
        hovered = true;
        settle();
      };
      element.onmouseleave = () => {
        hovered = false;
        settle();
      };
    } else {
      well.append(numeral);
    }
    if (state === "making" && typeof well.animate === "function") {
      well.animate([{ opacity: 1 }, { opacity: 0.45 }], {
        duration: 900, iterations: Infinity, direction: "alternate", easing: "ease-in-out",
      });
    }

    const label = el("div", "display:flex;align-items:center;gap:4px;min-width:0");
    label.append(
      el("span", `flex:none;font:650 11px/16px ${SANS};color:${CARD_LOOK.title}`, String(number)),
      el("span", "flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"
        + `font:10.5px/16px ${SANS};color:${CARD_LOOK.muted}`, frames),
      cardChip(look.word, look.tone),
    );
    element.append(well, label);
    element.addEventListener("click", (event) => {
      event.stopPropagation();
      select(number);
    });
    element.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      event.stopPropagation();
      select(number);
    });
    return element;
  }

  /**
   * Why a button cannot be pressed now.
   *
   * @param {Array<[boolean, string]>} checks - Each condition with the words for it failing.
   * @returns {string} The first failing condition's words, or an empty string.
   */
  function blocked(checks) {
    for (const [holds, words] of checks) if (!holds) return words;
    return "";
  }

  /**
   * Draw the panel from the take's state and what is on its way.
   *
   * @returns {void}
   */
  function render() {
    const named = takeName(node);
    // A take kept on the node under another name is not the one the next run works on.
    const held = kept;
    status = held && held.run === named ? held : null;
    const count = status?.count ?? 0;
    if (selected > count) selected = 0;

    title.textContent = `Take ${named}`;
    const pills = [];
    if (count) pills.push(cardChip(`${status.approved} / ${count} approved`, status.approved >= count ? "success" : "plain"));
    if (status?.pending) pills.push(cardChip(`window ${status.pending} waiting`, "warning"));
    if (status?.joined) pills.push(cardChip("joined", "accent"));
    else if (status?.blended) pills.push(cardChip("blended", "accent"));
    if (directing) pills.push(cardChip("directing", "accent"));
    chips.replaceChildren(...pills);

    const line = notice?.text ?? status?.message ?? "";
    message.textContent = line;
    message.title = line;
    message.style.display = line ? "-webkit-box" : "none";
    message.style.color = notice ? (CHIP_TONES[notice.tone] ?? CHIP_TONES.warning).color : CARD_LOOK.muted;

    const narrow = (status?.aspect ?? 16 / 9) < 1 ? CARD_MIN_TALL : CARD_MIN_WIDE;
    strip.style.gridTemplateColumns = `repeat(auto-fill,minmax(min(100%,${narrow}px),1fr))`;
    if (!count) {
      const words = making.size ? "Making window 1." : "No windows made yet. Run makes window 1.";
      strip.replaceChildren(el("div", `grid-column:1/-1;padding:14px 6px;text-align:center;color:${CARD_LOOK.muted}`,
        words));
    } else {
      strip.replaceChildren(...allWindows().map((number) => card(number)));
    }

    const idle = [!busy && !making.size, "A run is on its way."];
    const manual = [!directing, "Direct is running. Press Stop first."];
    const finished = [allMade(status), "Every window has to be made first."];
    const picked = [selected >= 1 && selected <= count, "Pick a window on the strip first."];
    setUsable(buttons.run, blocked([idle, manual]));
    setUsable(buttons.approve, blocked([idle, manual, [Boolean(status?.pending), "No window is waiting."]]));
    setUsable(buttons.rewind, blocked([idle, manual, picked]));
    setUsable(buttons.replace, blocked([idle, manual, picked,
      [selected >= 2, "Window 1 sets the anchors of every later window. Rewind it instead."], finished]));
    setOn(buttons.direct, directing);
    setUsable(buttons.direct, blocked([manual, idle, [!allMade(status), "Every window is made."]]));
    setUsable(buttons.stop, blocked([[directing, "Direct is not running."]]));
    setUsable(buttons.blend, blocked([idle, manual, finished]));
    setUsable(buttons.join, blocked([idle, manual, finished]));
    setUsable(buttons.reset, blocked([idle, manual]));
  }

  /**
   * Draw the words on the toolbar on a wide panel and glyphs alone on a narrow one.
   *
   * @returns {void}
   */
  function fit() {
    const width = root.clientWidth;
    if (!(width > 0)) return;
    const next = width < COMPACT_WIDTH;
    if (next === compact) return;
    compact = next;
    for (const button of Object.values(buttons)) {
      button.word.style.display = compact ? "none" : "";
      button.style.padding = compact ? "0 3px" : "0 6px";
    }
  }

  /**
   * Take the state a run handed over and carry on directing where windows are left.
   *
   * @param {unknown} value - The run's `was_h3_take` entry.
   * @returns {void}
   */
  function update(value) {
    const next = readStatus(value);
    if (!next) return;
    kept = next;
    status = next;
    keepOnNode(node, STATUS_KEY, value);
    making = new Set();
    notice = null;
    if (directing) {
      const advanced = madeCount(status) > madeBefore;
      if (allMade(status) || !advanced) directing = false;
    }
    if (!directing) quiet();
    render();
    if (directing) setTimeout(() => {
      if (directing && node.graph) press("approve", [approveTarget()]);
    }, 0);
  }

  /**
   * Read the take's state kept on the node again.
   *
   * @returns {void}
   */
  function refresh() {
    kept = readStatus(node.properties?.[STATUS_KEY]);
    render();
  }

  const releaseWheel = captureWheel(root, (event) => {
    if (strip.scrollHeight <= strip.clientHeight) return false;
    const before = strip.scrollTop;
    strip.scrollTop += wheelPixels(event, strip).y;
    return strip.scrollTop !== before;
  });
  root.addEventListener("contextmenu", (event) => event.preventDefault());
  root.addEventListener("pointerdown", (event) => {
    if (event.button === 1) app.canvas?.processMouseDown?.(event);
  });
  root.addEventListener("keydown", (event) => {
    if ((event.key === "Enter" || event.key === " ") && event.target instanceof HTMLButtonElement) {
      event.stopPropagation();
    }
  });
  const sizes = typeof ResizeObserver === "function" ? new ResizeObserver(() => fit()) : null;
  sizes?.observe(root);

  /**
   * Release what the panel holds, for a node taken off the graph.
   *
   * @returns {void}
   */
  function dispose() {
    directing = false;
    quiet();
    releaseWheel();
    sizes?.disconnect();
  }

  render();
  return { element: root, height: PANEL_HEIGHT, minWidth: PANEL_MIN_WIDTH, update, refresh, dispose };
}

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_ID) return;
    const proto = nodeType.prototype;
    if (proto.__was_h3_window_director_wrapped) return;
    proto.__was_h3_window_director_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        for (const name of [ACTION_WIDGET, WINDOW_WIDGET]) {
          setWidgetHidden((this.widgets ?? []).find((each) => each?.name === name), true);
        }
        const panel = createPanel(this);
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });
        this.__was_h3_window_director = panel;
        chainWidgetCallback(this, "take", () => panel.refresh(), EXT_NAME);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the take panel:`, error);
      }
      return result;
    };

    const originalOnConfigure = proto.onConfigure;
    proto.onConfigure = function () {
      const result = originalOnConfigure?.apply(this, arguments);
      try {
        if (!graphLoading()) this.__was_h3_window_director?.refresh();
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to read the take kept on the node:`, error);
      }
      return result;
    };

    const originalOnExecuted = proto.onExecuted;
    proto.onExecuted = function (message) {
      const result = originalOnExecuted?.apply(this, arguments);
      try {
        const entry = message?.[STATUS_KEY]?.[0];
        if (entry && ownOutput(entry)) this.__was_h3_window_director?.update(entry);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to draw the take a run handed over:`, error);
      }
      return result;
    };

    const originalOnRemoved = proto.onRemoved;
    proto.onRemoved = function () {
      try {
        this.__was_h3_window_director?.dispose();
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to release the take panel:`, error);
      }
      return originalOnRemoved?.apply(this, arguments);
    };
  },
});
