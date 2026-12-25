/**
 * The panel on Procedural Timeline: a lane for each look, clips to drag and fade, and curves.
 *
 * The song's bars and the video's cuts are marked, and clips snap to them. The playhead is the one
 * every live view shares.
 */

import { BLENDS, EASES, KNOBS, LOOKS, curveAt, readTimeline, writeTimeline, written } from "./interface/timeline_text.mjs";
import { CARD_LOOK, cardChip } from "./interface/card.mjs";
import { clientId, workflowId } from "./interface/preview.mjs";
import { clockNow, onClock, play, seek } from "./interface/procedural_live.mjs";
import { readProcedural } from "./interface/procedural_graph.mjs";
import { appendInterfaceWidget, chainWidgetCallback } from "./interface/widget.mjs";
import { captureWheel, elementPoint, wheelPixels } from "./interface/pointer.mjs";
import { fetchWithin } from "./interface/request.mjs";
import { growSockets } from "./interface/grow_sockets.mjs";
import { onRunEnded } from "./interface/run_events.mjs";
import { onThemeChange, readTheme } from "./interface/theme.mjs";
import { openPopupMenu } from "./interface/popup_menu.mjs";
import { registerExtension } from "./interface/loader.mjs";
import { settingOn } from "./interface/settings.mjs";
import { surfaceRatio, watchSurfaceRatio } from "./interface/resolution.mjs";

const EXT_NAME = "WASNodeSuite.ProceduralTimeline";
const NODE_ID = "WASProceduralTimeline";
const DIRECTOR_ID = "WASProceduralDirector";
const SETTING_ID = "WAS.Procedural.ShowView";
const MARKS_ROUTE = "/was/interface/api/procedural_marks";
const TEXT_WIDGET = "timeline";
const UI_WIDGET_NAME = "was_procedural_timeline_ui";
const UI_WIDGET_TYPE = "was_procedural_timeline";

const LOOK_NAMES = Array.from({ length: LOOKS }, (unused, index) => `look_${index + 1}`);
const KNOB_NAMES = Array.from({ length: KNOBS }, (unused, index) => `knob_${index + 1}`);

// Sizes of the timeline's parts, in CSS pixels.
const LABEL = 104;
const RULER = 30;
const LANE = 34;
const CURVE = 52;
const EDGE = 7;
const REACH = 7;
const WIDTH = 860;
const HEIGHT = 330;

// The shortest a clip can be dragged, in seconds.
const SHORTEST = 1 / 24;

// One colour for each look's lane, and one for the curves.
const HUES = ["#4fc3f7", "#ffb74d", "#ba68c8", "#81c784", "#f06292", "#fff176", "#7986cb", "#4db6ac"];
const CURVE_HUE = "#e0e0e0";

/**
 * A button in the timeline's bar.
 *
 * @param {string} text - Its words.
 * @param {string} title - Its tooltip.
 * @param {() => void} onPress - Called when it is pressed.
 * @returns {HTMLButtonElement} The button.
 */
function barButton(text, title, onPress) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = text;
  button.title = title;
  button.style.cssText = "flex:none;border:0;border-radius:999px;padding:3px 11px;cursor:pointer;"
    + `font:600 11px/1.4 system-ui,sans-serif;background:${CARD_LOOK.edge};color:${CARD_LOOK.title}`;
  button.addEventListener("click", onPress);
  return button;
}

/**
 * Build the timeline.
 *
 * @param {object} node - The Procedural Timeline.
 * @returns {object} The panel, for `appendInterfaceWidget`, with `start` and `dispose`.
 */
function createTimeline(node) {
  const element = document.createElement("div");
  element.className = "was-procedural-timeline";
  element.style.cssText = "display:flex;flex-direction:column;gap:6px;width:100%;height:100%;padding:8px";
  const bar = document.createElement("div");
  bar.style.cssText = "display:flex;align-items:center;gap:6px;flex:none;min-width:0;flex-wrap:wrap";
  const well = document.createElement("div");
  well.style.cssText = "position:relative;flex:1 1 auto;min-height:0;overflow:hidden;border-radius:6px;"
    + `background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well}`;
  const canvas = document.createElement("canvas");
  canvas.tabIndex = 0;
  canvas.setAttribute("aria-label", "Timeline of looks");
  canvas.style.cssText = "position:absolute;inset:0;width:100%;height:100%;outline:none;touch-action:none";
  well.append(canvas);

  let entries = [];
  let marks = { beats: [], bars: [], cuts: [], energy: [], seconds: 0 };
  let chosen = null;
  let drag = null;
  let hover = null;
  let snapping = true;
  let snapped = null;
  let scrolled = 0;
  let frame = 0;
  let asked = "";
  const stops = [];

  const widget = () => node.widgets?.find((entry) => entry.name === TEXT_WIDGET);
  /** Whether a Procedural Director this timeline plays has a look on a lane. @returns {boolean} */
  const wiredLook = (number) => (node.outputs?.[0]?.links ?? []).some((id) => {
    const links = node.graph?.links;
    const link = typeof links?.get === "function" ? links.get(id) : links?.[id];
    return node.graph?.getNodeById?.(link?.target_id)?.inputs?.some((input) => input.name === `look_${number}` && input.link != null);
  });
  const length = () => {
    const { frames, fps } = clockNow();
    const played = frames > 1 ? frames / fps : 0;
    const last = entries.reduce((most, entry) => Math.max(most, entry.kind === "clip" ? entry.end : 0), 0);
    if (drag) return drag.length ?? 10;
    // With no clip or render to go by, there is room after the last clip to work in.
    return Math.max(0.5, played || marks.seconds || Math.max(10, Math.ceil(last * 1.2)));
  };
  const nameOf = (type, number) => entries.find((entry) => entry.kind === "name" && entry.type === type
    && entry.number === number)?.name || `${type === "look" ? "Look" : "Knob"} ${number}`;

  /** The lanes from the top: the looks, the last over the first, then the curves. @returns {object[]} */
  const lanes = () => {
    const made = [];
    for (let number = LOOKS; number >= 1; number -= 1) {
      if (wiredLook(number) || entries.some((entry) => (entry.kind === "clip" && entry.look === number)
        || (entry.kind === "name" && entry.type === "look" && entry.number === number))) {
        made.push({ type: "look", number, height: LANE });
      }
    }
    for (const entry of entries) if (entry.kind === "curve") made.push({ type: "knob", number: entry.knob, curve: entry, height: CURVE });
    const beyond = RULER + made.reduce((sum, lane) => sum + lane.height, 0) - canvas.clientHeight;
    scrolled = Math.min(Math.max(0, beyond), Math.max(0, scrolled));
    let top = RULER - scrolled;
    for (const lane of made) {
      lane.top = top;
      top += lane.height;
    }
    return made;
  };
  const wide = () => Math.max(40, canvas.clientWidth - LABEL - 10);
  const toX = (seconds) => LABEL + (seconds / length()) * wide();
  const toTime = (x) => Math.min(length(), Math.max(0, ((x - LABEL) / wide()) * length()));
  const rangeOf = (curve) => {
    const values = curve.keys.map((key) => key.value);
    const low = Math.min(0, ...values);
    return [low, Math.max(low + 1e-3, values.length ? Math.max(...values) : 1, low === 0 && Math.max(...values, 0) <= 0 ? 1 : 0)];
  };
  const toY = (lane, value) => {
    const [low, high] = drag?.range && drag.lane === lane.number ? drag.range : rangeOf(lane.curve);
    return lane.top + lane.height - 8 - ((value - low) / (high - low)) * (lane.height - 16);
  };

  /** Read the text again. @returns {void} */
  const read = () => {
    entries = readTimeline(widget()?.value);
    if (chosen && !entries.includes(chosen.entry)) chosen = null;
    schedule();
  };

  /** Write the entries into the widget as one step to undo. @returns {void} */
  const commit = () => {
    const target = widget();
    const text = writeTimeline(entries);
    if (!target || target.value === text) return schedule();
    const host = window.app?.canvas;
    const paired = typeof host?.emitBeforeChange === "function" && typeof host?.emitAfterChange === "function";
    const kept = chosen ? entries.indexOf(chosen.entry) : -1;
    if (paired) host.emitBeforeChange();
    try {
      target.value = text;
      target.callback?.(text);
    } finally {
      if (paired) host.emitAfterChange();
    }
    if (kept >= 0 && entries[kept]) chosen = { entry: entries[kept], key: chosen?.key ?? null };
    return schedule();
  };

  /**
   * The nearest mark to a moment.
   *
   * @param {number} at - Seconds.
   * @param {boolean} free - Whether snapping is held off.
   * @param {object} [skip] - A clip whose own edges are not marks.
   * @returns {number} The mark within reach, or the moment itself.
   */
  const snap = (at, free, skip) => {
    snapped = null;
    if (!snapping || free) return at;
    const reach = (REACH / wide()) * length();
    const points = [0, length(), clockNow().frame / clockNow().fps, ...marks.cuts, ...marks.bars, ...marks.beats];
    for (const entry of entries) if (entry.kind === "clip" && entry !== skip) points.push(entry.start, entry.end);
    let best = null;
    // A cut wins over a beat close by.
    for (const point of points) {
      const away = Math.abs(point - at) * (marks.cuts.includes(point) ? 0.5 : 1);
      if (Math.abs(point - at) <= reach && (best === null || away < best.away)) best = { point, away };
    }
    if (!best) return at;
    snapped = best.point;
    return best.point;
  };

  /**
   * What lies under a point.
   *
   * @param {{x: number, y: number}} point - The point, in the canvas's pixels.
   * @returns {object} `part`, with the lane, the entry and the key it belongs to.
   */
  const under = (point) => {
    if (point.y < RULER) return { part: "ruler" };
    const lane = lanes().find((each) => point.y >= each.top && point.y < each.top + each.height);
    if (!lane) return { part: "none" };
    if (point.x < LABEL) return { part: "label", lane };
    if (lane.type === "knob") {
      const key = lane.curve.keys.find((each) => Math.hypot(toX(each.at) - point.x, toY(lane, each.value) - point.y) < 8);
      return key ? { part: "key", lane, entry: lane.curve, key } : { part: "curve", lane, entry: lane.curve };
    }
    const clips = entries.filter((entry) => entry.kind === "clip" && entry.look === lane.number).reverse();
    for (const entry of clips) {
      const [left, right] = [toX(entry.start), toX(entry.end)];
      if (point.x < left - 3 || point.x > right + 3) continue;
      const edge = Math.min(EDGE, Math.max(2, (right - left) / 4));
      if (point.y < lane.top + 13) {
        const [come, go] = [left + (toX(entry.come) - LABEL), right - (toX(entry.go) - LABEL)];
        if (Math.abs(point.x - come) < 6 && point.x > left + 1) return { part: "come", lane, entry };
        if (Math.abs(point.x - go) < 6 && point.x < right - 1) return { part: "go", lane, entry };
      }
      if (point.x < left + edge) return { part: "start", lane, entry };
      if (point.x > right - edge) return { part: "end", lane, entry };
      return { part: "clip", lane, entry };
    }
    return { part: "lane", lane };
  };

  /**
   * The free stretch round a moment on a lane: the shot it lies in, held clear of other clips.
   *
   * @param {number} at - Seconds.
   * @param {number} look - The lane.
   * @returns {[number, number]} Its start and end.
   */
  const shotAt = (at, look) => {
    const walls = marks.cuts.length ? marks.cuts : marks.bars.length ? marks.bars
      : Array.from({ length: Math.ceil(length() / 2) }, (unused, index) => index * 2);
    let [start, end] = [0, length()];
    for (const wall of walls) {
      if (wall <= at) start = Math.max(start, wall);
      else end = Math.min(end, wall);
    }
    for (const entry of entries) {
      if (entry.kind !== "clip" || entry.look !== look) continue;
      if (entry.end <= at) start = Math.max(start, entry.end);
      if (entry.start > at) end = Math.min(end, entry.start);
    }
    return [start, end];
  };

  const place = (entry) => {
    const last = entries.map((each) => each.kind === entry.kind).lastIndexOf(true);
    if (last >= 0) entries.splice(last + 1, 0, entry);
    else entries.push(entry);
  };

  const remove = () => {
    if (!chosen) return;
    if (chosen.key) chosen.entry.keys = chosen.entry.keys.filter((key) => key !== chosen.key);
    if (!chosen.key || !chosen.entry.keys.length) entries = entries.filter((entry) => entry !== chosen.entry);
    chosen = null;
    commit();
  };

  /**
   * Ask for a few words or a number over the timeline.
   *
   * @param {number} x - Left edge.
   * @param {number} y - Top edge.
   * @param {string} value - What it opens holding.
   * @param {(text: string) => void} onDone - Called with what was typed.
   * @returns {void}
   */
  const ask = (x, y, value, onDone) => {
    const box = document.createElement("input");
    box.value = value;
    box.style.cssText = `position:absolute;left:${x}px;top:${y}px;width:92px;box-sizing:border-box;z-index:2;`
      + `padding:3px 6px;border-radius:5px;border:1px solid ${CARD_LOOK.edge};background:${CARD_LOOK.surface};`
      + `color:${CARD_LOOK.text};font:11px system-ui,sans-serif`;
    let done = false;
    const finish = (keep) => {
      if (done) return;
      done = true;
      const text = box.value.trim();
      box.remove();
      if (keep && text) onDone(text);
    };
    box.addEventListener("keydown", (event) => {
      event.stopPropagation();
      if (event.key === "Enter") finish(true);
      if (event.key === "Escape") finish(false);
    });
    box.addEventListener("blur", () => finish(true));
    well.append(box);
    box.focus();
    box.select();
  };

  const rename = (lane) => ask(6, lane.top + 4, nameOf(lane.type, lane.number), (text) => {
    const kept = entries.find((entry) => entry.kind === "name" && entry.type === lane.type && entry.number === lane.number);
    if (kept) kept.name = text;
    else entries.unshift({ kind: "name", type: lane.type, number: lane.number, name: text });
    commit();
  });

  /** Draw at the next frame. @returns {void} */
  function schedule() {
    if (!frame) frame = requestAnimationFrame(paint);
  }

  /**
   * One clip, with its fades cut from its corners.
   *
   * @param {CanvasRenderingContext2D} ctx - Where it is drawn.
   * @param {object} lane - Its lane.
   * @param {object} entry - The clip.
   * @returns {void}
   */
  function paintClip(ctx, lane, entry) {
    const hue = HUES[lane.number - 1];
    const [left, right] = [toX(entry.start), toX(entry.end)];
    const [top, tall] = [lane.top + 3, lane.height - 6];
    const [come, go] = [toX(entry.come) - LABEL, toX(entry.go) - LABEL];
    const picked = chosen?.entry === entry;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(left, top + tall);
    ctx.lineTo(left + come, top);
    ctx.lineTo(Math.max(left + come, right - go), top);
    ctx.lineTo(right, top + tall);
    ctx.closePath();
    ctx.globalAlpha = 0.25 + 0.5 * Math.min(1, entry.amount);
    ctx.fillStyle = hue;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.lineWidth = picked ? 2 : 1;
    ctx.strokeStyle = picked ? readTheme().fg : hue;
    ctx.stroke();
    ctx.beginPath();
    ctx.rect(left + 4, top, Math.max(0, right - left - 8), tall);
    ctx.clip();
    ctx.font = "600 10.5px system-ui, sans-serif";
    ctx.fillStyle = readTheme().fg;
    ctx.textBaseline = "middle";
    const how = [entry.blend === "normal" ? "" : entry.blend, entry.amount === 1 ? "" : `${Math.round(entry.amount * 100)}%`]
      .filter(Boolean).join(" ");
    ctx.fillText(how || nameOf("look", lane.number), left + 8 + Math.min(come, 30), top + tall / 2 + 1);
    ctx.restore();
    if (picked || hover?.entry === entry) {
      ctx.fillStyle = readTheme().fg;
      for (const x of [left + Math.max(come, 4), right - Math.max(go, 4)]) {
        ctx.beginPath();
        ctx.arc(x, top + 2, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  /**
   * One curve and its points.
   *
   * @param {CanvasRenderingContext2D} ctx - Where it is drawn.
   * @param {object} lane - Its lane.
   * @returns {void}
   */
  function paintCurve(ctx, lane) {
    const { keys } = lane.curve;
    ctx.strokeStyle = CURVE_HUE;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let x = LABEL; x <= LABEL + wide(); x += 2) {
      const y = toY(lane, curveAt(keys, toTime(x)));
      if (x === LABEL) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    for (const key of keys) {
      const picked = chosen?.key === key;
      ctx.fillStyle = picked ? readTheme().fg : CURVE_HUE;
      ctx.beginPath();
      ctx.arc(toX(key.at), toY(lane, key.value), picked ? 5 : 3.5, 0, Math.PI * 2);
      ctx.fill();
      if (picked || hover?.key === key) {
        ctx.font = "10px ui-monospace, monospace";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(written(key.value), Math.min(toX(key.at) + 8, canvas.clientWidth - 40), Math.max(lane.top + 11, toY(lane, key.value) - 5));
      }
    }
  }

  /** Draw the timeline. @returns {void} */
  function paint() {
    frame = 0;
    const [width, height] = [canvas.clientWidth, canvas.clientHeight];
    if (!width || !height) return;
    const ratio = surfaceRatio(well);
    if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
    if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext("2d");
    const theme = readTheme();
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const total = length();
    const rows = lanes();
    const floor = rows.length ? rows[rows.length - 1].top + rows[rows.length - 1].height : RULER;

    if (marks.energy.length) {
      ctx.fillStyle = theme.fgMuted;
      ctx.globalAlpha = 0.28;
      const span = marks.seconds || total;
      marks.energy.forEach((level, index) => {
        const x = toX((index / marks.energy.length) * span);
        if (x <= LABEL + wide()) ctx.fillRect(x, RULER - level * (RULER - 12), Math.max(1, wide() / marks.energy.length), level * (RULER - 12));
      });
      ctx.globalAlpha = 1;
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, RULER, width, height - RULER);
    ctx.clip();
    rows.forEach((lane, index) => {
      ctx.fillStyle = theme.fg;
      ctx.globalAlpha = index % 2 ? 0.035 : 0.06;
      ctx.fillRect(0, lane.top, width, lane.height);
      ctx.globalAlpha = 1;
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, lane.top, LABEL - 6, lane.height);
      ctx.clip();
      ctx.fillStyle = lane.type === "look" ? HUES[lane.number - 1] : CURVE_HUE;
      ctx.fillRect(4, lane.top + 8, 3, lane.height - 16);
      ctx.fillStyle = theme.fg;
      ctx.font = "600 11px system-ui, sans-serif";
      ctx.textBaseline = "middle";
      ctx.fillText(nameOf(lane.type, lane.number), 13, lane.top + lane.height / 2);
      ctx.restore();
    });
    ctx.restore();
    const upright = (at, colour, alpha, top) => {
      const x = toX(at);
      if (x < LABEL || x > LABEL + wide() + 1) return;
      ctx.globalAlpha = alpha;
      ctx.fillStyle = colour;
      ctx.fillRect(Math.round(x), top, 1, floor - top);
      ctx.globalAlpha = 1;
    };
    if ((marks.beats.length * 5) < wide()) for (const at of marks.beats) upright(at, theme.fgMuted, 0.16, RULER);
    for (const at of marks.bars) upright(at, theme.fg, 0.26, RULER - 6);
    for (const at of marks.cuts) {
      upright(at, theme.warning, 0.85, RULER - 9);
      ctx.fillStyle = theme.warning;
      ctx.beginPath();
      ctx.moveTo(toX(at) - 4, RULER - 13);
      ctx.lineTo(toX(at) + 5, RULER - 13);
      ctx.lineTo(toX(at) + 0.5, RULER - 6);
      ctx.fill();
    }
    const step = [0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300].find((each) => (each / total) * wide() > 44) ?? 600;
    ctx.fillStyle = theme.fgMuted;
    ctx.font = "9.5px ui-monospace, monospace";
    ctx.textBaseline = "top";
    for (let at = 0; at <= total + 1e-6; at += step) ctx.fillText(`${written(at)}s`, toX(at) + 2, 2);

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, RULER, width, height - RULER);
    ctx.clip();
    for (const lane of rows) {
      if (lane.type === "knob") paintCurve(ctx, lane);
      else for (const entry of entries) if (entry.kind === "clip" && entry.look === lane.number) paintClip(ctx, lane, entry);
    }
    const whole = floor + scrolled - RULER;
    const room = height - RULER;
    if (whole > room + 1) {
      ctx.fillStyle = theme.fgMuted;
      ctx.globalAlpha = 0.6;
      ctx.fillRect(width - 5, RULER + (scrolled / whole) * room, 3, (room / whole) * room);
      ctx.globalAlpha = 1;
    }
    ctx.restore();
    if (snapped !== null && drag) upright(snapped, theme.accent, 1, 0);
    const { frame: at, fps } = clockNow();
    const x = toX(at / fps);
    ctx.fillStyle = theme.error;
    ctx.fillRect(Math.round(x), 0, 1.5, Math.max(floor, RULER));
    ctx.beginPath();
    ctx.moveTo(x - 5, 0);
    ctx.lineTo(x + 6, 0);
    ctx.lineTo(x + 0.5, 8);
    ctx.fill();
    if (!rows.length) {
      ctx.fillStyle = theme.fgMuted;
      ctx.font = "12px system-ui, sans-serif";
      ctx.textBaseline = "middle";
      ctx.fillText("Add a look to begin", LABEL, RULER + 24);
    }
    const bad = entries.filter((entry) => entry.bad).length;
    note.textContent = bad ? `${bad} line${bad === 1 ? "" : "s"} could not be read` : hint();
    playing.textContent = clockNow().playing ? "Stop" : "Play";
  }

  /** What the picked thing is, in words. @returns {string} */
  function hint() {
    const entry = chosen?.entry;
    if (chosen?.key) return `${nameOf("knob", entry.knob)}  ${written(chosen.key.at)}s = ${written(chosen.key.value)}`;
    if (entry?.kind === "clip") {
      return `${nameOf("look", entry.look)}  ${written(entry.start)}s to ${written(entry.end)}s`
        + `${entry.come ? `  in ${written(entry.come)}` : ""}${entry.go ? `  out ${written(entry.go)}` : ""}`;
    }
    return "Double-click a lane to add. Right-click for blends. Alt ignores marks";
  }

  /** End a drag, keeping what it did. @returns {void} */
  const letGo = () => {
    if (!drag) return;
    const moved = drag.moved;
    drag = null;
    snapped = null;
    if (moved) commit();
    else schedule();
  };

  canvas.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    event.stopPropagation();
    canvas.focus({ preventScroll: true });
    const point = elementPoint(canvas, event);
    const found = under(point);
    canvas.setPointerCapture?.(event.pointerId);
    if (found.part === "ruler") {
      play(false);
      drag = { part: "ruler", length: length() };
      seek(Math.round(toTime(point.x) * clockNow().fps));
      return;
    }
    chosen = found.entry && (found.key || found.entry.kind === "clip") ? { entry: found.entry, key: found.key ?? null } : null;
    if (chosen) {
      drag = { part: found.part, length: length(), entry: found.entry, key: found.key, from: toTime(point.x), was: { ...found.entry }, moved: false,
        lane: found.lane.number, range: found.key ? rangeOf(found.entry) : null, held: found.lane };
    }
    schedule();
  });

  canvas.addEventListener("pointermove", (event) => {
    const point = elementPoint(canvas, event);
    if (drag && !(event.buttons & 1)) {
      letGo();
      return;
    }
    if (!drag) {
      hover = under(point);
      canvas.style.cursor = { start: "ew-resize", end: "ew-resize", come: "col-resize", go: "col-resize", clip: "grab",
        key: "grab", ruler: "pointer", label: "text", curve: "crosshair", lane: "cell" }[hover.part] ?? "default";
      schedule();
      return;
    }
    event.stopPropagation();
    const at = toTime(point.x);
    if (drag.part === "ruler") {
      seek(Math.round(at * clockNow().fps));
      return;
    }
    const { entry, was } = drag;
    drag.moved = true;
    if (drag.part === "clip") {
      const long = was.end - was.start;
      let start = Math.max(0, was.start + at - drag.from);
      const [first, last] = [snap(start, event.altKey, entry), snap(start + long, event.altKey, entry)];
      if (first !== start) start = first;
      else if (last !== start + long) start = last - long;
      entry.start = Math.max(0, start);
      entry.end = entry.start + long;
    } else if (drag.part === "start") {
      entry.start = Math.min(entry.end - SHORTEST, snap(at, event.altKey, entry));
    } else if (drag.part === "end") {
      entry.end = Math.max(entry.start + SHORTEST, snap(at, event.altKey, entry));
    } else if (drag.part === "come") {
      entry.come = Math.min(entry.end - entry.start - entry.go, Math.max(0, snap(at, event.altKey, entry) - entry.start));
    } else if (drag.part === "go") {
      entry.go = Math.min(entry.end - entry.start - entry.come, Math.max(0, entry.end - snap(at, event.altKey, entry)));
    } else if (drag.key) {
      const [low, high] = drag.range;
      const lane = drag.held;
      drag.key.at = snap(at, event.altKey);
      const share = (lane.top + lane.height - 8 - point.y) / (lane.height - 16);
      drag.key.value = low + Math.min(1, Math.max(0, share)) * (high - low);
      entry.keys.sort((a, b) => a.at - b.at);
    }
    schedule();
  });
  for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) canvas.addEventListener(name, letGo);
  captureWheel(canvas, (event) => {
    const before = scrolled;
    if (drag) return false;
    scrolled += wheelPixels(event, canvas).y;
    lanes();
    schedule();
    return scrolled !== before;
  });
  canvas.addEventListener("pointerleave", () => {
    hover = null;
    schedule();
  });

  canvas.addEventListener("dblclick", (event) => {
    event.stopPropagation();
    const point = elementPoint(canvas, event);
    const found = under(point);
    if (found.part === "label") rename(found.lane);
    else if (found.part === "lane") {
      const [start, end] = shotAt(toTime(point.x), found.lane.number);
      if (end - start < SHORTEST) return;
      const entry = { kind: "clip", look: found.lane.number, start, end, come: 0, go: 0, amount: 1, blend: "normal" };
      place(entry);
      chosen = { entry, key: null };
      commit();
    } else if (found.part === "curve") {
      const at = snap(toTime(point.x), event.altKey);
      const [low, high] = rangeOf(found.entry);
      const share = (found.lane.top + found.lane.height - 8 - point.y) / (found.lane.height - 16);
      const key = { at, value: low + Math.min(1, Math.max(0, share)) * (high - low), ease: "smooth" };
      found.entry.keys.push(key);
      found.entry.keys.sort((a, b) => a.at - b.at);
      chosen = { entry: found.entry, key };
      commit();
    } else if (found.part === "key") typeValue(found);
  });

  const typeValue = (found) => ask(Math.min(toX(found.key.at), canvas.clientWidth - 100), found.lane.top + 4,
    written(found.key.value), (text) => {
      const value = Number(text);
      if (!Number.isFinite(value)) return;
      found.key.value = value;
      commit();
    });

  canvas.addEventListener("contextmenu", (event) => {
    event.preventDefault();
    event.stopPropagation();
    const found = under(elementPoint(canvas, event));
    const set = (change) => () => {
      change();
      commit();
    };
    let items = null;
    if (found.key) {
      chosen = { entry: found.entry, key: found.key };
      items = [...EASES.map((ease) => ({ label: `To the next point: ${ease}`, checked: found.key.ease === ease, onSelect: set(() => { found.key.ease = ease; }) })),
        { label: "Type a value", onSelect: () => typeValue(found) }, { label: "Remove point", danger: true, onSelect: remove }];
    } else if (found.entry?.kind === "clip") {
      const { entry } = found;
      chosen = { entry, key: null };
      const now = clockNow().frame / clockNow().fps;
      const beat = marks.beats.length > 1 ? marks.beats[1] - marks.beats[0] : 0.5;
      items = [...BLENDS.map((blend) => ({ label: blend[0].toUpperCase() + blend.slice(1), checked: entry.blend === blend, onSelect: set(() => { entry.blend = blend; }) })),
        ...[1, 0.75, 0.5, 0.25].map((amount) => ({ label: `Strength ${amount * 100}%`, checked: entry.amount === amount, onSelect: set(() => { entry.amount = amount; }) })),
        { label: "Fade in and out over a beat", onSelect: set(() => { const most = (entry.end - entry.start) / 2; entry.come = Math.min(beat, most); entry.go = Math.min(beat, most); }) },
        { label: "Cut in and out", onSelect: set(() => { entry.come = 0; entry.go = 0; }) },
        { label: "Split at the playhead", disabled: !(now > entry.start && now < entry.end), onSelect: set(() => { place({ ...entry, start: now, come: 0 }); entry.end = now; entry.go = 0; }) },
        { label: "Remove clip", danger: true, onSelect: remove }];
    } else if (found.part === "label") items = [{ label: "Rename", onSelect: () => rename(found.lane) }];
    schedule();
    if (items) openPopupMenu({ items, x: event.clientX, y: event.clientY, logName: EXT_NAME });
  });

  canvas.addEventListener("keydown", (event) => {
    const now = clockNow();
    if (event.key === "Delete" || event.key === "Backspace") remove();
    else if (event.key === " ") play(!now.playing);
    else if (event.key === "ArrowLeft") seek(now.frame - (event.shiftKey ? 10 : 1));
    else if (event.key === "ArrowRight") seek(now.frame + (event.shiftKey ? 10 : 1));
    else if (event.key === "Escape") chosen = null;
    else return;
    event.preventDefault();
    event.stopPropagation();
    schedule();
  });

  const playing = barButton("Play", "Play every live view (space)", () => play(!clockNow().playing));
  const snapper = barButton("Snap on", "Clips stop at cuts, bars, beats and other clips. Hold Alt to pass them", () => {
    snapping = !snapping;
    snapper.textContent = snapping ? "Snap on" : "Snap off";
    snapper.setAttribute("aria-pressed", String(snapping));
  });
  const looker = barButton("Add look", "A lane for another look, which Procedural Director takes at the same number", () => {
    const shown = new Set(lanes().filter((lane) => lane.type === "look").map((lane) => lane.number));
    const number = LOOK_NAMES.findIndex((unused, index) => !shown.has(index + 1)) + 1;
    if (!number) return;
    entries.unshift({ kind: "name", type: "look", number, name: `Look ${number}` });
    commit();
  });
  const adder = barButton("Add curve", "A line drawn over time, sent out on a knob output", () => {
    const used = new Set(entries.filter((entry) => entry.kind === "curve").map((entry) => entry.knob));
    const knob = KNOB_NAMES.findIndex((unused, index) => !used.has(index + 1)) + 1;
    if (!knob) return;
    entries.push({ kind: "curve", knob, keys: [{ at: 0, value: 0, ease: "smooth" }, { at: length(), value: 1, ease: "straight" }] });
    commit();
  });
  const chips = document.createElement("div");
  chips.style.cssText = "display:flex;gap:4px;flex:none";
  const note = document.createElement("span");
  note.style.cssText = "flex:1 1 120px;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"
    + `text-align:right;font:11px/1.4 system-ui,sans-serif;color:${CARD_LOOK.muted}`;
  bar.append(playing, snapper, looker, adder, chips, note);
  element.append(bar, well);

  /** Ask the server for the song's beats and the video's cuts. @returns {Promise<void>} */
  const fetchMarks = async () => {
    try {
      const { graph, ids } = readProcedural();
      const inputs = graph[ids.get(node)]?.inputs ?? {};
      const from = (value) => (value?.from === "outside" ? { node: value.node, slot: value.slot } : undefined);
      const wanted = { beats: from(inputs.beats), video: from(inputs.video), fps: clockNow().fps };
      const key = JSON.stringify([wanted, workflowId()]);
      if (!wanted.beats && !wanted.video) return;
      const response = await fetchWithin(MARKS_ROUTE, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...wanted, client_id: clientId(), workflow: workflowId() }),
      });
      if (response.status !== 200) return;
      const found = await response.json();
      asked = found.seconds > 0 ? key : "";
      marks = found;
      chips.replaceChildren(...[found.cuts.length && `${found.cuts.length} cuts`, found.bars.length && `${found.bars.length} bars`]
        .filter(Boolean).map((words) => cardChip(words, "accent")));
      schedule();
    } catch (error) {
      if (error?.name !== "AbortError") console.error(`[${EXT_NAME}] Failed to read the timeline's marks:`, error);
    }
  };

  return {
    element,
    height: HEIGHT,
    openWidth: WIDTH,
    read,
    start() {
      if (stops.length) return;
      const sizes = new ResizeObserver(schedule);
      sizes.observe(well);
      stops.push(() => sizes.disconnect(), watchSurfaceRatio(well, schedule), onThemeChange(schedule), onClock(() => {
        if (!asked) fetchMarks();
        schedule();
      }), onRunEnded(() => setTimeout(fetchMarks, 300)));
      setTimeout(() => {
        read();
        fetchMarks();
      }, 0);
    },
    dispose() {
      for (const stop of stops.splice(0)) stop();
      if (frame) cancelAnimationFrame(frame);
      frame = 0;
    },
  };
}

/**
 * Show a Procedural Director's look sockets as they are filled.
 *
 * @param {object} proto - The node's prototype.
 * @returns {void}
 */
function growLooks(proto) {
  if (proto.__was_procedural_looks_wrapped) return;
  proto.__was_procedural_looks_wrapped = true;
  const original = proto.onNodeCreated;
  proto.onNodeCreated = function () {
    const result = original?.apply(this, arguments);
    try {
      growSockets(this, LOOK_NAMES);
    } catch (error) {
      console.error(`[${EXT_NAME}] Failed to fold the look sockets:`, error);
    }
    return result;
  };
}

registerExtension({
  name: EXT_NAME,
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name === DIRECTOR_ID) growLooks(nodeType.prototype);
    if (nodeData?.name !== NODE_ID) return;
    const proto = nodeType.prototype;
    if (proto.__was_procedural_timeline_wrapped) return;
    proto.__was_procedural_timeline_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        if (!settingOn(SETTING_ID, true, EXT_NAME)) return result;
        const panel = createTimeline(this);
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });
        chainWidgetCallback(this, TEXT_WIDGET, panel.read, EXT_NAME);

        const originalOnConfigure = this.onConfigure;
        this.onConfigure = function (...args) {
          const configured = originalOnConfigure?.apply(this, args);
          panel.read();
          return configured;
        };
        const originalOnConnectionsChange = this.onConnectionsChange;
        this.onConnectionsChange = function (...args) {
          const changed = originalOnConnectionsChange?.apply(this, args);
          panel.read();
          return changed;
        };
        const originalOnAdded = this.onAdded;
        this.onAdded = function (...args) {
          const added = originalOnAdded?.apply(this, args);
          panel.start();
          return added;
        };
        const originalOnRemoved = this.onRemoved;
        this.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          panel.dispose();
          return removed;
        };
        if (this.graph) panel.start();
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the timeline:`, error);
      }
      return result;
    };
  },
});
