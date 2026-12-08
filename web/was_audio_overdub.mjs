/**
 * The overdub editor on Audio Overdub: the picture above, the original sound's waveform, and the
 * new take as a clip dragged, trimmed and stretched under it.
 *
 * Play sounds the placement as it stands, or the run's soundtrack once it matches.
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { formatTime, holdAudio, keptAudio, releaseAudio, spanRange } from "./interface/audio_media.mjs";
import { audioPanelsEnabled, readNumber, roundTime, writeWidget } from "./interface/audio_view.mjs";
import { CARD_LOOK, CHIP_TONES, cardChip, cardRule } from "./interface/card.mjs";
import { addressOf } from "./interface/compare_media.mjs";
import { captureWheel, elementPoint, wheelPixels } from "./interface/pointer.mjs";
import { executionId, nodeLocator, ownOutput } from "./interface/preview.mjs";
import { surfaceRatio, watchSurfaceRatio } from "./interface/resolution.mjs";
import { onRunEnded } from "./interface/run_events.mjs";
import { onThemeChange, readTheme } from "./interface/theme.mjs";
import { appendInterfaceWidget, chainWidgetCallback, graphLoading, keepOnNode } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.AudioOverdub";
const NODE_ID = "WASAudioOverdub";

// The `ui` keys the node writes its tracks, its figures and its picture under.
const SIDES_KEY = "was_audio";
const REPORT_KEY = "was_audio_report";
const PICTURE_KEY = "was_overdub_picture";

// Where the last tracks and figures are kept on the node, so a reload draws them again.
const REMEMBERED_KEY = "was_overdub_sides";

// Widgets the editor reads and writes, and the ones whose change moves what it draws.
const WATCHED = ["offset", "trim_start", "trim_end", "speed", "original_level", "overdub_db", "fade"];

// The node's speed range.
const MIN_SPEED = 0.5;
const MAX_SPEED = 2.0;

// Timeline geometry in CSS pixels: the ruler, the gap between lanes, the pixels a handle is
// grabbed from, and the shortest span the view zooms to in seconds.
const RULER = 16;
const LANE_GAP = 6;
const GRAB = 6;
const HANDLE = 8;
const MIN_SPAN = 0.02;

// Ruler steps in seconds, and the spacing a ruler label is given.
const STEPS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600];
const LABEL_SPACING = 72;

// Pixels a frame must span before frame ticks are drawn.
const FRAME_TICKS = 6;

// Seconds the arrow keys move the take by when the picture has no frame rate.
const NUDGE = 0.01;

// Seconds a start or a stop is ramped over, so neither clicks.
const RAMP = 0.006;

// Panel height with a picture and without one, in node units.
const HEIGHT_WITH_PICTURE = 470;
const HEIGHT_TRACKS = 250;

// Width a new node opens at, so the timeline has room.
const OPEN_WIDTH = 560;

const GLYPHS = {
  play: "M5 3.5v9l7.5-4.5z",
  stop: "M4.5 4.5h7v7h-7z",
  back: "M10.5 4L6 8l4.5 4M5 4v8",
  forward: "M5.5 4L10 8l-4.5 4M11 4v8",
  snap: "M8 2v12M4 6h8v5H4z",
  fit: "M2.5 6V3.5H5M11 3.5h2.5V6M13.5 10v2.5H11M5 12.5H2.5V10",
  reset: "M3.5 8a4.5 4.5 0 1 0 1.4-3.3M3.5 3v2.6h2.6",
  original: "M2 8h1.5M4.5 5v6M7 3v10M9.5 5.5v5M12 7v2M14 8h0",
  take: "M2 8h12M5 5.5v5M8 4v8M11 5.5v5",
};
const SOLID = ["play", "stop"];

/** A small line glyph. */
function glyph(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("width", "13");
  svg.setAttribute("height", "13");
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

/** One segment of a toolbar group: a glyph and a word, filling its share of the group. */
function segment(icon, label, hint, onPress) {
  const item = document.createElement("button");
  item.type = "button";
  item.title = hint;
  item.style.cssText = "flex:1 1 0;min-width:0;display:flex;align-items:center;justify-content:center;gap:5px;"
    + "height:26px;padding:0 8px;border:none;margin:0;cursor:pointer;background:transparent;"
    + `color:${CARD_LOOK.text};font:600 11px/1 system-ui,sans-serif;white-space:nowrap`;
  const word = document.createElement("span");
  word.style.cssText = "min-width:0;overflow:hidden;text-overflow:ellipsis";
  word.textContent = label;
  let mark = glyph(icon);
  item.append(mark, word);
  item.word = word;
  item.setIcon = (name) => {
    const next = glyph(name);
    mark.replaceWith(next);
    mark = next;
  };
  item.onmouseenter = () => {
    if (!item.on) item.style.background = `color-mix(in srgb, ${CARD_LOOK.text} 7%, transparent)`;
  };
  item.onmouseleave = () => {
    if (!item.on) item.style.background = "transparent";
  };
  item.addEventListener("click", (event) => {
    event.stopPropagation();
    onPress(event);
  });
  return item;
}

/** Show a segment as on or off. */
function setSegment(item, on) {
  item.on = on;
  item.style.background = on ? CHIP_TONES.accent.background : "transparent";
  item.style.color = on ? CHIP_TONES.accent.color : CARD_LOOK.text;
}

/** Segments joined into one inset bar with hairlines between them. */
function segmentGroup(items, grow) {
  const group = document.createElement("div");
  group.style.cssText = `flex:${grow} 1 0;min-width:0;display:flex;align-items:stretch;border-radius:6px;`
    + `overflow:hidden;background:${CARD_LOOK.inset};border:1px solid ${CARD_LOOK.edge};box-shadow:${CARD_LOOK.shine}`;
  items.forEach((item, index) => {
    if (index) {
      const line = document.createElement("span");
      line.style.cssText = `flex:none;width:1px;background:${CARD_LOOK.edge}`;
      group.append(line);
    }
    group.append(item);
  });
  return group;
}

/** An element with a style and optional text. */
function element(tag, css, text = "") {
  const made = document.createElement(tag);
  made.style.cssText = css;
  if (text) made.textContent = text;
  return made;
}

/**
 * The take's placement from the widgets, or from a drag in progress.
 *
 * @param {object} node - The node.
 * @param {object|null} take - The take's held clip.
 * @param {object|null} held - Values a drag is holding.
 * @returns {object} `offset`, `trimStart`, `trimEnd` (seconds of the take), `speed`, `length`
 *   (seconds on the timeline), `end`, `level`, `gainDb`, `fade` and the take's `total`.
 */
function placement(node, take, held) {
  const total = take?.duration ?? 0;
  const offset = held?.offset ?? readNumber(node, "offset");
  const trimStart = Math.min(held?.trimStart ?? readNumber(node, "trim_start"), total);
  const endValue = held?.trimEnd ?? readNumber(node, "trim_end");
  const trimEnd = endValue > 0 ? Math.min(total, endValue) : total;
  const speed = Math.min(MAX_SPEED, Math.max(MIN_SPEED, held?.speed ?? readNumber(node, "speed", 1)));
  const length = Math.max(0, trimEnd - trimStart) / speed;
  return {
    offset,
    trimStart,
    trimEnd,
    speed,
    length,
    end: offset + length,
    level: Math.min(1, Math.max(0, readNumber(node, "original_level"))),
    gainDb: readNumber(node, "overdub_db"),
    fade: Math.max(0, readNumber(node, "fade", 0.05)),
    total,
  };
}

/** The settings the widgets hold, in the form the node reports them. */
function widgetSettings(node) {
  const out = {};
  for (const name of WATCHED) out[name] = readNumber(node, name);
  return out;
}

/** Whether the run's settings are the ones on the widgets now. */
function matchesRun(node, report) {
  const ran = report?.settings;
  if (!ran) return false;
  const now = widgetSettings(node);
  return WATCHED.every((name) => Math.abs(Number(ran[name]) - now[name]) < 1e-6);
}

let context = null;
const buffers = new WeakMap();

/** The page's audio context for the editor, made on the first play. */
function audioContext() {
  if (!context) {
    const Maker = window.AudioContext || window.webkitAudioContext;
    if (!Maker) return null;
    context = new Maker();
  }
  if (context.state === "suspended") context.resume().catch(() => {});
  return context;
}

/** The playable buffer of a held clip, made once per clip. */
function bufferOf(ctx, clip) {
  let buffer = buffers.get(clip);
  if (!buffer) {
    buffer = ctx.createBuffer(clip.channels.length, Math.max(1, clip.length), clip.rate);
    clip.channels.forEach((samples, channel) => buffer.copyToChannel(samples, channel));
    buffers.set(clip, buffer);
  }
  return buffer;
}

/**
 * Build the overdub editor for one node.
 *
 * @param {object} node - The Audio Overdub node.
 * @returns {object} The element, its height, its minimum width, `dispose` and `refresh`.
 */
function createOverdubPanel(node) {
  const root = element("div", "position:relative;width:100%;height:100%;display:flex;flex-direction:column;"
    + "gap:6px;padding:8px;box-sizing:border-box;overflow:hidden;outline:none;font:11px system-ui,sans-serif");
  root.tabIndex = 0;

  const header = element("div", "display:flex;align-items:center;gap:8px;flex:none;min-width:0");
  const title = element("span", `flex:none;font:650 12px system-ui,sans-serif;color:${CARD_LOOK.title}`, "Overdub");
  const figures = element("span", `flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;`
    + `font:650 11px system-ui,sans-serif;color:${CARD_LOOK.title};font-variant-numeric:tabular-nums`);
  const modeChip = cardChip("live", "plain");
  header.append(title, figures, modeChip);

  const pictureWell = element("div", "position:relative;flex:3 1 0;min-height:60px;border-radius:6px;overflow:hidden;"
    + `background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well};display:none`);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.style.cssText = "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:block";
  const frameLabel = element("span", "position:absolute;left:6px;bottom:5px;padding:1px 6px;border-radius:4px;"
    + `background:color-mix(in srgb, black 55%, transparent);color:white;font:600 10.5px system-ui,sans-serif;`
    + "font-variant-numeric:tabular-nums;pointer-events:none");
  pictureWell.append(video, frameLabel);

  const trackWell = element("div", "position:relative;flex:2 1 0;min-height:110px;border-radius:6px;overflow:hidden;"
    + `background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well}`);
  const canvas = element("canvas", "position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none");
  trackWell.append(canvas);

  const playItem = segment("play", "Play", "Play or stop (Space)", () => togglePlay());
  const backItem = segment("back", "Frame", "Playhead back one frame (,)", () => stepFrame(-1));
  const forwardItem = segment("forward", "Frame", "Playhead forward one frame (.)", () => stepFrame(1));
  const snapItem = segment("snap", "To playhead", "Start the take at the playhead", () => snapToPlayhead());
  const fitItem = segment("fit", "Fit", "Show the whole soundtrack (F)", () => fit());
  const resetItem = segment("reset", "Reset", "Put the take at the start, untrimmed, at speed 1", () => resetTake());
  const originalItem = segment("original", "Original", "Hear the original sound", () => toggleHear("original"));
  const takeItem = segment("take", "Take", "Hear the take", () => toggleHear("take"));
  const clock = element("span", `flex:none;min-width:0;color:${CARD_LOOK.muted};font:600 11px system-ui,sans-serif;`
    + "font-variant-numeric:tabular-nums;white-space:nowrap");
  const bar = element("div", "display:flex;align-items:center;gap:6px;flex:none;min-width:0");
  bar.append(
    segmentGroup([playItem, backItem, forwardItem], 3),
    segmentGroup([snapItem, fitItem, resetItem], 3),
    segmentGroup([originalItem, takeItem], 2),
    clock,
  );
  root.append(header, cardRule(), pictureWell, trackWell, bar);

  const ctx2d = canvas.getContext("2d");
  let theme = readTheme();
  let clips = {};
  let holds = {};
  let report = {};
  let loaded = "";
  let turn = 0;
  let pictureAddress = "";
  let view = { t0: 0, t1: 1 };
  let fitted = true;
  let playhead = 0;
  let hover = null;
  let gesture = null;
  let held = null;
  let frame = 0;
  let hear = { original: true, take: true };
  let playing = null;

  const original = () => clips.original ?? null;
  const take = () => clips.overdub ?? null;
  const total = () => original()?.duration ?? 0;
  const fps = () => (Number(report?.fps) > 0 ? Number(report.fps) : 0);
  const width = () => canvas.clientWidth || 1;
  const xAt = (seconds) => ((seconds - view.t0) / Math.max(1e-9, view.t1 - view.t0)) * width();
  const timeAt = (x) => view.t0 + (x / width()) * (view.t1 - view.t0);
  const place = () => placement(node, take(), held);

  /** The two lanes' tops and heights. */
  const lanes = () => {
    const h = Math.max(1, canvas.clientHeight - RULER - LANE_GAP - 2);
    const top = RULER + 1;
    const each = h / 2;
    return { original: { top, height: each }, take: { top: top + each + LANE_GAP, height: each } };
  };

  // ---- drawing ---------------------------------------------------------------------------------

  function tickStep(span) {
    const perPixel = span / width();
    return STEPS.find((step) => step / perPixel >= LABEL_SPACING) ?? STEPS[STEPS.length - 1];
  }

  function drawRuler(ctx, w) {
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, w, RULER);
    ctx.fillStyle = theme.border;
    ctx.fillRect(0, RULER, w, 1);
    const rate = fps();
    if (rate && w / ((view.t1 - view.t0) * rate) >= FRAME_TICKS) {
      ctx.fillStyle = theme.border;
      for (let index = Math.floor(view.t0 * rate); index / rate <= view.t1; index += 1) {
        ctx.fillRect(Math.round(xAt(index / rate)), RULER - 2, 1, 2);
      }
    }
    const step = tickStep(view.t1 - view.t0);
    const places = step < 0.1 ? 2 : step < 1 ? 1 : 0;
    ctx.font = "9px system-ui,sans-serif";
    ctx.textBaseline = "top";
    for (let time = Math.floor(view.t0 / step) * step; time <= view.t1 + step; time += step) {
      const x = Math.round(xAt(time)) + 0.5;
      if (x < 0 || x > w) continue;
      ctx.fillStyle = theme.fgMuted;
      ctx.fillRect(x, RULER - 6, 1, 6);
      ctx.fillText(formatTime(Math.max(0, time), places), x + 3, 2);
    }
  }

  /** A clip's waveform across a lane, `sourceAt` mapping a timeline time to seconds of the clip. */
  function drawWave(ctx, clip, lane, colour, from, to, sourceAt, scaleOf = () => 1) {
    const middle = lane.top + lane.height / 2;
    const scale = (lane.height / 2) * 0.9;
    const left = Math.max(0, Math.floor(xAt(from)));
    const right = Math.min(width(), Math.ceil(xAt(to)));
    ctx.fillStyle = colour;
    const channels = clip.channels.length;
    for (let x = left; x < right; x += 1) {
      const a = sourceAt(timeAt(x)) * clip.rate;
      const b = sourceAt(timeAt(x + 1)) * clip.rate;
      if (b <= 0 || a >= clip.length) continue;
      let low = 0;
      let high = 0;
      for (let channel = 0; channel < channels; channel += 1) {
        const [min, max] = spanRange(clip, channel, Math.min(a, b), Math.max(a, b, Math.min(a, b) + 1));
        low = Math.min(low, min);
        high = Math.max(high, max);
      }
      const gain = scaleOf(timeAt(x));
      const top = middle - Math.min(1.05, high * gain) * scale;
      const bottom = middle - Math.max(-1.05, low * gain) * scale;
      ctx.fillRect(x, top, 1, Math.max(1, bottom - top));
    }
  }

  function laneLabel(ctx, text, lane) {
    ctx.font = "600 9px system-ui,sans-serif";
    const tall = 13;
    const wide = ctx.measureText(text).width + 10;
    ctx.globalAlpha = 0.85;
    ctx.fillStyle = theme.bgDark ?? theme.bg;
    ctx.fillRect(4, lane.top + 3, wide, tall);
    ctx.globalAlpha = 1;
    ctx.fillStyle = theme.fgMuted;
    ctx.textBaseline = "middle";
    ctx.fillText(text, 9, lane.top + 3 + tall / 2);
  }

  /** The original's gain at a time, as the node lowers it under the take. */
  function originalGain(state, time) {
    if (time < state.offset || time > state.end) return 1;
    const ramp = Math.min(state.fade, state.length / 2);
    if (ramp > 0 && time < state.offset + ramp) return 1 - (1 - state.level) * ((time - state.offset) / ramp);
    if (ramp > 0 && time > state.end - ramp) return 1 - (1 - state.level) * ((state.end - time) / ramp);
    return state.level;
  }

  function draw() {
    frame = 0;
    if (!ctx2d) return;
    const ratio = surfaceRatio(canvas);
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!(w > 0) || !(h > 0)) return;
    const pw = Math.max(1, Math.round(w * ratio));
    const ph = Math.max(1, Math.round(h * ratio));
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    const ctx = ctx2d;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, pw, ph);
    ctx.scale(pw / w, ph / h);
    const heard = original();
    if (!heard) {
      ctx.fillStyle = theme.fgMuted;
      ctx.font = "11px system-ui,sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("Run to see the tracks", w / 2, h / 2);
      ctx.textAlign = "start";
      paintClock();
      return;
    }
    const state = place();
    const { original: top, take: bottom } = lanes();
    drawRuler(ctx, w);

    ctx.fillStyle = theme.border;
    ctx.fillRect(0, Math.round(top.top + top.height / 2), w, 1);
    ctx.fillRect(0, Math.round(bottom.top + bottom.height / 2), w, 1);
    const beyond = xAt(total());
    if (beyond < w) {
      ctx.globalAlpha = 0.5;
      ctx.fillStyle = theme.bg;
      ctx.fillRect(beyond, RULER + 1, w - beyond, h);
      ctx.globalAlpha = 1;
    }

    ctx.globalAlpha = 0.28;
    drawWave(ctx, heard, top, theme.fg, 0, total(), (time) => time);
    ctx.globalAlpha = 0.85;
    drawWave(ctx, heard, top, theme.fg, 0, total(), (time) => time, (time) => originalGain(state, time));
    ctx.globalAlpha = 1;

    const clip = take();
    if (clip) {
      const sourceAt = (time) => state.trimStart + (time - state.offset) * state.speed;
      const ghostFrom = state.offset - state.trimStart / state.speed;
      const ghostTo = state.end + (clip.duration - state.trimEnd) / state.speed;
      ctx.globalAlpha = 0.22;
      drawWave(ctx, clip, bottom, theme.accent, ghostFrom, ghostTo, sourceAt);
      ctx.globalAlpha = 1;
      const left = xAt(state.offset);
      const right = xAt(state.end);
      const gain = 10 ** (state.gainDb / 20);
      ctx.fillStyle = theme.accent;
      ctx.globalAlpha = 0.14;
      ctx.fillRect(left, bottom.top, right - left, bottom.height);
      ctx.globalAlpha = 1;
      drawWave(ctx, clip, bottom, theme.accent, state.offset, Math.min(state.end, total()), sourceAt, () => gain);
      ctx.strokeStyle = theme.accent;
      ctx.lineWidth = 1;
      ctx.strokeRect(Math.round(left) + 0.5, bottom.top + 0.5, Math.max(1, right - left - 1), bottom.height - 1);
      ctx.fillStyle = theme.accent;
      ctx.fillRect(Math.round(left) - 1, bottom.top, 3, bottom.height);
      ctx.fillRect(Math.round(right) - 2, bottom.top, 3, bottom.height);
      ctx.fillStyle = theme.warning;
      ctx.fillRect(Math.round(left) + 1, bottom.top + 1, HANDLE, HANDLE);
      ctx.fillRect(Math.round(right) - HANDLE - 1, bottom.top + 1, HANDLE, HANDLE);
      ctx.globalAlpha = 0.5;
      ctx.fillStyle = theme.accent;
      ctx.fillRect(Math.round(left), top.top, 1, top.height);
      ctx.fillRect(Math.round(right), top.top, 1, top.height);
      ctx.globalAlpha = 1;
    }
    laneLabel(ctx, "ORIGINAL", top);
    laneLabel(ctx, state.speed !== 1 ? `TAKE ${state.speed.toFixed(3)}x` : "TAKE", bottom);

    if (hover !== null && !gesture) {
      ctx.globalAlpha = 0.5;
      ctx.fillStyle = theme.fgMuted;
      ctx.fillRect(Math.round(xAt(hover)), RULER + 1, 1, h);
      ctx.globalAlpha = 1;
    }
    const head = Math.round(xAt(playhead)) + 0.5;
    if (head >= 0 && head <= w) {
      ctx.fillStyle = theme.fg;
      ctx.fillRect(head - 0.5, 0, 1.5, h);
      ctx.beginPath();
      ctx.moveTo(head - 4, 0);
      ctx.lineTo(head + 4, 0);
      ctx.lineTo(head, 5);
      ctx.closePath();
      ctx.fill();
    }
    paintClock();
  }

  function schedule() {
    if (!frame) frame = requestAnimationFrame(draw);
  }

  function paintClock() {
    const rate = fps();
    const shown = hover !== null && !playing ? hover : playhead;
    const at = rate ? ` · frame ${Math.floor(shown * rate + 1e-6)}` : "";
    clock.textContent = `${formatTime(shown)} / ${formatTime(total())}${at}`;
    if (rate) frameLabel.textContent = `${formatTime(playhead)} · frame ${Math.floor(playhead * rate + 1e-6)}`;
  }

  function paintFigures() {
    const state = place();
    if (!take() || !original()) {
      figures.textContent = "";
      return;
    }
    const speed = Math.abs(state.speed - 1) > 1e-6 ? ` · ${state.speed.toFixed(3)}x` : "";
    figures.textContent = `take ${formatTime(state.offset)} to ${formatTime(Math.min(state.end, total()))}`
      + ` · ${state.length.toFixed(3)} s${speed}`;
    const exact = matchesRun(node, report) && Boolean(clips.soundtrack);
    const look = exact ? CHIP_TONES.success : CHIP_TONES.plain;
    modeChip.textContent = exact ? "as run" : "live";
    modeChip.style.background = look.background;
    modeChip.style.color = look.color;
    modeChip.title = exact ? "Play sounds the run's soundtrack" : "Play sounds the placement as it stands";
  }

  function repaint() {
    paintFigures();
    schedule();
  }

  // ---- the picture -----------------------------------------------------------------------------

  function showPicture(entry) {
    const address = entry ? addressOf(entry) : "";
    if (address === pictureAddress) return;
    pictureAddress = address;
    pictureWell.style.display = address ? "block" : "none";
    if (address) {
      video.src = address;
      video.addEventListener("loadeddata", () => seekPicture(playhead), { once: true });
    } else {
      video.removeAttribute("src");
      video.load();
    }
    resize();
  }

  function seekPicture(seconds) {
    if (!pictureAddress || !(video.readyState >= 1)) return;
    const rate = fps();
    const target = rate ? (Math.floor(seconds * rate + 1e-6) + 0.5) / rate : seconds;
    const limit = Number.isFinite(video.duration) ? Math.max(0, video.duration - 0.001) : target;
    video.currentTime = Math.max(0, Math.min(limit, target));
  }

  // ---- playback --------------------------------------------------------------------------------

  function stopPlaying(keep = true) {
    if (!playing) return;
    const ctx = context;
    for (const source of playing.sources) {
      try {
        source.gain.gain.cancelScheduledValues(ctx.currentTime);
        source.gain.gain.setTargetAtTime(0, ctx.currentTime, RAMP / 3);
        source.node.onended = null;
        source.node.stop(ctx.currentTime + RAMP);
      } catch (error) {
        console.debug(`[${EXT_NAME}] A source had already stopped:`, error);
      }
    }
    if (keep) playhead = Math.min(total(), position());
    playing = null;
    video.pause();
    seekPicture(playhead);
    playItem.setIcon("play");
    playItem.word.textContent = "Play";
    schedule();
  }

  function position() {
    if (!playing || !context) return playhead;
    return playing.from + Math.max(0, context.currentTime - playing.at);
  }

  function startSource(ctx, clip, into, at, offset, duration, rate = 1) {
    const node = ctx.createBufferSource();
    node.buffer = bufferOf(ctx, clip);
    node.playbackRate.value = rate;
    const gain = ctx.createGain();
    node.connect(gain).connect(into);
    node.start(at, Math.max(0, offset), Math.max(0, duration));
    return { node, gain };
  }

  function startPlaying(from) {
    const ctx = audioContext();
    const heard = original();
    if (!ctx || !heard) return;
    stopPlaying(false);
    const state = place();
    const at = ctx.currentTime + 0.04;
    const remaining = total() - from;
    if (remaining <= 0.001) return;
    const sources = [];
    const exact = matchesRun(node, report) && clips.soundtrack && hear.original && hear.take;
    if (exact) {
      const source = startSource(ctx, clips.soundtrack, ctx.destination, at, from, remaining);
      source.gain.gain.setValueAtTime(0, at);
      source.gain.gain.linearRampToValueAtTime(1, at + RAMP);
      sources.push(source);
    } else {
      if (hear.original) {
        const source = startSource(ctx, heard, ctx.destination, at, from, remaining);
        const g = source.gain.gain;
        g.setValueAtTime(0, at);
        g.linearRampToValueAtTime(originalGain(state, from), at + RAMP);
        const ramp = Math.min(state.fade, state.length / 2);
        const points = [[state.offset, 1], [state.offset + ramp, state.level], [state.end - ramp, state.level], [state.end, 1]];
        for (const [time, value] of points) {
          if (time > from + RAMP) g.linearRampToValueAtTime(value, at + (time - from));
        }
        sources.push(source);
      }
      const clip = take();
      if (hear.take && clip && from < state.end) {
        const lead = Math.max(0, state.offset - from);
        const into = state.trimStart + Math.max(0, from - state.offset) * state.speed;
        const span = Math.max(0, state.trimEnd - into);
        if (span > 0) {
          const start = at + lead;
          const source = startSource(ctx, clip, ctx.destination, start, into, span, state.speed);
          const gain = 10 ** (state.gainDb / 20);
          const length = span / state.speed;
          const ramp = Math.min(Math.max(RAMP, state.fade), length / 2);
          const g = source.gain.gain;
          const opening = from > state.offset ? Math.min(1, (from - state.offset) / Math.max(ramp, 1e-6)) : 0;
          g.setValueAtTime(gain * opening, start);
          g.linearRampToValueAtTime(gain, start + Math.max(RAMP, ramp * (1 - opening)));
          g.setValueAtTime(gain, start + length - ramp);
          g.linearRampToValueAtTime(0, start + length);
          sources.push(source);
        }
      }
    }
    if (!sources.length) return;
    playing = { at, from, sources, exact };
    playItem.setIcon("stop");
    playItem.word.textContent = "Stop";
    if (pictureAddress) {
      seekPicture(from);
      video.play().catch(() => {});
    }
    const step = () => {
      if (!playing) return;
      playhead = position();
      if (playhead >= total()) {
        stopPlaying();
        return;
      }
      const rate = fps() || 24;
      if (pictureAddress && Math.abs(video.currentTime - playhead) > 1.5 / rate) seekPicture(playhead);
      const span = view.t1 - view.t0;
      if (playhead > view.t1 || playhead < view.t0) {
        view = { t0: Math.max(0, playhead - span * 0.1), t1: Math.max(0, playhead - span * 0.1) + span };
        fitted = false;
      }
      draw();
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  function togglePlay() {
    if (playing) stopPlaying();
    else startPlaying(playhead);
  }

  function toggleHear(which) {
    hear = { ...hear, [which]: !hear[which] };
    if (!hear.original && !hear.take) hear = { original: which !== "original", take: which !== "take" };
    setSegment(originalItem, hear.original);
    setSegment(takeItem, hear.take);
    if (playing) startPlaying(position());
  }

  // ---- edits -----------------------------------------------------------------------------------

  function seek(seconds) {
    playhead = Math.max(0, Math.min(total(), seconds));
    if (playing) startPlaying(playhead);
    else seekPicture(playhead);
    schedule();
  }

  function frameLength() {
    return fps() ? 1 / fps() : NUDGE;
  }

  function stepFrame(direction) {
    const rate = fps();
    if (rate) seek((Math.floor(playhead * rate + 1e-6) + direction + 0.5) / rate);
    else seek(playhead + direction * NUDGE);
  }

  function nudge(direction) {
    const state = place();
    writeWidget(node, "offset", roundTime(Math.max(0, Math.min(total() - 0.001, state.offset + direction * frameLength()))));
  }

  function snapToPlayhead() {
    writeWidget(node, "offset", roundTime(Math.min(playhead, Math.max(0, total() - 0.001))));
  }

  function resetTake() {
    writeWidget(node, "offset", 0);
    writeWidget(node, "trim_start", 0);
    writeWidget(node, "trim_end", 0);
    writeWidget(node, "speed", 1);
  }

  function fit() {
    view = { t0: 0, t1: total() > 0 ? total() : 1 };
    fitted = true;
    schedule();
  }

  /** What a press at a point takes hold of on the take's lane. */
  function targetAt(at) {
    if (!take()) return null;
    const lane = lanes().take;
    if (at.y < lane.top || at.y > lane.top + lane.height) return null;
    const state = place();
    const left = xAt(state.offset);
    const right = xAt(state.end);
    const onTop = at.y <= lane.top + HANDLE + 3;
    if (onTop && at.x >= left - 2 && at.x <= left + HANDLE + 3) return "stretch_start";
    if (onTop && at.x >= right - HANDLE - 3 && at.x <= right + 2) return "stretch_end";
    if (Math.abs(at.x - left) <= GRAB) return "trim_start";
    if (Math.abs(at.x - right) <= GRAB) return "trim_end";
    if (at.x > left && at.x < right) return "move";
    return null;
  }

  const CURSORS = { stretch_start: "nesw-resize", stretch_end: "nwse-resize", trim_start: "ew-resize", trim_end: "ew-resize", move: "grab" };

  function dragTo(at) {
    const start = gesture.state;
    const shift = timeAt(at.x) - timeAt(gesture.start.x);
    const clip = take();
    const room = Math.max(0, total() - 0.001);
    if (gesture.kind === "move") {
      held = { offset: Math.max(0, Math.min(room, start.offset + shift)) };
    } else if (gesture.kind === "trim_start") {
      let trimStart = Math.max(0, Math.min(start.trimEnd - 0.01, start.trimStart + shift * start.speed));
      let offset = start.offset + (trimStart - start.trimStart) / start.speed;
      if (offset < 0) {
        trimStart -= offset * start.speed;
        offset = 0;
      }
      held = { offset, trimStart };
    } else if (gesture.kind === "trim_end") {
      held = { trimEnd: Math.max(start.trimStart + 0.01, Math.min(clip.duration, start.trimEnd + shift * start.speed)) };
    } else if (gesture.kind === "stretch_end") {
      const length = Math.max(0.01, start.length + shift);
      held = { speed: Math.min(MAX_SPEED, Math.max(MIN_SPEED, (start.trimEnd - start.trimStart) / length)) };
    } else if (gesture.kind === "stretch_start") {
      const length = Math.max(0.01, start.length - shift);
      const speed = Math.min(MAX_SPEED, Math.max(MIN_SPEED, (start.trimEnd - start.trimStart) / length));
      const offset = Math.max(0, start.end - (start.trimEnd - start.trimStart) / speed);
      held = { speed, offset };
    }
    repaint();
  }

  function commit() {
    if (!held) return;
    const state = place();
    if ("offset" in held) writeWidget(node, "offset", roundTime(held.offset));
    if ("trimStart" in held) writeWidget(node, "trim_start", roundTime(held.trimStart));
    if ("trimEnd" in held) writeWidget(node, "trim_end", held.trimEnd >= state.total - 0.0005 ? 0 : roundTime(held.trimEnd));
    if ("speed" in held) writeWidget(node, "speed", Math.round(held.speed * 1000) / 1000);
    held = null;
    repaint();
  }

  const pointAt = (event) => {
    const at = elementPoint(canvas, event);
    return { ...at, time: Math.max(0, timeAt(at.x)) };
  };

  canvas.addEventListener("pointerdown", (event) => {
    if (event.button === 1) {
      app.canvas?.processMouseDown?.(event);
      return;
    }
    if (event.button !== 0) return;
    event.stopPropagation();
    root.focus({ preventScroll: true });
    if (!original()) return;
    const at = pointAt(event);
    const kind = targetAt(at);
    if (kind) {
      gesture = { kind, start: at, state: place() };
      canvas.style.cursor = kind === "move" ? "grabbing" : CURSORS[kind];
    } else {
      gesture = { kind: "seek", start: at };
      seek(at.time);
    }
    try {
      canvas.setPointerCapture?.(event.pointerId);
    } catch (error) {
      console.debug(`[${EXT_NAME}] The pointer could not be captured:`, error);
    }
  });

  canvas.addEventListener("pointermove", (event) => {
    if (!original()) return;
    const at = pointAt(event);
    if (gesture && event.buttons === 0) {
      endGesture(event);
      return;
    }
    if (!gesture) {
      hover = at.time;
      canvas.style.cursor = CURSORS[targetAt(at)] ?? "text";
      paintClock();
      schedule();
      return;
    }
    event.stopPropagation();
    if (gesture.kind === "seek") seek(at.time);
    else dragTo(at);
  });

  function endGesture(event) {
    const ended = gesture;
    gesture = null;
    if (ended && ended.kind !== "seek") commit();
    try {
      canvas.releasePointerCapture?.(event.pointerId);
    } catch (error) {
      console.debug(`[${EXT_NAME}] The pointer was already released:`, error);
    }
    schedule();
  }

  canvas.addEventListener("pointerup", (event) => {
    event.stopPropagation();
    endGesture(event);
  });
  canvas.addEventListener("pointercancel", (event) => endGesture(event));
  canvas.addEventListener("pointerleave", () => {
    hover = null;
    paintClock();
    schedule();
  });
  canvas.addEventListener("dblclick", (event) => {
    event.stopPropagation();
    fit();
  });
  root.addEventListener("contextmenu", (event) => {
    event.preventDefault();
    event.stopPropagation();
  });

  const releaseWheel = captureWheel(root, (event) => {
    if (!original() || !trackWell.contains(event.target)) return false;
    const distance = wheelPixels(event, trackWell);
    const span = view.t1 - view.t0;
    const longest = Math.max(total(), MIN_SPAN);
    const before = { ...view };
    if (event.shiftKey || Math.abs(distance.x) > Math.abs(distance.y)) {
      const shift = ((distance.x || distance.y) / width()) * span;
      const start = Math.max(0, Math.min(Math.max(0, longest - span), view.t0 + shift));
      view = { t0: start, t1: start + span };
    } else {
      const at = timeAt(elementPoint(canvas, event).x);
      const next = Math.max(MIN_SPAN, Math.min(longest, span * Math.exp(distance.y * 0.002)));
      const share = (at - view.t0) / span;
      const start = Math.max(0, Math.min(Math.max(0, longest - next), at - share * next));
      view = { t0: start, t1: start + next };
    }
    const moved = before.t0 !== view.t0 || before.t1 !== view.t1;
    if (moved) {
      fitted = view.t0 <= 0 && view.t1 >= longest;
      schedule();
    }
    return moved;
  });

  root.addEventListener("keydown", (event) => {
    if (event.target !== root) return;
    let used = true;
    if (event.key === " ") togglePlay();
    else if (event.key === "ArrowLeft") nudge(event.shiftKey ? -10 : -1);
    else if (event.key === "ArrowRight") nudge(event.shiftKey ? 10 : 1);
    else if (event.key === ",") stepFrame(-1);
    else if (event.key === ".") stepFrame(1);
    else if (event.key === "Home") seek(0);
    else if (event.key === "End") seek(total());
    else if (event.key === "f" || event.key === "F") fit();
    else used = false;
    if (used) {
      event.preventDefault();
      event.stopPropagation();
    }
  });

  // ---- reading what the node wrote ---------------------------------------------------------------

  function readOutput(output) {
    const list = Array.isArray(output?.[SIDES_KEY]) ? output[SIDES_KEY] : [];
    const sides = {};
    for (const entry of list) {
      if (entry && typeof entry.side === "string" && ownOutput(entry) && keptAudio(entry)) sides[entry.side] = entry;
    }
    const figuresIn = Array.isArray(output?.[REPORT_KEY]) ? output[REPORT_KEY][0] : null;
    const pictures = Array.isArray(output?.[PICTURE_KEY]) ? output[PICTURE_KEY] : [];
    const picture = pictures.find((entry) => entry?.filename && ownOutput(entry)) ?? null;
    return { sides, report: figuresIn && typeof figuresIn === "object" ? figuresIn : {}, picture };
  }

  function show(read) {
    const named = Object.keys(read.sides);
    if (!named.includes("original")) return false;
    report = read.report;
    showPicture(read.picture);
    const signature = named.sort().map((key) => `${key}=${read.sides[key].filename}`).join("|");
    if (signature === loaded) {
      repaint();
      return true;
    }
    loaded = signature;
    const mine = ++turn;
    const asked = named.map((key) => [key, holdAudio(read.sides[key])]);
    Promise.all(asked.map(([, hold]) => hold.promise)).then((results) => {
      if (mine !== turn) {
        asked.forEach(([, hold]) => releaseAudio(hold.address));
        return;
      }
      stopPlaying(false);
      Object.values(holds).forEach((address) => releaseAudio(address));
      holds = {};
      clips = {};
      asked.forEach(([key, hold], index) => {
        holds[key] = hold.address;
        if (results[index]) clips[key] = results[index];
      });
      if (!clips.original) loaded = "";
      playhead = Math.min(playhead, total());
      if (fitted || view.t1 > Math.max(total(), MIN_SPAN) + 1e-6) fit();
      repaint();
    });
    return true;
  }

  function remember(read) {
    const kept = { sides: read.sides, report: read.report, picture: read.picture };
    if (JSON.stringify(kept).length > 65536) return;
    if (JSON.stringify(node.properties?.[REMEMBERED_KEY]) === JSON.stringify(kept)) return;
    keepOnNode(node, REMEMBERED_KEY, kept);
  }

  function refresh() {
    try {
      const store = app?.nodeOutputs ?? {};
      const output = store[nodeLocator(node)] ?? store[executionId(node)] ?? store[String(node.id)];
      const read = readOutput(output);
      if (show(read)) {
        remember(read);
        return;
      }
      const kept = node.properties?.[REMEMBERED_KEY];
      if (kept?.sides) show({ sides: kept.sides, report: kept.report ?? {}, picture: kept.picture ?? null });
    } catch (error) {
      console.error(`[${EXT_NAME}] Failed to read the node's tracks:`, error);
    }
  }

  const onExecuted = (event) => {
    try {
      const detail = event?.detail;
      const shown = String(detail?.display_node ?? detail?.node ?? "");
      if (!shown || shown !== executionId(node)) return;
      const read = readOutput(detail?.output);
      if (show(read)) remember(read);
    } catch (error) {
      console.error(`[${EXT_NAME}] Failed to read the node's run:`, error);
    }
  };
  api.addEventListener("executed", onExecuted);

  const originalOnConfigure = node.onConfigure;
  node.onConfigure = function (...args) {
    const configured = originalOnConfigure?.apply(this, args);
    if (!graphLoading()) refresh();
    return configured;
  };

  const panel = {
    element: root,
    height: HEIGHT_TRACKS,
    maxHeight: Number.MAX_SAFE_INTEGER,
    minWidth: 360,
  };

  function resize() {
    if (!pictureAddress) return;
    const shortBy = HEIGHT_WITH_PICTURE - (root.clientHeight || HEIGHT_TRACKS);
    if (shortBy <= 8 || !node.size) return;
    try {
      node.setSize?.([node.size[0], node.size[1] + shortBy]);
      node.setDirtyCanvas?.(true, true);
    } catch (error) {
      console.debug(`[${EXT_NAME}] The node could not be resized:`, error);
    }
  }

  const resized = new ResizeObserver(() => schedule());
  resized.observe(trackWell);
  const stopRatio = watchSurfaceRatio(canvas, () => schedule());
  const stopTheme = onThemeChange((next) => {
    theme = next;
    schedule();
  });
  const stopRun = onRunEnded(() => refresh());
  for (const name of WATCHED) chainWidgetCallback(node, name, () => repaint(), EXT_NAME);
  setSegment(originalItem, true);
  setSegment(takeItem, true);
  refresh();
  schedule();

  panel.refresh = refresh;
  panel.dispose = () => {
    try {
      turn += 1;
      stopPlaying(false);
      stopRun();
      stopTheme();
      stopRatio();
      releaseWheel();
      resized.disconnect();
      api.removeEventListener?.("executed", onExecuted);
      if (frame) cancelAnimationFrame(frame);
      frame = 0;
      Object.values(holds).forEach((address) => releaseAudio(address));
      holds = {};
      clips = {};
      video.removeAttribute("src");
      video.load();
    } catch (error) {
      console.error(`[${EXT_NAME}] Failed to release the editor:`, error);
    }
  };
  return panel;
}

registerExtension({
  name: EXT_NAME,
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_ID) return;
    const proto = nodeType.prototype;
    if (proto.__was_audio_overdub_wrapped) return;
    proto.__was_audio_overdub_wrapped = true;
    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        if (audioPanelsEnabled()) {
          const built = createOverdubPanel(this);
          appendInterfaceWidget(this, built, { name: "was_overdub_ui", type: "was_overdub_panel" });
          if (this.size?.[0] < OPEN_WIDTH) this.setSize?.([OPEN_WIDTH, this.size[1]]);
          const originalOnRemoved = this.onRemoved;
          this.onRemoved = function (...args) {
            const removed = originalOnRemoved?.apply(this, args);
            built.dispose();
            return removed;
          };
        }
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the editor:`, error);
      }
      return result;
    };
  },
});
