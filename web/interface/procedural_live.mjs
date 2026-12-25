/**
 * Keeps every open procedural view up to date with the canvas.
 *
 * One request is out at a time: the block being changed first, then the renders, then the rest on
 * screen. A change starts the round again.
 */

import { onRunEnded } from "./run_events.mjs";
import { clientId, workflowId } from "./preview.mjs";
import { fetchWithin } from "./request.mjs";
import { readProcedural } from "./procedural_graph.mjs";

const LOG_NAME = "WASNodeSuite.ProceduralLive";
const ROUTE = "/was/interface/api/procedural_view";

// How often the canvas is read, in milliseconds: at rest, and while a pointer is held down.
const REST_MS = 250;
const HELD_MS = 40;

// How long after a refusal for a running prompt the round is tried again, in milliseconds.
const RETRY_MS = 1500;

// How long one view may take to answer, in milliseconds.
const PATIENCE_MS = 30000;

// Frames kept ready ahead before play goes on after it has had to wait, and the most kept at all.
const AHEAD = 10;
const MOST_AHEAD = 72;
const AT_ONCE = 3;
const MOST_FRAMES = 1500;

// How long a view may take before it says what is going on, in milliseconds.
const QUIET_MS = 140;

const views = new Set();
const clock = { frame: 0, frames: 1, fps: 24, playing: false, draft: false, state: "", listeners: new Set() };

let wiring = { graph: {}, ids: new Map() };
let sent = "{}";
let signature = "";
let shape = "";
let fresh = true;
let round = 0;
let working = false;
let again = false;
let timer = 0;
let held = false;
let first = null;
let stopEnded = null;
let opened = false;

/**
 * The time every view is drawn at.
 *
 * @returns {{frame: number, frames: number, fps: number, playing: boolean, draft: boolean, state: string}} The clock.
 *   `state` is a word or two on what play is waiting for or how fast it runs.
 */
export function clockNow() {
  const { frame, frames, fps, playing, draft, state } = clock;
  return { frame, frames, fps, playing, draft, state };
}

/**
 * Draw every view roughly and quickly, or in full.
 *
 * @param {boolean} on - Whether a rough look will do.
 * @returns {void}
 */
export function setDraft(on) {
  if (clock.draft === on) return;
  clock.draft = on;
  fresh = true;
  for (const view of views) forget(view);
  tellClock();
  refresh();
}

/**
 * Drop the frames a view has ready.
 *
 * @param {object} view - The view.
 * @returns {void}
 */
function forget(view) {
  for (const { url } of view.ready.values()) URL.revokeObjectURL(url);
  view.ready.clear();
}

/**
 * Say what play is doing.
 *
 * @param {string} words - The words, empty for nothing.
 * @returns {void}
 */
function tellState(words) {
  if (clock.state === words) return;
  clock.state = words;
  tellClock();
}

/**
 * Tell every transport bar that the clock has moved.
 *
 * @returns {void}
 */
function tellClock() {
  for (const listener of clock.listeners) listener();
}

/**
 * Hear about the clock.
 *
 * @param {() => void} listener - Called when the frame, the length or play changes.
 * @returns {() => void} Unsubscribe.
 */
export function onClock(listener) {
  clock.listeners.add(listener);
  return () => clock.listeners.delete(listener);
}

/**
 * Move to a frame.
 *
 * @param {number} frame - The frame, held to the clip.
 * @returns {void}
 */
export function seek(frame) {
  const wanted = Math.min(clock.frames - 1, Math.max(0, Math.round(frame)));
  if (wanted === clock.frame) return;
  clock.frame = wanted;
  tellClock();
  refresh();
}

/**
 * Start or stop playing.
 *
 * @param {boolean} on - Whether to play.
 * @returns {void}
 */
export function play(on) {
  if (clock.playing === on) return;
  clock.playing = on;
  tellClock();
  if (on) playOn();
}

/**
 * Frames ready from the clock on, up to a number.
 *
 * @param {object[]} shown - The views playing.
 * @param {number} most - The number.
 * @returns {number} How many every one of them has.
 */
function readyAhead(shown, most) {
  let count = 0;
  const wanted = Math.min(most, clock.frames);
  while (count < wanted && shown.every((view) => view.ready.has((clock.frame + count) % clock.frames))) count += 1;
  return count;
}

/**
 * Draw frames ahead of the clock for as long as play goes on.
 *
 * @returns {Promise<void>} Settles when play stops.
 */
async function drawAhead() {
  const asked = new Map();
  const waiting = new Set();
  let over = false;
  while (clock.playing && views.size && !over) {
    let next = null;
    for (const view of ordered().filter((each) => each.isRender)) {
      let step = 0;
      const out = asked.get(view) ?? new Set();
      const done = (at) => view.ready.has(at) || out.has(at);
      while (step < clock.frames && done((clock.frame + step) % clock.frames)) step += 1;
      if (step < clock.frames && (!next || step < next.step)) next = { view, step };
    }
    if (!next) {
      await new Promise((resolve) => setTimeout(resolve, 120));
      continue;
    }
    const frame = (clock.frame + next.step) % clock.frames;
    if (!asked.has(next.view)) asked.set(next.view, new Set());
    asked.get(next.view).add(frame);
    const work = drawView(next.view, frame, true).then(async (outcome) => {
      if (outcome === "busy") await new Promise((resolve) => setTimeout(resolve, RETRY_MS));
      else if (outcome === "refused") over = true;
      asked.get(next.view).delete(frame);
    }).finally(() => waiting.delete(work));
    waiting.add(work);
    if (waiting.size >= AT_ONCE) await Promise.race(waiting);
  }
  await Promise.all(waiting);
}

/**
 * Play the clip through the render views at its own speed, waiting where the next frames are not ready.
 *
 * @returns {Promise<void>} Settles when play stops.
 */
async function playOn() {
  let shown = ordered().filter((view) => view.isRender);
  if (shown.length) {
    let drawing = true;
    drawAhead().finally(() => { drawing = false; });
    let waiting = true;
    let due = performance.now();
    let from = due;
    let played = 0;
    let most = AHEAD;
    while (clock.playing && views.size) {
      shown = ordered().filter((view) => view.isRender);
      if (!shown.length) break;
      const wanted = Math.min(most, clock.frames);
      const ahead = readyAhead(shown, wanted);
      if (!ahead || (waiting && ahead < wanted)) {
        if (!drawing) break;
        // Each wait gets further ahead than the last, and so there are fewer of them.
        if (!waiting) most = Math.min(MOST_AHEAD, most * 2);
        waiting = true;
        tellState(fresh ? "Compiling" : `Buffering ${ahead}/${wanted}`);
        await new Promise((resolve) => setTimeout(resolve, 40));
        due = performance.now();
        from = due;
        played = 0;
        continue;
      }
      waiting = false;
      for (const view of shown) {
        const { url, kind, range } = view.ready.get(clock.frame);
        view.paint(url, kind, range);
      }
      played += 1;
      if (performance.now() - from > 1000) {
        tellState(`${Math.round((played * 1000) / (performance.now() - from))} fps`);
        from = performance.now();
        played = 0;
      }
      due += 1000 / clock.fps;
      await new Promise((resolve) => setTimeout(resolve, Math.max(0, due - performance.now())));
      if (!clock.playing) break;
      clock.frame = (clock.frame + 1) % Math.max(1, clock.frames);
      tellClock();
    }
  }
  clock.playing = false;
  tellState("");
  tellClock();
  refresh();
}

/**
 * Whether a view's node can be seen on the canvas.
 *
 * @param {object} view - The view.
 * @returns {boolean} True while it is on screen at a readable size.
 */
function onScreen(view) {
  const canvas = window.app?.canvas;
  const node = view.node;
  if (!canvas || !node?.graph || node.flags?.collapsed) return false;
  if (canvas.graph && node.graph !== canvas.graph) return false;
  if (!view.element.isConnected) return false;
  const area = canvas.visible_area ?? canvas.ds?.visible_area;
  if (!area) return true;
  const [x, y] = node.pos;
  const [width, height] = node.size;
  return x < area[0] + area[2] && x + width > area[0] && y < area[1] + area[3] && y + height > area[1];
}

/**
 * The views to draw, the one being worked on first.
 *
 * @returns {object[]} The views.
 */
function ordered() {
  const chosen = new Set(Object.values(window.app?.canvas?.selected_nodes ?? {}));
  const rank = (view) => (view.node === first ? 0 : view.isRender ? 1 : chosen.has(view.node) ? 2 : 3);
  return [...views].filter(onScreen).sort((a, b) => rank(a) - rank(b));
}

/**
 * Ask for one view and hand it the picture.
 *
 * @param {object} view - The view.
 * @param {number} [frame] - The frame, the clock's own where it is left out.
 * @param {boolean} [ahead] - Keep the picture ready rather than show it.
 * @returns {Promise<string>} `drawn`, `same`, `refused`, `busy` or `dropped`.
 */
async function drawView(view, frame = clock.frame, ahead = false) {
  const held = view.isRender ? view.ready.get(frame) : null;
  if (held) {
    if (!ahead) view.paint(held.url, held.kind, held.range);
    return "same";
  }
  const told = setTimeout(() => view.busy(fresh ? "Compiling" : "Drawing"), ahead ? 100000 : QUIET_MS);
  const made = signature;
  try {
    return await askView(view, frame, ahead, made);
  } finally {
    clearTimeout(told);
    if (!ahead) view.busy("");
  }
}

/**
 * Send for one view's picture.
 *
 * @param {object} view - The view.
 * @param {number} frame - The frame.
 * @param {boolean} ahead - Keep the picture ready rather than show it.
 * @param {string} made - The canvas as it was read when the picture was asked for.
 * @returns {Promise<string>} As `drawView`.
 */
async function askView(view, frame, ahead, made) {
  const node = wiring.ids.get(view.node);
  if (!node) {
    view.say("Switched off");
    return "refused";
  }
  try {
    const response = await fetchWithin(ROUTE, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: `{"graph":${sent},${JSON.stringify({
        node, slot: view.slot(), frame, rows: clock.draft ? Math.ceil(view.rows() / 108) * 54 : view.rows(),
        known: ahead ? "" : view.known, quick: clock.draft, client_id: clientId(), workflow: workflowId(), ahead,
      }).slice(1)}`,
    }, PATIENCE_MS);
    if (response.status === 304) {
      view.settle();
      return "same";
    }
    if (response.status === 409) return "dropped";
    if (response.status !== 200) {
      const words = response.headers.get("X-WAS-Refusal") || "Nothing to show";
      const paused = words.startsWith("Paused");
      view.say(words, paused);
      return paused ? "busy" : "refused";
    }
    const [frames, fps] = (response.headers.get("X-WAS-Frames") ?? "").split(",").map(Number);
    if (view.isRender && frames > 0 && (frames !== clock.frames || fps !== clock.fps)) {
      clock.frames = frames;
      clock.fps = fps > 0 ? fps : 24;
      // A clip opens a second in, past whatever it fades up from.
      clock.frame = opened ? Math.min(clock.frame, frames - 1) : Math.min(24, Math.floor(frames / 3));
      opened = true;
      tellClock();
      again = true;
    }
    const kind = response.headers.get("X-WAS-Kind") ?? "";
    const range = response.headers.get("X-WAS-Range") ?? "";
    const blob = await response.blob();
    if (made !== signature) return "dropped";
    fresh = false;
    if (view.isRender) {
      if (view.ready.size >= MOST_FRAMES) forget(view);
      const url = URL.createObjectURL(blob);
      view.ready.set(frame, { url, kind, range });
      tellClock();
      if (!ahead) view.paint(url, kind, range);
      return "drawn";
    }
    view.known = response.headers.get("X-WAS-Key") ?? "";
    view.show(blob, kind, range);
    return "drawn";
  } catch (error) {
    if (error?.name !== "AbortError") console.error(`[${LOG_NAME}] Failed to draw a view:`, error);
    view.say("Waiting for ComfyUI", true);
    return "busy";
  }
}

/**
 * Bring every view on screen up to date.
 *
 * @returns {Promise<void>} Settles when nothing is left to draw.
 */
export async function refresh() {
  if (!signature) return;
  round += 1;
  if (clock.playing) return;
  if (working) {
    again = true;
    return;
  }
  working = true;
  try {
    do {
      again = false;
      const mine = round;
      for (const view of ordered()) {
        const outcome = await drawView(view);
        if (outcome === "busy") {
          setTimeout(refresh, RETRY_MS);
          return;
        }
        if (mine !== round || again) {
          again = true;
          break;
        }
      }
    } while (again && views.size);
  } finally {
    working = false;
  }
}

/**
 * The node whose entry differs between two readings of the canvas.
 *
 * @param {object} before - The earlier wiring.
 * @param {object} after - The later wiring.
 * @returns {object|null} The node, or null where none or many differ.
 */
function changedNode(before, after) {
  const moved = [];
  for (const [node, id] of after.ids) {
    if (JSON.stringify(before.graph[id]) !== JSON.stringify(after.graph[id])) moved.push(node);
  }
  return moved.length === 1 ? moved[0] : null;
}

/**
 * Read the canvas, and draw again where it has changed.
 *
 * @returns {void}
 */
function look() {
  timer = 0;
  if (!views.size) return;
  try {
    if (!document.hidden) {
      const seen = readProcedural();
      const shown = ordered().map((view) => `${wiring.ids.get(view.node)}.${view.slot()}`).join();
      const now = `${workflowId()}|${shown}|${JSON.stringify(seen.graph)}`;
      if (now !== signature) {
        first = changedNode(wiring, seen) ?? first;
        // The same blocks with other numbers in them keep their shaders.
        const form = JSON.stringify(seen.graph).replace(/-?\d+(\.\d+)?/g, "#");
        if (form !== shape) fresh = true;
        shape = form;
        const text = JSON.stringify(seen.graph);
        if (text !== sent) for (const view of views) forget(view);
        sent = text;
        signature = now;
        wiring = seen;
        refresh();
      }
    }
  } catch (error) {
    console.error(`[${LOG_NAME}] Failed to read the canvas:`, error);
  }
  timer = setTimeout(look, held ? HELD_MS : REST_MS);
}

/** Follow the canvas closely while a pointer is held down. @returns {void} */
function onDown() {
  held = true;
  if (timer) {
    clearTimeout(timer);
    timer = setTimeout(look, HELD_MS);
  }
}

/** Return to the resting pace. @returns {void} */
function onUp() {
  held = false;
}

/**
 * Keep a view up to date until it is removed.
 *
 * @param {object} view - `node`, `element`, `isRender`, `known`, `ready` (frames by number), and the functions
 *   `slot`, `rows`, `show`, `paint`, `busy`, `say` and `settle`.
 * @returns {() => void} Stop.
 */
export function follow(view) {
  if (!views.size) {
    window.addEventListener("pointerdown", onDown, true);
    window.addEventListener("pointerup", onUp, true);
    window.addEventListener("pointercancel", onUp, true);
    // A finished run has brought in whatever a view was waiting for.
    stopEnded = onRunEnded(() => setTimeout(refresh, 200));
  }
  views.add(view);
  signature = "";
  if (!timer) timer = setTimeout(look, HELD_MS);
  return () => {
    views.delete(view);
    forget(view);
    if (first === view.node) first = null;
    if (views.size) return;
    clearTimeout(timer);
    timer = 0;
    Object.assign(clock, { frame: 0, frames: 1, playing: false });
    opened = false;
    window.removeEventListener("pointerdown", onDown, true);
    window.removeEventListener("pointerup", onUp, true);
    window.removeEventListener("pointercancel", onUp, true);
    stopEnded?.();
    stopEnded = null;
  };
}
