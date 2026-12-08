/**
 * The card and the waits drawn on GPU Probe, GPU Thermal Wait, its model hook and Sleep.
 *
 * Readings arrive in the run output under `was_gpu_wait`, and live as `was-wait`. Degrees Celsius.
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { CARD_LOOK, CHIP_TONES, cardChip, cardRule } from "./interface/card.mjs";
import { captureWheel, wheelPixels } from "./interface/pointer.mjs";
import { executionId, nodeLocator, ownOutput } from "./interface/preview.mjs";
import { createFigureTile, readableBytes } from "./interface/report_panel.mjs";
import { themeVar } from "./interface/theme.mjs";
import { appendInterfaceWidget, graphLoading } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.GpuAndWaitUI";

// Node id -> the panel it carries.
const KINDS = {
  WASGPUProbe: "probe",
  WASGPUThermalWait: "wait",
  WASGPUThermalWaitModelHook: "guard",
  WASSleep: "sleep",
};

// The key a run output carries the readings under, and the live message.
const OUTPUT_KEY = "was_gpu_wait";
const EVENT = "was-wait";

// Height each panel opens at, in node units, and the width a new node opens at.
const HEIGHTS = { probe: 330, wait: 220, guard: 220, sleep: 58 };
const WIDTHS = { probe: 340, wait: 300, guard: 300, sleep: 240 };

const UI_WIDGET_NAME = "was_gpu_wait_ui";
const UI_WIDGET_TYPE = "was_gpu_wait";

// Coolest temperature the heat colours start from.
const COOL_FLOOR = 30;

// Slowdown temperature assumed where a reading names none.
const DEFAULT_SLOWDOWN = 87;

// The words, tone and settledness of every phase and reason a wait reports.
const STATES = {
  cooling: ["cooling", "warning"],
  paused: ["paused, cooling", "warning"],
  watching: ["watching", "accent"],
  armed: ["armed", "plain"],
  resumed: ["watching", "accent"],
  finished: ["sampling done", "success"],
  sleeping: ["waiting", "warning"],
  cooled: ["cooled", "success"],
  settled: ["settled", "success"],
  "already cool": ["already cool", "success"],
  "timed out": ["gave up at max wait", "error"],
  "no sensor": ["no sensor", "error"],
};

/**
 * An element with inline style and optional text.
 *
 * @param {string} tag - The tag.
 * @param {string} css - Its style.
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
 * The palette colour a temperature is drawn in.
 *
 * @param {number|null} degrees - The reading.
 * @param {number|null} limit - Where the card slows down, or where sampling pauses.
 * @returns {string} A `var()` reference.
 */
function heat(degrees, limit) {
  if (!Number.isFinite(degrees)) return CARD_LOOK.muted;
  const top = Number.isFinite(limit) && limit > COOL_FLOOR ? limit : DEFAULT_SLOWDOWN;
  const share = (degrees - COOL_FLOOR) / (top - COOL_FLOOR);
  if (share < 0.6) return themeVar("success");
  if (share < 0.9) return themeVar("warning");
  return themeVar("error");
}

/**
 * A reading with its unit, or a dash.
 *
 * @param {*} value - The reading.
 * @param {string} unit - Its unit, with any space it wants.
 * @returns {string} The text.
 */
function figure(value, unit) {
  return value === null || value === undefined || value === "" ? "-" : `${value}${unit}`;
}

/**
 * Seconds written the way a person reads a wait.
 *
 * @param {number} seconds - The time.
 * @returns {string} As `8.4 s`, `3 min 12 s` or `1 h 4 min`.
 */
function duration(seconds) {
  const value = Math.max(0, Number(seconds) || 0);
  if (value < 60) return `${value.toFixed(1)} s`;
  if (value < 3600) return `${Math.floor(value / 60)} min ${Math.round(value % 60)} s`;
  return `${Math.floor(value / 3600)} h ${Math.round((value % 3600) / 60)} min`;
}

/**
 * A titled section of the card.
 *
 * @param {string} title - Its title, drawn in small capitals.
 * @returns {{element: HTMLElement, body: HTMLElement, title: HTMLElement}} The section and the
 *   element its content goes in.
 */
function section(title) {
  const element = el(
    "div",
    `flex:none;display:flex;flex-direction:column;gap:4px;padding:6px 8px;border-radius:8px;`
      + `background:${CARD_LOOK.surface};border:1px solid ${CARD_LOOK.edge};box-shadow:${CARD_LOOK.shine};min-width:0`,
  );
  const heading = el(
    "div",
    `font:650 9.5px/1.3 system-ui,sans-serif;letter-spacing:0.08em;text-transform:uppercase;`
      + `color:${CARD_LOOK.title};white-space:nowrap;overflow:hidden;text-overflow:ellipsis`,
    title,
  );
  const body = el("div", "display:flex;flex-direction:column;gap:4px;min-width:0");
  element.append(heading, cardRule(), body);
  return { element, body, title: heading };
}

/**
 * A figure tile whose figure takes a colour.
 *
 * @param {string} name - The label under it.
 * @param {string} value - The figure.
 * @param {string} [colour] - A `var()` reference for the figure.
 * @param {string} [hint] - Hover text.
 * @returns {HTMLElement} The tile.
 */
function tile(name, value, colour, hint = "") {
  const made = createFigureTile(name, value, hint);
  made.style.minWidth = "0";
  if (colour && made.firstChild) made.firstChild.style.color = colour;
  return made;
}

/**
 * A row of tiles that wraps.
 *
 * @param {HTMLElement[]} tiles - The tiles.
 * @returns {HTMLElement} The row.
 */
function tileRow(tiles) {
  const row = el("div", "display:flex;flex-wrap:wrap;gap:6px 16px;min-width:0");
  row.append(...tiles);
  return row;
}

/**
 * A temperature trace in an inset well, drawn as vector lines that stay sharp at any zoom.
 *
 * @param {number[]} samples - Readings, oldest first.
 * @param {{target?: number|null, ceiling?: number|null, limit?: number|null}} lines - Levels drawn
 *   across it.
 * @returns {HTMLElement} The well.
 */
function trace(samples, lines) {
  const well = el(
    "div",
    `position:relative;flex:1 1 60px;min-height:0;border-radius:6px;background:${CARD_LOOK.inset};`
      + `box-shadow:${CARD_LOOK.well};overflow:hidden`,
  );
  const values = samples.filter(Number.isFinite);
  if (!values.length) {
    well.append(el(
      "div",
      `position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:${CARD_LOOK.muted}`,
      "the temperature is traced here while it waits",
    ));
    return well;
  }
  const levels = [lines.target, lines.ceiling].filter(Number.isFinite);
  let low = Math.min(...values, ...levels) - 2;
  let high = Math.max(...values, ...levels) + 2;
  if (high - low < 6) {
    const middle = (high + low) / 2;
    low = middle - 3;
    high = middle + 3;
  }
  const y = (degrees) => 100 - ((degrees - low) / (high - low)) * 100;
  const span = Math.max(1, values.length - 1);
  const points = values.map((degrees, index) => `${(index / span) * 100},${y(degrees)}`);
  if (values.length === 1) points.push(`100,${y(values[0])}`);
  const last = values[values.length - 1];
  const colour = heat(last, lines.limit ?? lines.ceiling);

  const svgNs = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNs, "svg");
  svg.setAttribute("viewBox", "0 0 100 100");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.style.cssText = "position:absolute;inset:6px 4px;width:calc(100% - 8px);height:calc(100% - 12px);overflow:visible";
  const area = document.createElementNS(svgNs, "polygon");
  area.setAttribute("points", `0,100 ${points.join(" ")} 100,100`);
  area.style.cssText = `fill:color-mix(in srgb, ${colour} 16%, transparent);stroke:none`;
  svg.append(area);
  const level = (degrees, tone, dash) => {
    if (!Number.isFinite(degrees)) return;
    const line = document.createElementNS(svgNs, "line");
    line.setAttribute("x1", "0");
    line.setAttribute("x2", "100");
    line.setAttribute("y1", String(y(degrees)));
    line.setAttribute("y2", String(y(degrees)));
    line.setAttribute("vector-effect", "non-scaling-stroke");
    line.style.cssText = `stroke:${tone};stroke-width:1;stroke-dasharray:${dash};opacity:0.85`;
    svg.append(line);
  };
  level(lines.target, themeVar("success"), "4 3");
  level(lines.ceiling, themeVar("error"), "2 3");
  const path = document.createElementNS(svgNs, "polyline");
  path.setAttribute("points", points.join(" "));
  path.setAttribute("vector-effect", "non-scaling-stroke");
  path.style.cssText = `fill:none;stroke:${colour};stroke-width:1.75;stroke-linejoin:round;stroke-linecap:round`;
  svg.append(path);
  well.append(svg);

  const label = (text, degrees, tone) => {
    if (!Number.isFinite(degrees)) return;
    const top = Math.min(Math.max(y(degrees), 0), 100);
    well.append(el(
      "span",
      `position:absolute;right:6px;top:calc(6px + ${top}% * (1 - 12px / 100%));transform:translateY(-50%);`
        + `font:600 9px/1 system-ui,sans-serif;color:${tone};background:${CARD_LOOK.inset};padding:1px 3px;border-radius:3px`,
      text,
    ));
  };
  label(`idle ${lines.target} °C`, lines.target, themeVar("success"));
  label(`pause ${lines.ceiling} °C`, lines.ceiling, themeVar("error"));
  well.append(el(
    "span",
    `position:absolute;left:6px;top:4px;font:600 9px/1 system-ui,sans-serif;color:${CARD_LOOK.muted}`,
    `${Math.max(...values)} °C`,
  ));
  well.append(el(
    "span",
    `position:absolute;left:6px;bottom:4px;font:600 9px/1 system-ui,sans-serif;color:${CARD_LOOK.muted}`,
    `${Math.min(...values)} °C`,
  ));
  return well;
}

/**
 * A large temperature, an arrow and where it is heading.
 *
 * @param {number|null} now - The reading.
 * @param {number|null} goal - The target, or null.
 * @param {string} note - Words under the target.
 * @param {number|null} limit - Where heat turns to a warning.
 * @returns {HTMLElement} The readout.
 */
function readout(now, goal, note, limit) {
  const row = el("div", "display:flex;align-items:baseline;gap:8px;flex-wrap:wrap;min-width:0");
  row.append(el(
    "span",
    `font:650 24px/1 system-ui,sans-serif;color:${heat(now, limit)};font-variant-numeric:tabular-nums`,
    Number.isFinite(now) ? `${now} °C` : "- °C",
  ));
  if (Number.isFinite(goal)) {
    row.append(el("span", `font:600 14px/1 system-ui,sans-serif;color:${CARD_LOOK.muted}`, "→"));
    row.append(el(
      "span",
      `font:650 15px/1 system-ui,sans-serif;color:${themeVar("success")};font-variant-numeric:tabular-nums`,
      `${goal} °C`,
    ));
  }
  if (note) row.append(el("span", `font:11px/1.2 system-ui,sans-serif;color:${CARD_LOOK.muted};min-width:0`, note));
  return row;
}

/**
 * A memory bar split into what holds the card, with its legend.
 *
 * @param {object} memory - Card and torch bytes.
 * @param {object[]} models - The loaded models.
 * @returns {HTMLElement[]} The summary, the bar and the legend.
 */
function memoryBar(memory, models) {
  const total = Number(memory?.total) || 0;
  if (!total) return [el("div", `color:${CARD_LOOK.muted}`, "the card reports no memory figures")];
  const used = Number(memory.used) || 0;
  const allocated = Number(memory.allocated) || 0;
  const reserved = Number(memory.reserved) || 0;
  const loaded = models.reduce((sum, model) => sum + (Number(model.loaded) || 0), 0);
  const weights = Math.min(Number(memory.weights) || loaded, used);
  // Weights the torch allocator holds are already inside its reservation.
  const working = Math.max(0, Math.min(reserved, used) - (allocated >= weights ? weights : 0));
  const parts = [
    ["model weights", weights, themeVar("cardAccent"), "100%"],
    ["ComfyUI working memory", Math.min(working, Math.max(0, used - weights)), themeVar("cardAccent"), "40%"],
    ["other programs and driver", Math.max(0, used - weights - working), themeVar("fgMuted"), "45%"],
  ].filter(([, bytes]) => bytes > 0);
  const summary = el("div", "display:flex;gap:6px;flex-wrap:wrap;align-items:baseline;min-width:0");
  summary.append(
    el("span", `font-weight:650;color:${CARD_LOOK.title}`, `${readableBytes(used)} of ${readableBytes(total)}`),
    el("span", `color:${CARD_LOOK.muted}`, `in use, ${readableBytes(Math.max(0, total - used))} free`),
  );
  const bar = el(
    "div",
    `display:flex;height:10px;border-radius:5px;overflow:hidden;background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well}`,
  );
  const legend = el("div", "display:flex;flex-wrap:wrap;gap:2px 12px;min-width:0");
  for (const [name, bytes, colour, strength] of parts) {
    const fill = `color-mix(in srgb, ${colour} ${strength}, transparent)`;
    const segment = el("div", `flex:none;width:${(bytes / total) * 100}%;background:${fill}`);
    segment.title = `${name}: ${readableBytes(bytes)}`;
    bar.append(segment);
    const key = el("span", "display:inline-flex;align-items:center;gap:4px;white-space:nowrap;min-width:0");
    key.append(
      el("span", `flex:none;width:8px;height:8px;border-radius:2px;background:${fill}`),
      el("span", `color:${CARD_LOOK.muted}`, name),
      el("span", `color:${CARD_LOOK.text};font-weight:600`, readableBytes(bytes)),
    );
    legend.append(key);
  }
  return [summary, bar, legend];
}

/**
 * The loaded models as rows: name, kind, size and how much of it is on the card.
 *
 * @param {object[]} models - The loaded models.
 * @returns {HTMLElement} The rows.
 */
function modelRows(models) {
  if (!models.length) return el("div", `color:${CARD_LOOK.muted}`, "no models loaded");
  const grid = el(
    "div",
    "display:grid;grid-template-columns:minmax(0,1fr) auto auto 46px;gap:3px 8px;align-items:center;min-width:0",
  );
  for (const model of models) {
    const size = Number(model.size) || 0;
    const loaded = Number(model.loaded) || 0;
    const share = size ? Math.min(1, loaded / size) : 1;
    const name = el(
      "span",
      `color:${CARD_LOOK.text};font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0`,
      model.name,
    );
    name.title = `${model.name} on ${model.device || "its device"}`;
    const meter = el(
      "div",
      `height:6px;border-radius:3px;background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well};overflow:hidden`,
    );
    meter.title = `${Math.round(share * 100)}% on the card`;
    meter.append(el("div", `height:100%;width:${share * 100}%;background:${themeVar("cardAccent")}`));
    grid.append(
      name,
      cardChip(model.kind || "model", "plain"),
      el("span", `color:${CARD_LOOK.text};font-variant-numeric:tabular-nums;text-align:right`, readableBytes(size)),
      meter,
    );
  }
  return grid;
}

/**
 * The body of a GPU Probe panel.
 *
 * @param {object} report - The probe's readings.
 * @param {(chips: HTMLElement[]) => void} setChips - Puts chips beside the title.
 * @returns {HTMLElement[]} The body's parts.
 */
function probeBody(report, setChips) {
  const card = report.card ?? {};
  const chips = [cardChip(card.label || "GPU", "accent")];
  if (card.driver) chips.push(cardChip(`driver ${card.driver}`, "plain"));
  const throttle = Array.isArray(card.throttle) ? card.throttle : [];
  if (throttle.some((reason) => reason.startsWith("thermal") || reason.includes("slowdown"))) {
    chips.push(cardChip("thermal limit", "error"));
  } else if (throttle.length) {
    chips.push(cardChip(throttle[0], "plain"));
  }
  setChips(chips);
  const power = card.power === null || card.power === undefined
    ? "-"
    : `${Math.round(card.power)}${card.power_limit ? ` / ${Math.round(card.power_limit)}` : ""} W`;
  const tiles = [
    tile("temperature", figure(card.temperature, " °C"), heat(card.temperature, card.target ?? card.slowdown),
      card.target ? `holds itself to ${card.target} °C` : ""),
    tile("load", figure(card.utilization, " %")),
    tile("power", power),
    tile("fan", figure(card.fan, " %")),
    tile("clock", figure(card.clock, " MHz"), undefined,
      card.memory_clock ? `memory at ${card.memory_clock} MHz` : ""),
  ];
  if (Number.isFinite(card.pstate)) tiles.push(tile("state", `P${card.pstate}`, undefined, "P0 is full speed, P8 idle"));
  const models = Array.isArray(report.models) ? report.models : [];
  const memory = section("memory");
  memory.body.append(...memoryBar(report.memory ?? {}, models));
  const loaded = section(`loaded models · ${models.length}`);
  loaded.body.append(modelRows(models));
  return [tileRow(tiles), memory.element, loaded.element];
}

/**
 * The body of a GPU Thermal Wait panel.
 *
 * @param {object} report - The wait's readings, finished or live.
 * @param {(chips: HTMLElement[]) => void} setChips - Puts chips beside the title.
 * @returns {HTMLElement[]} The body's parts.
 */
function waitBody(report, setChips) {
  const state = STATES[report.reason || report.phase] ?? STATES.cooling;
  setChips([cardChip(report.label || "GPU", "accent"), cardChip(state[0], state[1])]);
  const goal = Number.isFinite(report.target) ? report.target : null;
  const note = report.auto === false ? "idle, as given" : goal === null ? "working out idle" : "idle, worked out";
  const tiles = [
    tile("waited", duration(report.elapsed)),
    tile("started at", figure(report.start, " °C"), heat(report.start)),
    tile("threshold", `+${Number(report.threshold ?? 0)} °C`),
  ];
  if (Number.isFinite(report.start) && Number.isFinite(report.temperature)) {
    tiles.push(tile("cooled by", `${Math.max(0, report.start - report.temperature)} °C`));
  }
  return [
    readout(report.temperature, goal, note),
    tileRow(tiles),
    trace(Array.isArray(report.samples) ? report.samples : [], { target: goal }),
  ];
}

/**
 * The body of a GPU Thermal Wait Model Hook panel.
 *
 * @param {object} report - The hook's settings or a live reading from sampling.
 * @param {(chips: HTMLElement[]) => void} setChips - Puts chips beside the title.
 * @returns {HTMLElement[]} The body's parts.
 */
function guardBody(report, setChips) {
  const state = STATES[report.phase] ?? STATES.armed;
  setChips([cardChip(report.label || "GPU", "accent"), cardChip(state[0], state[1])]);
  const goal = Number.isFinite(report.target) ? report.target : null;
  const note = `pauses at ${figure(report.ceiling, " °C")}, resumes ${goal === null ? "near idle" : `at ${goal} °C`}`;
  const tiles = [
    tile("pauses", String(report.pauses ?? 0), report.pauses ? themeVar("warning") : undefined),
    tile("paused for", duration(report.paused ?? 0)),
    tile("hottest", figure(report.hottest, " °C"), heat(report.hottest, report.ceiling)),
  ];
  if (report.phase === "paused") tiles.unshift(tile("this pause", duration(report.elapsed), themeVar("warning")));
  return [
    readout(report.temperature, report.phase === "paused" ? goal : null, note, report.ceiling),
    tileRow(tiles),
    trace(Array.isArray(report.samples) ? report.samples : [], { target: goal, ceiling: report.ceiling }),
  ];
}

/**
 * The body of a Sleep panel.
 *
 * @param {object} report - The wait's figures, finished or live.
 * @param {(chips: HTMLElement[]) => void} setChips - Puts chips beside the title.
 * @param {number} now - Milliseconds since the live wait began, for a live report.
 * @returns {HTMLElement[]} The body's parts.
 */
function sleepBody(report, setChips, now) {
  const seconds = Math.max(0, Number(report.seconds) || 0);
  const live = report.phase === "sleeping";
  const done = live ? Math.min(seconds, now / 1000) : Number(report.elapsed) || seconds;
  setChips([cardChip(live ? "waiting" : "done", live ? "warning" : "success")]);
  const share = seconds > 0 ? Math.min(1, done / seconds) : 1;
  const bar = el(
    "div",
    `flex:none;height:8px;border-radius:4px;background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well};overflow:hidden`,
  );
  bar.append(el(
    "div",
    `height:100%;width:${share * 100}%;border-radius:4px;background:${live ? themeVar("warning") : themeVar("cardAccent")}`,
  ));
  const words = live
    ? `${duration(Math.max(0, seconds - done))} left of ${duration(seconds)}`
    : `slept ${Number(done).toFixed(2)} s`;
  return [el("div", `color:${CARD_LOOK.text};font-variant-numeric:tabular-nums`, words), bar];
}

// The words a panel shows before its node has run.
const EMPTY = {
  probe: "queue the graph to read the card",
  wait: "queue the graph: the temperature is traced here while it waits",
  guard: "queue the graph: sampling pauses here when the card runs hot",
  sleep: "queue the graph to wait",
};

// The title each panel carries before a reading names the card.
const TITLES = { probe: "GPU Probe", wait: "Cooling", guard: "Thermal guard", sleep: "Wait" };

/**
 * Build a panel for one node and keep it on the node's latest reading.
 *
 * @param {object} node - The node being created.
 * @param {string} kind - `probe`, `wait`, `guard` or `sleep`.
 * @returns {void}
 */
function attachPanel(node, kind) {
  let report = null;
  let liveSince = 0;
  let frame = 0;

  const root = el(
    "div",
    "display:flex;flex-direction:column;gap:6px;padding:7px 9px;height:100%;"
      + "font:11px/1.35 system-ui,sans-serif;min-width:0",
  );
  const header = el("div", "flex:none;display:flex;align-items:center;gap:6px;min-width:0");
  const title = el(
    "span",
    `flex:1 1 auto;min-width:0;font:650 12px/1.3 system-ui,sans-serif;color:${CARD_LOOK.title};`
      + "white-space:nowrap;overflow:hidden;text-overflow:ellipsis",
    TITLES[kind],
  );
  const chipRow = el("span", "flex:none;display:flex;gap:4px;align-items:center");
  header.append(title, chipRow);
  const body = el(
    "div",
    "flex:1 1 auto;min-height:0;display:flex;flex-direction:column;gap:6px;overflow:auto;min-width:0",
  );
  root.append(header, cardRule(), body);

  const setChips = (chips) => chipRow.replaceChildren(...chips);

  const draw = () => {
    try {
      if (!report) {
        title.textContent = TITLES[kind];
        setChips([]);
        body.replaceChildren(el("div", `color:${CARD_LOOK.muted}`, EMPTY[kind]));
        return;
      }
      if (kind === "probe") {
        title.textContent = report.card?.name || TITLES.probe;
        body.replaceChildren(...probeBody(report, setChips));
      } else if (kind === "wait") {
        title.textContent = report.name ? `Cooling · ${report.name}` : TITLES.wait;
        body.replaceChildren(...waitBody(report, setChips));
      } else if (kind === "guard") {
        title.textContent = report.name ? `Thermal guard · ${report.name}` : TITLES.guard;
        body.replaceChildren(...guardBody(report, setChips));
      } else {
        title.textContent = TITLES.sleep;
        body.replaceChildren(...sleepBody(report, setChips, performance.now() - liveSince));
      }
    } catch (error) {
      console.error(`[${EXT_NAME}] Failed to draw the ${kind} panel:`, error);
    }
  };

  const stopTicking = () => {
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
  };
  const tick = () => {
    frame = 0;
    draw();
    const left = (Number(report?.seconds) || 0) * 1000 - (performance.now() - liveSince);
    if (report?.phase === "sleeping" && left > 0) frame = requestAnimationFrame(tick);
  };

  const take = (output) => {
    const entry = output?.[OUTPUT_KEY]?.[0];
    if (entry && entry.kind === kind && ownOutput(entry)) {
      stopTicking();
      report = entry;
    }
  };

  const panel = {
    element: root,
    height: HEIGHTS[kind],
    minWidth: WIDTHS[kind],
    refresh() {
      try {
        const store = app?.nodeOutputs ?? {};
        take(store[nodeLocator(node)] ?? store[executionId(node)]);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to read the last run:`, error);
      }
      draw();
    },
  };

  const releaseWheel = captureWheel(root, (event) => {
    if (body.scrollHeight <= body.clientHeight) return false;
    const before = body.scrollTop;
    body.scrollTop += wheelPixels(event, body).y;
    return body.scrollTop !== before;
  });

  const onExecuted = (event) => {
    try {
      const detail = event?.detail;
      const shown = String(detail?.display_node ?? detail?.node ?? "");
      if (!shown || shown !== executionId(node)) return;
      take(detail?.output);
      draw();
    } catch (error) {
      console.error(`[${EXT_NAME}] Failed to read the node's run:`, error);
    }
  };
  const onLive = (event) => {
    try {
      const detail = event?.detail;
      if (!detail || detail.kind !== kind || String(detail.node_id) !== executionId(node)) return;
      if (kind === "guard" && report?.kind === "guard" && detail.ceiling === undefined) return;
      report = { ...(kind === "guard" ? report : {}), ...detail };
      if (kind === "sleep") {
        liveSince = performance.now();
        stopTicking();
        tick();
        return;
      }
      draw();
    } catch (error) {
      console.error(`[${EXT_NAME}] Failed to read a live reading:`, error);
    }
  };
  api.addEventListener("executed", onExecuted);
  api.addEventListener(EVENT, onLive);

  appendInterfaceWidget(node, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });

  const originalOnConfigure = node.onConfigure;
  node.onConfigure = function (...args) {
    const result = originalOnConfigure?.apply(this, args);
    if (!graphLoading()) panel.refresh();
    return result;
  };

  const originalOnRemoved = node.onRemoved;
  node.onRemoved = function (...args) {
    const result = originalOnRemoved?.apply(this, args);
    try {
      stopTicking();
      releaseWheel();
      api.removeEventListener("executed", onExecuted);
      api.removeEventListener(EVENT, onLive);
    } catch (error) {
      console.error(`[${EXT_NAME}] Failed to release the ${kind} panel:`, error);
    }
    return result;
  };

  draw();
}

registerExtension({
  name: EXT_NAME,
  beforeRegisterNodeDef(nodeType, nodeData) {
    const kind = KINDS[nodeData?.name];
    if (!kind) return;
    const proto = nodeType.prototype;
    if (proto.__was_gpu_and_wait_wrapped) return;
    proto.__was_gpu_and_wait_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        attachPanel(this, kind);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the ${kind} panel:`, error);
      }
      return result;
    };
  },
});
