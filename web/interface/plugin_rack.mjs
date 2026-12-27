/**
 * An audio plugin's knobs laid out as an instrument panel: dials, menus and switches, in modules,
 * on pages.
 *
 * A place is where a knob stands, 0 to 1. Every word a plugin gives is drawn as text.
 */

import { CARD_LOOK } from "./card.mjs";
import { copyText } from "./clipboard.mjs";
import { openPopupMenu } from "./popup_menu.mjs";
import { themeVar } from "./theme.mjs";
import { LABEL, LOOK, SANS, SCROLLBARS, button, el, segment, segmentGroup, setSegment } from "./window_kit.mjs";

const LOG_NAME = "WASNodeSuite.PluginRack";
const SVG = "http://www.w3.org/2000/svg";

// A dial's travel and where it begins, in degrees clockwise from the right.
const SWEEP = 270;
const START = 135;

// Pixels of drag that turn a dial all the way, and with Shift held.
const TRAVEL = 180;
const FINE = 1800;

// Share of the way one arrow key turns a dial, and with Shift held.
const KEY_STEP = 0.01;
const KEY_FINE = 0.001;

// Knobs drawn for one search, and texts kept.
const MOST_FOUND = 200;
const MOST_TEXTS = 4000;

// Sizes on a node, and in a window of its own.
const SMALL = Object.freeze({ cell: 60, dial: 38, name: 10, gap: 6 });
const LARGE = Object.freeze({ cell: 78, dial: 50, name: 11.5, gap: 10 });

const ACCENT = themeVar("cardAccent");
const FG = themeVar("fg");
const TRACK = `color-mix(in srgb, ${FG} 16%, transparent)`;
const REST = `color-mix(in srgb, ${FG} 62%, transparent)`;

const TURNED = "turned";

const held = (value) => Math.min(1, Math.max(0, value));
const rounded = (value) => Math.round(held(value) * 1e6) / 1e6;

/** A point on a dial, by place and distance from its middle. */
function point(place, radius) {
  const angle = ((START + SWEEP * place) * Math.PI) / 180;
  return [24 + radius * Math.cos(angle), 24 + radius * Math.sin(angle)];
}

/** The path of an arc between two places. */
function arc(from, to, radius) {
  const [low, high] = from <= to ? [from, to] : [to, from];
  if (high - low < 0.002) return "";
  const [x1, y1] = point(low, radius);
  const [x2, y2] = point(high, radius);
  return `M${x1.toFixed(2)} ${y1.toFixed(2)}A${radius} ${radius} 0 ${SWEEP * (high - low) > 180 ? 1 : 0} 1 ${x2.toFixed(2)} ${y2.toFixed(2)}`;
}

function shape(tag, attributes) {
  const made = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) made.setAttribute(name, value);
  return made;
}

/** The choice nearest a place. */
function nearest(choices, place) {
  let best = 0;
  choices.forEach((choice, index) => {
    if (Math.abs(choice.at - place) < Math.abs(choices[best].at - place)) best = index;
  });
  return best;
}

/**
 * Build the panel.
 *
 * @param {object} options - What the panel is given.
 * @param {() => object} options.turned - The knobs turned, as id to place.
 * @param {(id: number, place: number|null, knob: object) => void} options.turn - Keeps a knob's place, `null` for the preset's.
 * @param {(id: number, place: number) => Promise<string>} options.words - What the plugin writes for a place.
 * @param {(id: number, words: string) => Promise<{at: number|null, text: string}>} options.typed - Where the plugin puts a typed value.
 * @param {() => void} [options.onPage] - Called when a page is picked, which ends a search.
 * @param {string} [options.logName] - The prefix a failure is logged under.
 * @returns {object} `element`, `scroller`, `show(info)`, `search(text)`, `large(on)`, `refresh()` and `dispose()`.
 */
export function createPluginRack(options) {
  const logName = options.logName ?? LOG_NAME;
  let size = SMALL;
  let info = null;
  let knobs = new Map();
  let named = new Map();
  let page = "";
  let bank = "";
  let sought = "";
  let idleShown = false;
  let width = 0;
  let live = true;
  let pumping = false;
  const texts = new Map();
  const wanted = new Map();
  const controls = new Map();

  const element = el("div", "display:flex;flex-direction:column;gap:6px;flex:1 1 auto;min-height:0;min-width:0");
  const tabs = el("div", "display:flex;gap:6px;flex:0 0 auto;min-width:0");
  const scroller = el("div", `flex:1 1 auto;min-height:0;overflow:auto;overscroll-behavior:contain;${SCROLLBARS}`);
  element.append(tabs, scroller);
  for (const type of ["pointerdown", "mousedown", "dblclick"]) {
    element.addEventListener(type, (event) => event.stopPropagation());
  }

  element.addEventListener("keydown", (event) => {
    if (event.key === " " || event.key === "Enter") event.stopPropagation();
  });

  // Places and texts ---------------------------------------------------------------------------------

  const homeOf = (knob) => knob.home ?? knob.value;
  const isTurned = (knob) => Object.hasOwn(options.turned(), knob.id);
  const placeOf = (knob) => (isTurned(knob) ? options.turned()[knob.id] : homeOf(knob));

  /** What stands under a knob at a place, asked of the plugin where it is not known yet. */
  function textAt(knob, place) {
    if (knob.look === "idle") return "";
    if (knob.mute) return `${Math.round(place * 100)} %`;
    if (knob.choices) return knob.choices[nearest(knob.choices, place)].text;
    if (Math.abs(place - knob.value) < 1e-6) return knob.text;
    const known = texts.get(`${knob.id}@${place}`);
    if (known !== undefined) return known;
    wanted.set(knob.id, place);
    pump();
    return null;
  }

  async function pump() {
    if (pumping) return;
    pumping = true;
    try {
      while (live && wanted.size) {
        const [id, place] = wanted.entries().next().value;
        wanted.delete(id);
        const mine = info;
        let text = `${(place * 100).toFixed(1)} %`;
        try {
          text = (await options.words(id, place)) || text;
        } catch (error) {
          console.warn(`[${logName}] The plugin did not say what a knob stands at:`, error);
        }
        if (mine !== info) continue;
        if (texts.size > MOST_TEXTS) texts.clear();
        texts.set(`${id}@${place}`, text);
        for (const control of controls.get(id) ?? []) control.say(place, text);
      }
    } finally {
      pumping = false;
    }
  }

  function commit(knob, place) {
    const at = place === null ? null : rounded(place);
    const before = Object.keys(options.turned()).length;
    options.turn(knob.id, at, knob);
    for (const control of controls.get(knob.id) ?? []) control.paint();
    if (Object.keys(options.turned()).length !== before) {
      if (page === TURNED && !sought) draw();
      else drawTabs();
    }
  }

  // Controls -----------------------------------------------------------------------------------------

  /** The name a knob is known by to a node that moves it. */
  const callName = (knob) => (named.get(knob.name.toLowerCase()) === 1 ? knob.name : String(knob.id));

  function menu(event, knob, control) {
    event.preventDefault();
    event.stopPropagation();
    openPopupMenu({
      x: event.clientX,
      y: event.clientY,
      logName,
      items: [
        { header: knob.name },
        { label: "Back to the preset", disabled: !isTurned(knob), onSelect: () => commit(knob, null) },
        { label: "Type a value", disabled: knob.look === "idle" || !control.type, onSelect: () => control.type() },
        { separator: true },
        { label: "Copy its name", detail: "for Plugin Knob Motion", onSelect: () => copyText(callName(knob)) },
      ],
    });
  }

  /** A cell with room for a face, a value and a name. */
  function cell(knob, label, span) {
    const box = el("div", `grid-column:span ${span};display:flex;flex-direction:column;align-items:center;gap:2px;min-width:0;`
      + `text-align:center;font:${size.name}px/1.25 ${SANS};opacity:${knob.look === "idle" ? 0.4 : 1}`);
    box.title = knob.group ? `${knob.group}: ${knob.name}` : knob.name;
    const face = el("div", `display:flex;align-items:center;justify-content:center;width:100%;height:${size.dial}px`);
    const value = el("div", "width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"
      + `font-variant-numeric:tabular-nums;color:${LOOK.muted};min-height:1.25em`);
    const name = el("div", "width:100%;display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;overflow:hidden;"
      + "overflow-wrap:anywhere", label || knob.name);
    box.append(face, value, name);
    return { box, face, value, name };
  }

  /** A field over a value, for typing another. */
  function typing(knob, parts, done) {
    if (parts.box.querySelector("input")) return;
    const field = el("input", `width:100%;box-sizing:border-box;padding:0 2px;height:1.5em;font:inherit;text-align:center;`
      + `color:${LOOK.text};background:${LOOK.surface};border:1px solid ${ACCENT};border-radius:3px;outline:none`);
    field.value = parts.value.textContent;
    field.setAttribute("aria-label", `${knob.name}: a value`);
    parts.value.replaceWith(field);
    let over = false;
    const close = () => {
      if (over) return;
      over = true;
      field.replaceWith(parts.value);
      done();
    };
    for (const type of ["keyup", "keypress", "pointerdown", "dblclick"]) field.addEventListener(type, (event) => event.stopPropagation());
    field.addEventListener("keydown", async (event) => {
      event.stopPropagation();
      if (event.key === "Escape") close();
      if (event.key !== "Enter") return;
      event.preventDefault();
      const place = await readTyped(knob, field.value.trim());
      if (place !== null) commit(knob, place);
      if (place !== null || over) close();
      else field.style.borderColor = LOOK.danger;
    });
    field.addEventListener("blur", close);
    field.focus({ preventScroll: true });
    field.select();
  }

  /** Where a typed value stands, or null where nobody can read it. */
  async function readTyped(knob, words) {
    if (!words) return null;
    if (knob.choices) {
      const plain = words.toLowerCase();
      const found = knob.choices.find((choice) => choice.text.toLowerCase() === plain)
        ?? knob.choices.find((choice) => choice.text.toLowerCase().startsWith(plain));
      if (found) return found.at;
    }
    if (knob.mute) return /^\d/.test(words) ? held(Number.parseFloat(words.replace(",", ".")) / 100) : null;
    // A number, a note name, or an end of the travel by its name.
    if (!/\d|inf|off|min|max/i.test(words)) return null;
    const thousands = /^([+-]?[\d.,]+)\s*k(?:hz)?$/i.exec(words);
    const said = thousands && /\d\s*hz$/i.test(knob.text) ? `${Number(thousands[1].replace(",", ".")) * 1000} Hz` : words;
    try {
      const answer = await options.typed(knob.id, said);
      if (answer.at === null || !Number.isFinite(answer.at)) return null;
      texts.set(`${knob.id}@${rounded(answer.at)}`, answer.text);
      return answer.at;
    } catch (error) {
      console.warn(`[${logName}] The plugin did not take a typed value:`, error);
      return null;
    }
  }

  function dial(knob, label) {
    const parts = cell(knob, label, 1);
    const { box, face, value, name } = parts;
    const last = knob.choices ? knob.choices.length - 1 : 0;
    const drawing = shape("svg", { viewBox: "0 0 48 48", width: size.dial, height: size.dial });
    drawing.style.cssText = "display:block;cursor:ns-resize;touch-action:none;border-radius:50%;outline:none";
    const middle = knob.middle ?? 0;
    const track = shape("path", { d: arc(0, 1, 20), fill: "none", "stroke-width": 3.5, "stroke-linecap": "round" });
    track.style.stroke = TRACK;
    const filled = shape("path", { fill: "none", "stroke-width": 3.5, "stroke-linecap": "round" });
    const home = shape("path", { fill: "none", "stroke-width": 2 });
    home.style.stroke = FG;
    const body = shape("circle", { cx: 24, cy: 24, r: 14 });
    body.style.cssText = `fill:color-mix(in srgb, ${FG} 11%, ${themeVar("panelBg")});stroke:${TRACK};stroke-width:1`;
    const hand = shape("line", { "stroke-width": 2.6, "stroke-linecap": "round" });
    drawing.append(track);
    for (const choice of last && last <= 12 ? knob.choices : []) {
      const [x, y] = point(choice.at, 23);
      const dot = shape("circle", { cx: x.toFixed(2), cy: y.toFixed(2), r: 1 });
      dot.style.fill = REST;
      drawing.append(dot);
    }
    drawing.append(filled, home, body, hand);
    face.append(drawing);
    drawing.setAttribute("tabindex", "0");
    drawing.setAttribute("role", "slider");
    drawing.setAttribute("aria-label", knob.name);
    drawing.setAttribute("aria-orientation", "vertical");
    drawing.setAttribute("aria-valuemin", "0");
    drawing.setAttribute("aria-valuemax", last ? String(last) : "1");
    value.style.cursor = "text";

    let at = placeOf(knob);
    const draw = (place, changed) => {
      at = place;
      const tone = changed ? ACCENT : REST;
      filled.setAttribute("d", arc(middle, place, 20));
      filled.style.stroke = tone;
      const [x1, y1] = point(place, 6);
      const [x2, y2] = point(place, 12.5);
      for (const [key, number] of Object.entries({ x1, y1, x2, y2 })) hand.setAttribute(key, number.toFixed(2));
      hand.style.stroke = changed ? ACCENT : FG;
      const [hx, hy] = point(homeOf(knob), 17.5);
      const [gx, gy] = point(homeOf(knob), 23.5);
      home.setAttribute("d", changed ? `M${hx.toFixed(2)} ${hy.toFixed(2)}L${gx.toFixed(2)} ${gy.toFixed(2)}` : "");
      name.style.color = changed ? ACCENT : "";
      drawing.setAttribute("aria-valuenow", last ? String(nearest(knob.choices, place)) : place.toFixed(3));
      const text = textAt(knob, place);
      if (text !== null) spell(text);
    };
    const spell = (text) => {
      value.textContent = text;
      value.title = text;
      drawing.setAttribute("aria-valuetext", text);
    };
    const paint = () => draw(placeOf(knob), isTurned(knob));
    const step = (count, fine) => {
      if (last) return knob.choices[Math.min(last, Math.max(0, nearest(knob.choices, at) + count))].at;
      return held(at + count * (fine ? KEY_FINE : KEY_STEP));
    };

    drawing.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      event.preventDefault();
      event.stopPropagation();
      drawing.focus({ preventScroll: true });
      let raw = last ? nearest(knob.choices, at) / last : at;
      let [x, y, moved] = [event.clientX, event.clientY, false];
      const ends = new AbortController();
      const placed = () => (last ? knob.choices[Math.round(raw * last)].at : rounded(raw));
      const finish = (keep) => {
        ends.abort();
        if (keep && moved) commit(knob, placed());
        else paint();
      };
      drawing.addEventListener("pointermove", (move) => {
        const far = y - move.clientY + move.clientX - x;
        [x, y] = [move.clientX, move.clientY];
        if (!far) return;
        moved = true;
        raw = held(raw + far / (move.shiftKey ? FINE : TRAVEL));
        draw(placed(), true);
      }, { signal: ends.signal });
      drawing.addEventListener("pointerup", () => finish(true), { signal: ends.signal });
      drawing.addEventListener("pointercancel", () => finish(false), { signal: ends.signal });
      try {
        drawing.setPointerCapture(event.pointerId);
      } catch (error) {
        console.error(`[${logName}] Failed to capture the pointer:`, error);
      }
    });
    drawing.addEventListener("dblclick", (event) => {
      event.stopPropagation();
      if (isTurned(knob)) commit(knob, null);
    });
    const control = {
      paint,
      say: (place, text) => { if (place === at) spell(text); },
      type: () => typing(knob, parts, paint),
      focus: () => drawing.focus({ preventScroll: true }),
    };
    drawing.addEventListener("keydown", (event) => {
      const count = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 10, PageDown: -10 }[event.key];
      if (count) commit(knob, step(count, event.shiftKey));
      else if (event.key === "Home" || event.key === "End") commit(knob, event.key === "Home" ? 0 : 1);
      else if (event.key === "Delete" || event.key === "Backspace") commit(knob, null);
      else if (event.key === "Enter") control.type();
      else return;
      event.preventDefault();
      event.stopPropagation();
    });
    drawing.addEventListener("focus", () => { drawing.style.boxShadow = `0 0 0 1.5px ${LOOK.accent}`; });
    drawing.addEventListener("blur", () => { drawing.style.boxShadow = "none"; });
    value.addEventListener("click", () => control.type());
    paint();
    return { box, control };
  }

  function choice(knob, label) {
    const { box, face, value, name } = cell(knob, label, 2);
    value.remove();
    const press = el("button", `box-sizing:border-box;width:100%;min-width:0;display:flex;align-items:center;gap:4px;cursor:pointer;`
      + `padding:0 6px;height:${Math.round(size.dial * 0.62)}px;border-radius:5px;font:${size.name + 0.5}px ${SANS};`
      + `color:${LOOK.text};background:${LOOK.surface};border:1px solid ${LOOK.border};outline:none`);
    press.type = "button";
    const said = el("span", "flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;text-align:left");
    press.append(said, el("span", `flex:none;color:${LOOK.muted};font-size:8px`, "▼"));
    press.setAttribute("aria-label", knob.name);
    press.setAttribute("aria-haspopup", "menu");
    face.append(press);
    const paint = () => {
      const changed = isTurned(knob);
      said.textContent = knob.choices[nearest(knob.choices, placeOf(knob))].text;
      press.title = said.textContent;
      press.style.borderColor = changed ? ACCENT : LOOK.border;
      name.style.color = changed ? ACCENT : "";
    };
    press.addEventListener("click", () => {
      const now = nearest(knob.choices, placeOf(knob));
      const rect = press.getBoundingClientRect();
      openPopupMenu({
        x: rect.left,
        y: rect.bottom + 2,
        logName,
        items: knob.choices.map((entry, index) => ({ label: entry.text, checked: index === now, onSelect: () => commit(knob, entry.at) })),
      });
    });
    press.addEventListener("keydown", (event) => {
      const count = { ArrowUp: -1, ArrowDown: 1 }[event.key];
      if (event.key === "Delete" || event.key === "Backspace") commit(knob, null);
      else if (count) {
        const next = nearest(knob.choices, placeOf(knob)) + count;
        if (knob.choices[next]) commit(knob, knob.choices[next].at);
      } else return;
      event.preventDefault();
      event.stopPropagation();
    });
    press.addEventListener("focus", () => { press.style.boxShadow = `0 0 0 1px ${LOOK.accent}`; });
    press.addEventListener("blur", () => { press.style.boxShadow = "none"; });
    paint();
    return { box, control: { paint, say: () => {}, focus: () => press.focus({ preventScroll: true }) } };
  }

  function toggle(knob, label) {
    const { box, face, value, name } = cell(knob, label, 1);
    const press = el("button", `box-sizing:border-box;position:relative;width:${Math.round(size.dial * 0.84)}px;`
      + `height:${Math.round(size.dial * 0.44)}px;padding:0;border-radius:99px;cursor:pointer;outline:none;border:1px solid ${LOOK.border}`);
    press.type = "button";
    press.setAttribute("role", "switch");
    press.setAttribute("aria-label", knob.name);
    const thumb = el("span", "position:absolute;top:2px;bottom:2px;aspect-ratio:1;border-radius:50%;transition:left 90ms");
    press.append(thumb);
    face.append(press);
    const paint = () => {
      const changed = isTurned(knob);
      const on = nearest(knob.choices, placeOf(knob)) === 1;
      const text = knob.choices[on ? 1 : 0].text;
      press.setAttribute("aria-checked", String(on));
      press.style.background = on ? `color-mix(in srgb, ${changed ? ACCENT : FG} 42%, transparent)` : LOOK.surface;
      press.style.borderColor = changed ? ACCENT : LOOK.border;
      thumb.style.background = on || changed ? FG : LOOK.muted;
      thumb.style.left = on ? `calc(100% - ${Math.round(size.dial * 0.44) - 4}px)` : "2px";
      value.textContent = text;
      value.title = text;
      name.style.color = changed ? ACCENT : "";
    };
    press.addEventListener("click", () => {
      commit(knob, knob.choices[nearest(knob.choices, placeOf(knob)) === 1 ? 0 : 1].at);
    });
    press.addEventListener("keydown", (event) => {
      if (event.key !== "Delete" && event.key !== "Backspace") return;
      event.preventDefault();
      event.stopPropagation();
      commit(knob, null);
    });
    press.addEventListener("focus", () => { press.style.boxShadow = `0 0 0 1px ${LOOK.accent}`; });
    press.addEventListener("blur", () => { press.style.boxShadow = "none"; });
    paint();
    return { box, control: { paint, say: () => {}, focus: () => press.focus({ preventScroll: true }) } };
  }

  // Modules and pages ---------------------------------------------------------------------------------

  const spanOf = (knob) => (knob.look === "choice" ? 2 : 1);

  /** A card with a module's knobs. */
  function card(title, entries) {
    const units = entries.reduce((sum, [knob]) => sum + spanOf(knob), 0);
    const most = Math.max(...entries.map(([knob]) => spanOf(knob)));
    const columns = Math.max(most, units <= 5 ? units : units <= 12 ? Math.ceil(units / 2) : Math.min(10, Math.ceil(units / 3)));
    const wide = columns * size.cell + (columns - 1) * size.gap + 18;
    const box = el("section", `flex:1 1 ${wide}px;max-width:${Math.round(wide * 1.7)}px;min-width:0;box-sizing:border-box;`
      + `display:flex;flex-direction:column;gap:6px;padding:7px 8px 8px;border-radius:7px;`
      + `border:1px solid ${CARD_LOOK.edge};background:${CARD_LOOK.inset}`);
    if (title) box.append(el("div", `${LABEL};font-size:10px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap`, title));
    const grid = el("div", `display:grid;grid-template-columns:repeat(auto-fill,minmax(${size.cell}px,1fr));gap:${size.gap + 2}px ${size.gap}px;align-items:start`);
    for (const [knob, label] of entries) {
      const made = { choice, switch: toggle }[knob.look]?.(knob, label) ?? dial(knob, label);
      made.box.addEventListener("contextmenu", (event) => menu(event, knob, made.control));
      if (!controls.has(knob.id)) controls.set(knob.id, []);
      controls.get(knob.id).push(made.control);
      grid.append(made.box);
    }
    box.append(grid);
    return box;
  }

  const keyOf = (each) => (each.bank ? `bank:${each.title}` : `page:${each.title}`);
  const chosenPage = () => info.pages.find((each) => keyOf(each) === page && (!each.bank || each.bank === bank));

  /** What is on the panel now, as `[title, [[knob, label], ...]]`, and how many knobs are left out. */
  function modules() {
    const out = [];
    let idle = 0;
    if (sought || page === TURNED) {
      const words = sought.toLowerCase().split(/\s+/).filter(Boolean);
      let count = 0;
      for (const each of info.pages) {
        const entries = [];
        for (const module of each.modules) {
          for (const [id] of module.knobs) {
            const knob = knobs.get(id);
            const whole = `${each.bank} ${each.title} ${module.title} ${knob?.name}`.toLowerCase();
            if (!knob || !(sought ? words.every((word) => whole.includes(word)) : isTurned(knob))) continue;
            if (++count <= MOST_FOUND) entries.push([knob, knob.name]);
          }
        }
        if (entries.length) out.push([[each.bank, each.title].filter(Boolean).join(" "), entries]);
      }
      return { out, idle, more: Math.max(0, count - MOST_FOUND) };
    }
    for (const module of chosenPage()?.modules ?? []) {
      const entries = [];
      for (const [id, label] of module.knobs) {
        const knob = knobs.get(id);
        if (!knob) continue;
        if (knob.look === "idle" && !isTurned(knob)) {
          idle += 1;
          if (!idleShown) continue;
        }
        entries.push([knob, label]);
      }
      if (entries.length) out.push([module.title, entries]);
    }
    return { out, idle, more: 0 };
  }

  function drawTabs() {
    if (!info) return;
    const many = Object.keys(options.turned()).filter((id) => knobs.has(Number(id))).length;
    const entries = [...new Map(info.pages.map((each) => [keyOf(each), each.title])).entries()];
    if (many || page === TURNED) entries.push([TURNED, `Turned ${many}`]);
    const banks = [...new Set(info.pages.map((each) => each.bank).filter(Boolean))];
    tabs.style.display = entries.length > 1 ? "flex" : "none";
    const pick = (key) => {
      page = key;
      sought = "";
      options.onPage?.();
      draw();
      scroller.scrollTop = 0;
    };
    const parts = [];
    const room = width - (banks.length ? banks.length * 30 + 6 : 0);
    if (entries.reduce((sum, [, title]) => sum + title.length * 6.6 + 15, 0) <= room) {
      const made = entries.map(([key, title]) => {
        const tab = segment(title, title, () => pick(key), logName);
        tab.style.flex = "1 1 auto";
        tab.style.padding = "0 7px";
        setSegment(tab, !sought && key === page);
        return tab;
      });
      parts.push(segmentGroup(made));
    } else {
      const at = Math.max(0, entries.findIndex(([key]) => key === page));
      const walk = (count) => pick(entries[(at + count + entries.length) % entries.length][0]);
      const names = segment(`${entries[at][1]}  ▾`, "The plugin's pages", (event) => {
        const rect = event.currentTarget.getBoundingClientRect();
        openPopupMenu({ x: rect.left, y: rect.bottom + 2, logName,
          items: entries.map(([key, title]) => ({ label: title, checked: key === page, onSelect: () => pick(key) })) });
      }, logName);
      const [back, on] = [segment("‹", "The page before", () => walk(-1), logName), segment("›", "The next page", () => walk(1), logName)];
      back.style.flex = "0 0 30px";
      on.style.flex = "0 0 30px";
      setSegment(names, !sought);
      parts.push(segmentGroup([back, names, on]));
    }
    if (banks.length) {
      const made = banks.map((each) => {
        const side = segment(each, `The knobs of ${each}`, () => { bank = each; draw(); }, logName);
        setSegment(side, each === bank);
        return side;
      });
      const group = segmentGroup(made, 0);
      group.style.flex = "0 0 auto";
      if (!sought && page.startsWith("bank:")) parts.push(group);
    }
    tabs.replaceChildren(...parts);
  }

  function draw() {
    controls.clear();
    wanted.clear();
    if (!info) {
      tabs.replaceChildren();
      scroller.replaceChildren();
      return;
    }
    if (page !== TURNED && !info.pages.some((each) => keyOf(each) === page)) {
      const lively = (each) => each.modules.some((module) => module.knobs.some(([id]) => knobs.get(id)?.look !== "idle"));
      const first = info.pages.find(lively) ?? info.pages[0];
      page = first ? keyOf(first) : "";
    }
    const banks = info.pages.map((each) => each.bank).filter(Boolean);
    if (!banks.includes(bank)) bank = banks[0] ?? "";
    drawTabs();
    const { out, idle, more } = modules();
    const made = [el("div", `display:flex;flex-wrap:wrap;align-items:flex-start;gap:${size.gap}px`)];
    made[0].append(...out.map(([title, entries]) => card(title, entries)));
    const note = (words) => el("div", `padding:8px 4px;font:12px ${SANS};color:${LOOK.muted}`, words);
    if (!out.length) made.push(note(sought ? "No knob holds those words" : page === TURNED ? "No knob is turned" : "Nothing here does anything as it is set now"));
    if (more) made.push(note(`${more} more. Type more of a name.`));
    if (idle) {
      const flip = button(idleShown ? "Hide the knobs that do nothing now" : `Show ${idle} that ${idle === 1 ? "does" : "do"} nothing as it is set now`, () => {
        idleShown = !idleShown;
        draw();
      }, { kind: "ghost", logName });
      flip.style.cssText += ";margin:6px auto 2px;display:block;font-size:11px";
      made.push(flip);
    }
    scroller.replaceChildren(...made);
  }

  const watcher = new ResizeObserver(() => {
    const now = element.clientWidth;
    if (!now || Math.abs(now - width) < 2) return;
    width = now;
    drawTabs();
  });
  watcher.observe(element);

  return {
    element,
    scroller,
    /**
     * Draw a plugin, keeping the page and the place on it where they still are.
     *
     * @param {object|null} next - The plugin's `knobs` and `pages`, or null for none.
     */
    show(next) {
      const focused = [...controls].find(([, held]) => held.some(() => element.contains(document.activeElement)))
        ? document.activeElement?.getAttribute("aria-label") : null;
      const top = scroller.scrollTop;
      info = next;
      texts.clear();
      knobs = new Map((next?.knobs ?? []).map((knob) => [knob.id, knob]));
      named = new Map();
      for (const knob of knobs.values()) named.set(knob.name.toLowerCase(), (named.get(knob.name.toLowerCase()) ?? 0) + 1);
      draw();
      scroller.scrollTop = top;
      const again = focused && [...knobs.values()].find((knob) => knob.name === focused);
      if (again) controls.get(again.id)?.[0]?.focus();
    },
    /** Show only the knobs that hold some words, or the page again for none. */
    search(words) {
      if (words === sought) return;
      sought = words;
      draw();
      scroller.scrollTop = 0;
    },
    /** Draw larger, for a window of its own. */
    large(on) {
      size = on ? LARGE : SMALL;
      draw();
    },
    /** Draw again from the knobs that are turned now. */
    refresh: () => draw(),
    dispose() {
      live = false;
      wanted.clear();
      watcher.disconnect();
    },
  };
}
