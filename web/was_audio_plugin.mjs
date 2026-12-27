/**
 * An audio plugin's knobs, laid out under the sound it made, on Synth Plugin and Audio Plugin.
 *
 * Opening a workflow starts no plugin: one is opened when its knobs are asked for, or when the node runs.
 */

import { mountAudioPanel, writeWidget } from "./interface/audio_view.mjs";
import { createFloatingWindow } from "./interface/floating_window.mjs";
import { createPluginRack } from "./interface/plugin_rack.mjs";
import { captureWheel, wheelPixels } from "./interface/pointer.mjs";
import { fetchWithin, timedOut } from "./interface/request.mjs";
import { themeVar } from "./interface/theme.mjs";
import { isWidgetWired, setWidgetHidden } from "./interface/visibility.mjs";
import { chainWidgetCallback } from "./interface/widget.mjs";
import { FIELD, LABEL, LOOK, SANS, SCROLLBARS, SELECTED_FILL, button, el, focusRing, segment, segmentGroup, setSegment } from "./interface/window_kit.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.AudioPlugin";
const ROUTE = "/was/interface/api/audio_plugin";
const WINDOW_KEY = "was.audio_plugin.window";

const NODES = {
  WASSynthPlugin: { sides: [{ key: "out", label: "Sound" }] },
  WASAudioPlugin: { initial: "out" },
};

// Presets drawn at once; a search finds the rest.
const MOST_ROWS = 300;
// Milliseconds a plugin may take to open, and choices rest before the knobs are asked for again.
const OPEN_WITHIN = 70000;
const REST = 220;
const STARTS = "As the plugin starts";
const SMALL = "padding:2px 8px;font-size:11px;min-height:0;line-height:16px";

const widgetOf = (node, name) => node.widgets?.find((widget) => widget.name === name);
const textOf = (node, name) => String(widgetOf(node, name)?.value ?? "");

/** The knobs a node has turned, as id to place. */
function turnedOn(node) {
  try {
    const read = JSON.parse(textOf(node, "knobs") || "{}");
    return Object.fromEntries(Object.entries(read ?? {}).filter(([, value]) => Number.isFinite(value)));
  } catch {
    return {};
  }
}

async function ask(node, body, within) {
  const response = await fetchWithin(ROUTE, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ plugin: textOf(node, "plugin"), preset: textOf(node, "preset"), knobs: textOf(node, "knobs"), ...body }),
  }, within);
  if (response.status === 404) throw new Error("Restart ComfyUI once features.plugins is on");
  const answer = await response.json();
  if (answer.error) throw new Error(answer.error);
  return answer;
}

/** A preset's folder and its own name. */
function parted(preset) {
  const cut = preset.lastIndexOf("/");
  return [cut < 0 ? "" : preset.slice(0, cut), preset.slice(cut + 1)];
}

/**
 * The list of a plugin's own sounds: folders on the left, the sounds of one on the right.
 *
 * @param {(preset: string) => void} onPick - Called with the preset pressed.
 * @returns {{element: HTMLElement, scrollers: HTMLElement[], show: Function}} The list, and the call that draws it.
 */
function presetBrowser(onPick) {
  const element = el("div", "display:none;gap:6px;flex:1 1 auto;min-height:0");
  const column = (grow) => el("div", `flex:${grow} 1 0;min-width:0;overflow:auto;overscroll-behavior:contain;box-sizing:border-box;`
    + `padding:4px;border-radius:5px;background:${themeVar("bgDark")};${SCROLLBARS}`);
  const [folders, sounds] = [column(2), column(3)];
  element.append(folders, sounds);
  let folder = null;

  const row = (title, aside, chosen, onPress) => {
    const press = el("button", `display:flex;gap:8px;width:100%;box-sizing:border-box;border:0;border-radius:4px;padding:3px 7px;`
      + `cursor:pointer;text-align:left;font:12px/1.35 ${SANS};color:${LOOK.text};background:${chosen ? SELECTED_FILL : "none"}`);
    press.type = "button";
    press.append(el("span", "flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap", title),
      el("span", `flex:0 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:${LOOK.muted}`, aside));
    press.addEventListener("click", onPress);
    return press;
  };

  function show(presets, now, words) {
    const wanted = words.toLowerCase().split(/\s+/).filter(Boolean);
    const found = wanted.length ? presets.filter((preset) => wanted.every((word) => preset.toLowerCase().includes(word))) : presets;
    const counts = new Map();
    for (const preset of found) counts.set(parted(preset)[0], (counts.get(parted(preset)[0]) ?? 0) + 1);
    if (!counts.has(folder) && folder !== null) folder = null;
    if (folder === null && !wanted.length) folder = counts.has(parted(now)[0]) ? parted(now)[0] : counts.keys().next().value ?? null;
    const again = (name) => {
      folder = name;
      show(presets, now, words);
    };
    const left = wanted.length ? [row("All of them", String(found.length), folder === null, () => again(null))] : [];
    let above = "";
    for (const [name, count] of counts) {
      const [first, ...rest] = name.split("/");
      if (rest.length && first !== above) left.push(el("div", `${LABEL};font-size:10px;padding:7px 7px 2px`, first.replace(/^patches_/, "")));
      above = first;
      left.push(row(rest.join(", ") || name || "Presets", String(count), name === folder, () => again(name)));
    }
    folders.style.display = counts.size > 1 ? "block" : "none";
    const top = folders.scrollTop;
    folders.replaceChildren(...left);
    folders.scrollTop = top;
    const mine = found.filter((preset) => folder === null || parted(preset)[0] === folder);
    const right = wanted.length ? [] : [row(STARTS, "", !now, () => onPick(""))];
    for (const preset of mine.slice(0, MOST_ROWS)) {
      const [place, name] = parted(preset);
      right.push(row(name, folder === null ? place.split("/").slice(1).join(", ") : "", preset === now, () => onPick(preset)));
    }
    const say = (text) => right.push(el("div", `padding:6px 7px;font:12px ${SANS};color:${LOOK.muted}`, text));
    if (mine.length > MOST_ROWS) say(`${mine.length - MOST_ROWS} more. Type more of a name.`);
    if (!presets.length) say("No presets lie with this plugin");
    else if (!mine.length) say("No preset holds those words");
    sounds.replaceChildren(...right);
    sounds.scrollTop = 0;
  }

  return { element, scrollers: [folders, sounds], show };
}

/**
 * The section under the waveform: a bar with the preset and a search, and the panel of knobs, which a window can take over.
 *
 * @param {object} node - The node.
 * @returns {{element: HTMLElement, update: Function, dispose: Function}} The section.
 */
function knobSection(node) {
  let info = null;
  let asked = 0;
  let browsing = false;
  let turned = turnedOn(node);
  let rest = 0;
  let wheels = [];
  let apart = null;

  const element = el("div", "display:flex;flex-direction:column;flex:7 1 220px;min-height:96px;overflow:hidden");
  const opener = el("div", "display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;flex:1 1 auto;padding:8px;text-align:center");
  const whole = el("div", "display:none;flex-direction:column;gap:6px;flex:1 1 auto;min-height:0;min-width:0");
  element.append(opener, whole);

  const rack = createPluginRack({
    logName: EXT_NAME,
    turned: () => turned,
    turn(id, place, knob) {
      if (place === null) delete turned[id];
      else turned[id] = place;
      keep();
      // Names, ranges and which knobs do anything hang on the choices made.
      if (knob.look !== "dial") again();
    },
    words: async (id, place) => (await ask(node, { op: "text", knob: id, values: [place] })).text?.[0],
    typed: (id, words) => ask(node, { op: "place", knob: id, words: words.slice(0, 120) }),
    onPage: () => { search.value = ""; },
  });
  const browser = presetBrowser((preset) => choose(preset));

  const back = segment("‹", "The preset before", () => walk(-1), EXT_NAME);
  const presetName = segment("", "The plugin's own sounds", () => browse(!browsing), EXT_NAME);
  const presetText = el("span", "min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap", STARTS);
  presetName.append(presetText);
  const on = segment("›", "The next preset", () => walk(1), EXT_NAME);
  back.style.flex = "0 0 26px";
  on.style.flex = "0 0 26px";
  const search = focusRing(el("input", `${FIELD};flex:2 1 110px;min-width:60px;height:30px;padding:0 9px;font-size:12px`));
  search.type = "search";
  search.addEventListener("input", () => {
    if (browsing) browser.show(info?.presets ?? [], textOf(node, "preset"), search.value.trim());
    else rack.search(search.value.trim());
  });
  for (const name of ["keydown", "keyup", "keypress"]) search.addEventListener(name, (event) => event.stopPropagation());
  const reset = segment("Reset", "Put every knob back as the preset has it", () => {
    turned = {};
    keep();
    rack.refresh();
    again();
  }, EXT_NAME);
  const spread = segment("⤢", "Open the knobs in a window of their own", () => (apart ? together() : separate()), EXT_NAME);
  spread.style.flex = "0 0 30px";
  const bar = el("div", "display:flex;flex-wrap:wrap;align-items:center;gap:6px;flex:0 0 auto;min-width:0");
  const tools = segmentGroup([reset, spread], 0);
  tools.style.flex = "0 0 auto";
  const presets = segmentGroup([back, presetName, on]);
  presets.style.flex = "3 1 190px";
  bar.append(presets, search, tools);
  const note = el("div", `display:none;flex:0 0 auto;padding:3px 6px;border-radius:4px;font:11.5px/1.4 ${SANS};cursor:pointer;`
    + `color:${LOOK.warning};background:color-mix(in srgb, ${LOOK.warning} 12%, transparent)`);
  note.addEventListener("click", () => open());
  whole.append(bar, note, rack.element, browser.element);

  /** Keep the wheel for a list that scrolls, while it is drawn on the graph. */
  function holdWheels(hold) {
    wheels.forEach((release) => release());
    wheels = hold ? [rack.scroller, ...browser.scrollers].map((list) => captureWheel(list, (event) => {
      const before = list.scrollTop;
      list.scrollTop += wheelPixels(event, list).y;
      return list.scrollTop !== before;
    })) : [];
  }
  holdWheels(true);

  const keep = () => {
    writeWidget(node, "knobs", Object.keys(turned).length ? JSON.stringify(turned) : "");
    count();
  };

  const count = () => {
    const many = Object.keys(turned).length;
    reset.style.opacity = many ? "1" : "0.45";
    presetText.textContent = parted(textOf(node, "preset"))[1] || STARTS;
    presetName.title = textOf(node, "preset") || "The plugin's own sounds";
    search.placeholder = !info ? "" : browsing ? `Find one of ${info.presets.length.toLocaleString()} presets` : `Find one of ${info.knobs.length.toLocaleString()} knobs`;
  };

  const say = (words, tone, ...more) => {
    if (apart) {
      note.textContent = words;
      note.style.display = words ? "block" : "none";
      return;
    }
    opener.replaceChildren(el("div", `white-space:pre-wrap;font:12px/1.4 ${SANS};color:${themeVar(tone)};max-width:420px`, words), ...more);
    opener.style.display = "flex";
    whole.style.display = "none";
  };

  const tool = (label, onPress) => {
    const press = button(label, onPress, { kind: "go", logName: EXT_NAME });
    press.style.cssText += `;${SMALL};padding:4px 12px`;
    return press;
  };

  const layOut = () => {
    if (!info) return;
    opener.style.display = apart ? "flex" : "none";
    whole.style.display = "flex";
    rack.element.style.display = browsing ? "none" : "flex";
    browser.element.style.display = browsing ? "flex" : "none";
    setSegment(presetName, browsing);
    count();
  };

  function browse(show) {
    browsing = show;
    search.value = "";
    rack.search("");
    layOut();
    if (show) browser.show(info.presets, textOf(node, "preset"), "");
  }

  function choose(preset) {
    turned = {};
    keep();
    writeWidget(node, "preset", preset);
    if (browsing) browser.show(info?.presets ?? [], preset, search.value.trim());
    count();
    open();
  }

  function walk(step) {
    const every = ["", ...(info?.presets ?? [])];
    choose(every[(Math.max(0, every.indexOf(textOf(node, "preset"))) + step + every.length) % every.length]);
  }

  /** Ask for the knobs again once the choices rest. */
  function again() {
    clearTimeout(rest);
    rest = setTimeout(() => open(), REST);
  }

  async function open() {
    clearTimeout(rest);
    const ticket = ++asked;
    const plugin = textOf(node, "plugin");
    if (!plugin || plugin.startsWith("no audio plugins")) {
      info = null;
      say("No plugin is installed where they are looked for. docs/AUDIO_PLUGINS.md lists the folders.", "fgMuted");
      return;
    }
    if (!info) say(`Opening ${plugin}…`, "fgMuted");
    rack.element.style.opacity = "0.7";
    try {
      const answer = await ask(node, { op: "open" }, OPEN_WITHIN);
      if (ticket !== asked) return;
      info = answer;
      note.style.display = "none";
      rack.show(info);
      layOut();
      apart?.setTitle(info.name);
    } catch (error) {
      if (ticket !== asked) return;
      const words = timedOut(error) ? `${plugin} did not open in time.` : String(error.message ?? error);
      if (info) {
        note.textContent = `${words}. Press here to ask again.`.replace("..", ".");
        note.style.display = "block";
      } else say(words, "error", tool("Try again", () => open()));
    } finally {
      if (ticket === asked) rack.element.style.opacity = "1";
    }
  }

  /** Move the panel into a window of its own, and back once that is closed. */
  function separate() {
    apart = createFloatingWindow({
      title: info?.name ?? "",
      badge: `${node.title ?? ""} #${node.id}`,
      width: 1080,
      height: 680,
      minWidth: 420,
      minHeight: 280,
      storageKey: WINDOW_KEY,
      logName: EXT_NAME,
      onClose: () => together(),
    });
    holdWheels(false);
    apart.body.style.cssText += `;display:flex;flex-direction:column;padding:10px;box-sizing:border-box;overflow:hidden;background:${LOOK.body}`;
    apart.body.append(whole);
    opener.replaceChildren(el("div", `font:12px ${SANS};color:${LOOK.muted}`, "The knobs are in a window of their own"), tool("Bring them back", () => together()));
    layOut();
    setSegment(spread, true);
    rack.large(true);
    apart.open();
  }

  function together() {
    const was = apart;
    apart = null;
    was?.dispose();
    element.append(whole);
    setSegment(spread, false);
    holdWheels(true);
    rack.large(false);
    if (info) layOut();
    else start();
  }

  const start = () => {
    if (info) return;
    const many = Object.keys(turned).length;
    say(many ? `${many} ${many === 1 ? "knob is" : "knobs are"} turned` : "", "fgMuted", tool("Show the plugin's knobs", () => open()));
  };

  chainWidgetCallback(node, "plugin", () => {
    turned = {};
    keep();
    writeWidget(node, "preset", "");
    info = null;
    browsing = false;
    rack.show(null);
    open();
  }, EXT_NAME);
  chainWidgetCallback(node, "preset", () => {
    count();
    if (info) again();
  }, EXT_NAME);

  const settle = () => {
    turned = turnedOn(node);
    const kept = widgetOf(node, "knobs");
    if (kept) setWidgetHidden(kept, !isWidgetWired(kept, node));
    count();
    if (info) {
      rack.refresh();
      again();
    } else start();
  };
  const configured = node.onConfigure;
  node.onConfigure = function (...args) {
    const answer = configured?.apply(this, args);
    queueMicrotask(settle);
    return answer;
  };
  queueMicrotask(settle);

  return {
    element,
    update: () => {
      if (note.style.display === "block") open();
    },
    dispose: () => {
      asked += 1;
      clearTimeout(rest);
      holdWheels(false);
      apart?.dispose();
      rack.dispose();
    },
  };
}

/** What played, and by whom. */
function figures(report) {
  const plugin = report?.plugin;
  if (!plugin?.name) return undefined;
  const moving = plugin.moving ? `, ${plugin.moving} moving` : "";
  const late = plugin.latency ? `, ${plugin.latency} samples of delay taken out` : "";
  const lowered = plugin.lowered_db ? `, turned down ${Math.abs(plugin.lowered_db).toFixed(1)} dB to fit` : "";
  return `${plugin.name} by ${plugin.vendor}: ${plugin.turned} turned${moving}${late}${lowered}`;
}

registerExtension({
  name: EXT_NAME,
  beforeRegisterNodeDef(nodeType, nodeData) {
    const family = NODES[nodeData?.name];
    if (!family) return;
    const proto = nodeType.prototype;
    if (proto.__was_audio_plugin_wrapped) return;
    proto.__was_audio_plugin_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        const node = this;
        mountAudioPanel(node, { ...family, height: 430, openWidth: 420, figures, extra: () => knobSection(node) });
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the plugin panel:`, error);
      }
      return result;
    };
  },
});
