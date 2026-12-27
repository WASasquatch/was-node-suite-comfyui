/**
 * The live view on every procedural block: what it makes, as it stands, with no run.
 *
 * A block with several outputs has a tab for each. Procedural Render carries play and a time bar,
 * which move every view together.
 */

import { CARD_LOOK, cardChip } from "./interface/card.mjs";
import { appendInterfaceWidget } from "./interface/widget.mjs";
import { clockNow, follow, onClock, play, refresh, seek, setDraft } from "./interface/procedural_live.mjs";
import { growSockets } from "./interface/grow_sockets.mjs";
import { layOut } from "./interface/procedural_script.mjs";
import { registerExtension } from "./interface/loader.mjs";
import { surfaceRatio, watchSurfaceRatio } from "./interface/resolution.mjs";
import { settingOn } from "./interface/settings.mjs";

const EXT_NAME = "WASNodeSuite.Procedural";
const RENDER_ID = "WASProceduralRender";
const FORMULA_ID = "WASProceduralFormula";
const SCRIPT_ID = "WASProceduralScript";
const FORMULA_LETTERS = [..."abcdefgh"];
const SETTING_ID = "WAS.Procedural.ShowView";
const UI_WIDGET_NAME = "was_procedural_view_ui";
const UI_WIDGET_TYPE = "was_procedural_view";

// Where the chosen output is kept on the node, so it returns with the workflow.
const SLOT_PROPERTY = "was_procedural_output";

// Marks frames that are ready, and work going on.
const READY_COLOUR = "#3ddc97";

// Panel heights and opening width, in node units.
const HEIGHT = 178;
const RENDER_HEIGHT = 330;
const WIDTH = 270;

const NODES = [
  "WASProcedural3DPoints",
  "WASProcedural3DView",
  "WASProceduralAttribute",
  "WASProceduralBeat",
  "WASProceduralBlur",
  "WASProceduralCamera",
  "WASProceduralColorRamp",
  "WASProceduralCombineColor",
  "WASProceduralCombineSolids",
  "WASProceduralConnectPoints",
  "WASProceduralContours",
  "WASProceduralCue",
  "WASProceduralDirection",
  "WASProceduralDirector",
  "WASProceduralDrawPoints",
  "WASProceduralDrawShapes",
  "WASProceduralFluid",
  "WASProceduralFormula",
  "WASProceduralGLSL",
  "WASProceduralGLSLSolid",
  "WASProceduralLoopEnd",
  "WASProceduralLoopStart",
  "WASProceduralLoudness",
  "WASProceduralMaterial",
  "WASProceduralMath",
  "WASProceduralMeasure",
  "WASProceduralMix",
  "WASProceduralMixer",
  "WASProceduralMotion",
  "WASProceduralMovePoints",
  "WASProceduralNeighbours",
  "WASProceduralNoise",
  "WASProceduralPath",
  "WASProceduralPattern",
  "WASProceduralPicture",
  "WASProceduralPointsOnShapes",
  "WASProceduralPosition",
  "WASProceduralRelight",
  "WASProceduralRemap",
  "WASProceduralRender",
  "WASProceduralRepeat",
  "WASProceduralScatterPoints",
  "WASProceduralScript",
  "WASProceduralSetAttribute",
  "WASProceduralShape",
  "WASProceduralShapeField",
  "WASProceduralSlope",
  "WASProceduralSolid",
  "WASProceduralSpectrum",
  "WASProceduralSplit",
  "WASProceduralStreaks",
  "WASProceduralText",
  "WASProceduralTime",
  "WASProceduralTransform",
  "WASProceduralVolume",
  "WASProceduralWarp",
  "WASProceduralWrap",
];

/**
 * A pill button.
 *
 * @param {string} text - Its words.
 * @param {() => void} onPress - Called when it is pressed.
 * @returns {HTMLButtonElement} The button.
 */
function pill(text, onPress) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = text;
  button.style.cssText = "flex:0 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"
    + "border:0;border-radius:999px;padding:1px 7px;cursor:pointer;font:600 10px/1.5 system-ui,sans-serif;"
    + `background:transparent;color:${CARD_LOOK.muted}`;
  button.addEventListener("click", onPress);
  return button;
}

/**
 * The tabs choosing which output a view shows.
 *
 * @param {object} node - The node.
 * @param {() => void} onChange - Called when another is chosen.
 * @returns {{element: HTMLElement, slot: () => number}|null} The tabs, or null where the first output is the only one drawn.
 */
function outputTabs(node, onChange) {
  const shown = (node.outputs ?? [])
    .map((output, index) => ({ index, type: output?.type, name: String(output?.label || output?.localized_name || output?.name || "") }))
    .filter((output) => !["WAS_PROCEDURAL_LOOP", "WAS_PROCEDURAL_CAMERA", "STRING"].includes(output.type));
  if (!shown.length || (shown.length < 2 && shown[0].index === 0)) return null;
  const element = document.createElement("div");
  element.style.cssText = "display:flex;gap:2px;flex:none;min-width:0;padding:2px;border-radius:999px;"
    + `background:${CARD_LOOK.inset}`;
  const slot = () => {
    const kept = Number(node.properties?.[SLOT_PROPERTY]);
    return shown.some((output) => output.index === kept) ? kept : shown[0].index;
  };
  const buttons = shown.map(({ name, index }) => pill(name, () => {
    node.properties ??= {};
    node.properties[SLOT_PROPERTY] = index;
    paint();
    onChange();
  }));
  const paint = () => buttons.forEach((button, order) => {
    const on = shown[order].index === slot();
    button.style.background = on ? CARD_LOOK.edge : "transparent";
    button.style.color = on ? CARD_LOOK.title : CARD_LOOK.muted;
    button.setAttribute("aria-pressed", String(on));
  });
  element.append(...buttons);
  paint();
  return { element, slot, paint };
}

/**
 * Play, the time bar and draft.
 *
 * @param {object} view - The view it plays.
 * @returns {{element: HTMLElement, dispose: () => void}} The bar.
 */
function transport(view) {
  const element = document.createElement("div");
  element.style.cssText = "display:flex;align-items:center;gap:7px;flex:none;min-width:0";
  const button = pill("Play", () => play(!clockNow().playing));
  button.style.flex = "none";
  button.style.background = CARD_LOOK.edge;
  button.style.color = CARD_LOOK.title;
  const bar = document.createElement("input");
  bar.type = "range";
  bar.min = "0";
  bar.step = "1";
  bar.setAttribute("aria-label", "Time");
  bar.style.cssText = "flex:1 1 auto;min-width:0;height:14px;margin:0;cursor:pointer";
  bar.addEventListener("input", () => {
    play(false);
    seek(Number(bar.value));
  });
  // The graph would otherwise take the drag as moving the node.
  bar.addEventListener("pointerdown", (event) => event.stopPropagation());
  const label = document.createElement("span");
  label.style.cssText = `flex:none;font:10px/1.4 ui-monospace,monospace;color:${CARD_LOOK.muted}`;
  const draft = pill("Draft", () => setDraft(!clockNow().draft));
  draft.style.flex = "none";
  draft.title = "Smaller, rougher and faster";
  // Frames that are ready are marked along the time bar.
  const lane = document.createElement("div");
  lane.style.cssText = "position:relative;flex:1 1 auto;min-width:0;display:flex;align-items:center";
  const ready = document.createElement("canvas");
  ready.height = 1;
  ready.style.cssText = "position:absolute;left:0;right:0;bottom:-2px;width:100%;height:2px;pointer-events:none;border-radius:1px";
  lane.append(bar, ready);
  element.append(button, lane, label, draft);
  const paint = () => {
    const { frame, frames, fps, playing, draft: rough, state } = clockNow();
    draft.style.background = rough ? CARD_LOOK.edge : "transparent";
    draft.style.color = rough ? CARD_LOOK.title : CARD_LOOK.muted;
    draft.setAttribute("aria-pressed", String(rough));
    if (ready.width !== frames) ready.width = frames;
    const pen = ready.getContext("2d");
    pen.clearRect(0, 0, frames, 1);
    pen.fillStyle = READY_COLOUR;
    for (const at of view.ready.keys()) pen.fillRect(at, 0, 1, 1);
    view.state(playing ? state : "");
    element.style.display = frames > 1 ? "flex" : "none";
    button.textContent = playing ? "Stop" : "Play";
    bar.max = String(Math.max(0, frames - 1));
    bar.value = String(frame);
    label.textContent = `${(frame / fps).toFixed(2)}s`;
  };
  const stop = onClock(paint);
  paint();
  return { element, dispose: stop };
}

/**
 * The button that sets a script out as nodes.
 *
 * @param {object} node - The Procedural Script.
 * @param {HTMLElement} said - Where what came of it is written.
 * @returns {HTMLButtonElement} The button.
 */
function layOutButton(node, said) {
  const button = pill("Lay out as nodes", async () => {
    button.disabled = true;
    try {
      said.textContent = `${await layOut(node)} nodes added`;
    } catch (error) {
      said.textContent = String(error?.message ?? error);
      said.title = said.textContent;
    } finally {
      button.disabled = false;
    }
  });
  button.style.flex = "none";
  button.style.background = CARD_LOOK.edge;
  button.style.color = CARD_LOOK.title;
  button.title = "Adds its blocks, wired up";
  return button;
}

/**
 * Build one block's view.
 *
 * @param {object} node - The node.
 * @param {boolean} render - Whether it is Procedural Render.
 * @returns {object} The panel, for `appendInterfaceWidget`, with `dispose`.
 */
function createView(node, render) {
  const element = document.createElement("div");
  element.className = "was-procedural-view";
  element.style.cssText = "display:flex;flex-direction:column;gap:5px;width:100%;height:100%;padding:6px";

  const well = document.createElement("div");
  well.style.cssText = "position:relative;flex:1 1 auto;min-height:0;border-radius:6px;overflow:hidden;"
    + `background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well}`;
  const picture = document.createElement("img");
  picture.alt = "";
  picture.draggable = false;
  picture.style.cssText = "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:none";
  const words = document.createElement("div");
  words.style.cssText = "position:absolute;inset:0;display:flex;align-items:center;justify-content:center;"
    + `text-align:center;padding:8px;font:11px/1.4 system-ui,sans-serif;color:${CARD_LOOK.muted}`;
  words.textContent = "Drawing";
  // A bar runs along the top while a picture is being made, with a word on why once it takes a while.
  const sweep = document.createElement("div");
  sweep.style.cssText = "position:absolute;left:0;top:0;height:2px;width:30%;border-radius:1px;display:none;"
    + `background:${READY_COLOUR}`;
  const badge = document.createElement("div");
  badge.style.cssText = "position:absolute;top:6px;right:6px;padding:1px 7px;border-radius:999px;display:none;"
    + "font:600 10px/1.6 system-ui,sans-serif;background:rgba(0,0,0,.62);color:#fff;pointer-events:none";
  well.append(picture, words, sweep, badge);
  let sweeping = null;

  const foot = document.createElement("div");
  foot.style.cssText = "display:flex;align-items:center;gap:6px;flex:none;min-width:0;overflow:hidden";
  const kind = cardChip("", "accent");
  kind.style.display = "none";
  const spread = document.createElement("span");
  spread.style.cssText = "flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"
    + `font:10px/1.4 ui-monospace,monospace;color:${CARD_LOOK.muted}`;

  let address = "";
  const view = {
    node,
    element,
    isRender: render,
    known: "",
    ready: new Map(),
    slot: () => tabs?.slot() ?? 0,
    // Sharp at the size it is seen at, within what a view may ask for.
    rows: () => {
      const wanted = well.clientHeight * Math.min(2, surfaceRatio(well));
      return Math.max(108, Math.min(render ? 540 : 270, Math.ceil(wanted / 54) * 54));
    },
    show(blob, name, range) {
      const next = URL.createObjectURL(blob);
      const last = address;
      view.paint(next, name, range);
      if (last) URL.revokeObjectURL(last);
    },
    busy(text) {
      const on = Boolean(text);
      sweep.style.display = on ? "" : "none";
      if (on && !sweeping) {
        sweeping = sweep.animate([{ left: "-30%" }, { left: "100%" }], { duration: 900, iterations: Infinity });
      } else if (!on && sweeping) {
        sweeping.cancel();
        sweeping = null;
      }
      view.state(text);
    },
    state(text) {
      badge.textContent = text;
      badge.style.display = text ? "" : "none";
    },
    paint(next, name, range) {
      picture.src = next;
      address = next;
      kind.textContent = name;
      kind.style.display = name ? "" : "none";
      spread.textContent = range;
      tabs?.paint();
      view.settle();
    },
    settle() {
      if (!address) return;
      picture.style.display = "";
      picture.style.opacity = "1";
      words.style.display = "none";
    },
    say(text, keep = false) {
      // A pause leaves the last picture up, dimmed.
      if (keep && address) {
        picture.style.opacity = "0.45";
      } else {
        picture.style.display = "none";
        view.known = "";
      }
      words.textContent = text;
      words.style.display = "flex";
    },
  };

  const tabs = outputTabs(node, () => {
    view.known = "";
  });
  foot.append(kind, spread);
  if (node.comfyClass === SCRIPT_ID || node.type === SCRIPT_ID) foot.append(layOutButton(node, spread));
  if (tabs) element.append(tabs.element);
  element.append(well);
  const time = render ? transport(view) : null;
  if (time) element.append(time.element);
  element.append(foot);

  let stop = null;
  let unwatch = null;
  return {
    element,
    height: render ? RENDER_HEIGHT : HEIGHT + (tabs ? 22 : 0),
    minWidth: WIDTH,
    start() {
      tabs?.paint();
      stop ??= follow(view);
      // Zooming in asks for a sharper picture.
      unwatch ??= watchSurfaceRatio(well, () => refresh());
    },
    dispose() {
      stop?.();
      stop = null;
      unwatch?.();
      unwatch = null;
      if (address && !render) URL.revokeObjectURL(address);
      view.busy("");
      address = "";
      picture.removeAttribute("src");
      view.known = "";
    },
    end() {
      time?.dispose();
    },
  };
}

registerExtension({
  name: EXT_NAME,
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODES.includes(nodeData?.name)) return;
    const proto = nodeType.prototype;
    if (proto.__was_procedural_wrapped) return;
    proto.__was_procedural_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        if (nodeData.name === FORMULA_ID) growSockets(this, FORMULA_LETTERS);
        if (!settingOn(SETTING_ID, true, EXT_NAME)) return result;
        const panel = createView(this, nodeData.name === RENDER_ID);
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });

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
        console.error(`[${EXT_NAME}] Failed to build the live view:`, error);
      }
      return result;
    };
  },
});
