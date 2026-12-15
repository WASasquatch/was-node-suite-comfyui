/**
 * The window chart drawn on MiniMax H3 Context Window Prompts and MiniMax H3 Context Windows: the
 * prompts or sampled spans along the clip, and each context window under them.
 */

import { CARD_LOOK } from "./interface/card.mjs";
import { appendInterfaceWidget, chainWidgetCallback } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.H3ContextWindows";
const NODE_IDS = new Set(["WASMiniMaxH3ContextWindowPrompts", "WASMiniMaxH3ContextWindows"]);

// The key a run hands its plan over under, and the node property it is kept in.
const PLAN_KEY = "was_h3_windows";

const UI_WIDGET_NAME = "was_h3_context_windows_ui";
const UI_WIDGET_TYPE = "was_h3_context_windows";

// Height of the panel in node units, and the narrowest the chart stays readable in.
const PANEL_HEIGHT = 190;
const PANEL_MIN_WIDTH = 320;

// Heights of the prompt band and of one window's bar, and the rows windows are staggered over.
const BAND_HEIGHT = 22;
const BAR_HEIGHT = 12;
const STAGGER = 3;

const FPS = 24;

// What each preset sets, in the order of PRESET_WIDGETS. Matches the node's own table.
const CUSTOM = "custom";
const PRESET_WIDGETS = ["context_length", "context_overlap", "fuse_method", "chain_until"];
// When each setting acts, read from the node's current values; a setting with nothing to act on is greyed.
const chained = (value) => Number(value("chain_until") ?? 0) < 1;
const anchored = (value) => chained(value) && (value("anchor_frame") === true || value("back_anchor") === true);
const weighed = (value) => anchored(value) && Number(value("anchor_attention") ?? 1) > 1;
const APPLIES = {
  fuse_method: (value) => Number(value("chain_until") ?? 0) > 0,
  moving_joins: (value) => Number(value("chain_until") ?? 0) > 0,
  anchor_frame: chained,
  back_anchor: chained,
  voice_anchor: chained,
  finished_handoff: chained,
  tone_hold: chained,
  clip_in_ram: chained,
  carry_noise: chained,
  sound_first: chained,
  resume: chained,
  carry_spread: (value) => chained(value) && Number(value("carry_noise") ?? 0) > 0,
  anchor_frame_step: (value) => chained(value) && value("anchor_frame") === true,
  back_anchor_step: (value) => chained(value) && value("back_anchor") === true,
  anchor_attention: anchored,
  anchor_attention_from: weighed,
  anchor_attention_blocks: weighed,
};
// The settings the rules read, so a change to any of them greys the rest again.
const DRIVERS = ["chain_until", "anchor_frame", "back_anchor", "anchor_attention", "carry_noise"];
const PRESETS = {
  "long take": [192, 22, "handover", 0],
};

// One colour a prompt, cycled.
const COLOURS = ["#e0795a", "#5aa6e0", "#b07be0", "#e0b45a", "#5ac79a", "#e05a9c", "#8bc34a", "#7986cb"];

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
 * A frame as minutes and seconds.
 *
 * @param {number} frame - The frame, at 24 fps.
 * @returns {string} The time, as `1:07.5`.
 */
function clock(frame) {
  const seconds = frame / FPS;
  return `${Math.floor(seconds / 60)}:${(seconds % 60).toFixed(1).padStart(4, "0")}`;
}

/**
 * A plan a run handed over, if it is one the chart can draw.
 *
 * @param {unknown} value - What arrived.
 * @returns {{frames: number, windows: number[][], prompts: number[][], unused: number[], noun: string}|null} The layout.
 */
function readPlan(value) {
  const frames = Number(value?.frames);
  if (!(frames > 0) || !Array.isArray(value?.windows) || !Array.isArray(value?.prompts)) return null;
  const triple = (row) => Array.isArray(row) && row.every((each) => Number.isFinite(Number(each)));
  return {
    frames,
    windows: value.windows.filter(triple).map((row) => row.map(Number)),
    prompts: value.prompts.filter(triple).map((row) => row.map(Number)),
    unused: Array.isArray(value.unused) ? value.unused.map(Number) : [],
    noun: typeof value.noun === "string" && value.noun ? value.noun : "",
  };
}

/**
 * The chart panel for one node.
 *
 * @param {object} node - The node.
 * @returns {{element: HTMLElement, height: number, minWidth: number, show: (plan: object|null) => void}} The panel.
 */
function createPanel(node) {
  const root = el("div", "display:flex;flex-direction:column;gap:6px;width:100%;height:100%;box-sizing:border-box;"
    + "padding:8px;font:12px/1.4 system-ui,sans-serif;min-width:0;min-height:0;overflow:hidden");
  const summary = el("div", `flex:0 0 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;`
    + `font-weight:600;color:${CARD_LOOK.text}`);
  const chart = el("div", "flex:1 1 auto;min-height:0;display:flex;flex-direction:column;gap:4px;min-width:0;overflow-y:auto");
  const note = el("div", `flex:0 0 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:${CARD_LOOK.muted}`);
  root.append(summary, chart, note);

  const show = (plan) => {
    chart.replaceChildren();
    if (!plan) {
      summary.textContent = "";
      note.textContent = "";
      chart.append(el("div", `margin:auto;color:${CARD_LOOK.muted}`, "Run the node to lay out the windows"));
      return;
    }
    const share = (frame) => `${(frame / plan.frames) * 100}%`;
    // A plan with a noun of its own draws spans of the clip, not prompts, all in one colour.
    const noun = plan.noun || "prompt";
    const tint = (index) => COLOURS[plan.noun ? 0 : index % COLOURS.length];
    const named = noun.charAt(0).toUpperCase() + noun.slice(1);
    summary.textContent = `${plan.windows.length} window${plan.windows.length === 1 ? "" : "s"} · `
      + `${plan.prompts.length} ${noun}${plan.prompts.length === 1 ? "" : "s"} · ${plan.frames} frames · ${clock(plan.frames)}`;
    note.textContent = plan.unused.length ? `Prompt ${plan.unused.join(", ")} has no window` : "";
    note.style.color = plan.unused.length ? "#e0795a" : CARD_LOOK.muted;

    const band = el("div", `position:relative;flex:0 0 ${BAND_HEIGHT}px;border-radius:5px;overflow:hidden;`
      + `background:${CARD_LOOK.inset};box-shadow:${CARD_LOOK.well}`);
    plan.prompts.forEach(([start, end], index) => {
      const used = !plan.unused.includes(index + 1);
      const part = el("div", `position:absolute;top:0;bottom:0;left:${share(start)};width:${share(end - start)};`
        + `box-sizing:border-box;border-right:1px solid ${CARD_LOOK.surface};display:flex;align-items:center;`
        + `justify-content:center;overflow:hidden;font:600 11px system-ui,sans-serif;color:#111;`
        + `background:${tint(index)};opacity:${used ? 1 : 0.35}`, String(index + 1));
      part.title = `${named} ${index + 1}: ${clock(start)} to ${clock(end)}, frames ${start} to ${end - 1}`
        + `${used ? "" : "\nNo window is centred on it"}`;
      band.append(part);
    });

    const rows = Math.min(STAGGER, plan.windows.length);
    const lanes = el("div", `position:relative;flex:0 0 ${rows * (BAR_HEIGHT + 3)}px`);
    plan.windows.forEach(([start, end, row, second = -1, mix = 0, cut = 0], index) => {
      const bar = el("div", `position:absolute;left:${share(start)};width:${share(end - start)};`
        + `top:${(index % rows) * (BAR_HEIGHT + 3)}px;height:${BAR_HEIGHT}px;box-sizing:border-box;border-radius:4px;`
        + `border:1px solid ${COLOURS[row % COLOURS.length]}`);
      const tone = `color-mix(in srgb, ${COLOURS[row % COLOURS.length]} 70%, transparent)`;
      const blended = second >= 0 && mix > 0;
      // A blended window fades from its own prompt's colour into the second's, on the side that prompt plays.
      const after = blended && (plan.prompts[second]?.[0] ?? 0) >= (plan.prompts[row]?.[0] ?? 0);
      bar.style.background = blended
        ? `linear-gradient(${after ? "90deg" : "270deg"}, ${tone} ${Math.round((1 - mix) * 100)}%, `
          + `color-mix(in srgb, ${COLOURS[second % COLOURS.length]} 70%, transparent))`
        : tone;
      bar.title = `Window ${index + 1}: ${clock(start)} to ${clock(end)}, frames ${start} to ${end - 1}`
        + `${plan.noun ? "" : `\nTakes prompt ${row + 1}`}`
        + `${blended ? `, blended ${Math.round(mix * 100)}% toward prompt ${second + 1}` : ""}`
        + `${cut > 0 ? `\nCuts to its scene at ${clock(start + cut)}` : ""}`;
      if (cut > 0 && end > start) {
        // Where the window's prompt cuts from the scene before to its own.
        bar.append(el("div", `position:absolute;top:-2px;bottom:-2px;left:${(cut / (end - start)) * 100}%;width:2px;`
          + `background:${CARD_LOOK.text}`));
      }
      lanes.append(bar);
    });

    const ruler = el("div", `flex:0 0 auto;display:flex;justify-content:space-between;font:11px system-ui,sans-serif;color:${CARD_LOOK.muted}`);
    ruler.append(el("span", "", "0:00.0"), el("span", "", clock(plan.frames / 2)), el("span", "", clock(plan.frames)));
    chart.append(band, lanes, ruler);
  };

  show(readPlan(node.properties?.[PLAN_KEY]));
  return { element: root, height: PANEL_HEIGHT, minWidth: PANEL_MIN_WIDTH, show };
}

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODE_IDS.has(nodeData?.name)) return;
    const proto = nodeType.prototype;
    if (proto.__was_h3_context_windows_wrapped) return;
    proto.__was_h3_context_windows_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        const panel = createPanel(this);
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });
        this.__was_h3_context_windows = panel;

        // A preset writes the settings it stands for, and typing over one goes back to custom.
        const widget = (name) => (this.widgets ?? []).find((each) => each?.name === name);
        let writing = false;
        chainWidgetCallback(this, "preset", () => {
          const values = PRESETS[widget("preset")?.value];
          if (!values) return;
          writing = true;
          try {
            PRESET_WIDGETS.forEach((name, index) => {
              const target = widget(name);
              if (target && target.value !== values[index]) {
                target.value = values[index];
                target.callback?.(values[index]);
              }
            });
          } finally {
            writing = false;
          }
          this.setDirtyCanvas?.(true, true);
        }, EXT_NAME);
        for (const name of PRESET_WIDGETS) {
          chainWidgetCallback(this, name, () => {
            const preset = widget("preset");
            if (writing || !preset || preset.value === CUSTOM) return;
            const values = PRESETS[preset.value];
            if (values && PRESET_WIDGETS.every((each, index) => widget(each)?.value === values[index])) return;
            preset.value = CUSTOM;
            this.setDirtyCanvas?.(true, true);
          }, EXT_NAME);
        }

        // A setting with nothing to act on under the others is greyed out.
        const dim = () => {
          const value = (name) => widget(name)?.value;
          for (const [name, applies] of Object.entries(APPLIES)) {
            const target = widget(name);
            if (target) target.disabled = !applies(value);
          }
          this.setDirtyCanvas?.(true, true);
        };
        for (const name of DRIVERS) chainWidgetCallback(this, name, dim, EXT_NAME);
        dim();

        const originalOnConfigure = this.onConfigure;
        this.onConfigure = function (...args) {
          const configured = originalOnConfigure?.apply(this, args);
          panel.show(readPlan(this.properties?.[PLAN_KEY]));
          dim();
          return configured;
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the window chart:`, error);
      }
      return result;
    };

    const originalOnExecuted = proto.onExecuted;
    proto.onExecuted = function (message) {
      const result = originalOnExecuted?.apply(this, arguments);
      try {
        const plan = readPlan(message?.[PLAN_KEY]?.[0]);
        if (plan) {
          this.properties = this.properties ?? {};
          this.properties[PLAN_KEY] = plan;
          this.__was_h3_context_windows?.show(plan);
        }
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to draw the windows a run laid out:`, error);
      }
      return result;
    };
  },
});
