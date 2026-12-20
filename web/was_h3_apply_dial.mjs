/**
 * The block strengths strip and the manual envelope editor for H3 Apply Dial.
 *
 * Painting the bars writes `blocks` as `blocks.0-24=1;blocks.25-49=0`; the envelope editor writes
 * `envelope_curve` on 0 to 255 and is drawn while `envelope` is `manual`.
 */

import { app } from "../../scripts/app.js";
import {
  BLOCK_PRESETS,
  blockKey,
  createBlockBars,
  formatBlockText,
  parseBlockText,
  presetWeights,
  roundWeight,
} from "./interface/block_weights.mjs";
import { CARD_LOOK } from "./interface/card.mjs";
import { mountCurveEditor } from "./interface/curve_editor.mjs";
import { registerExtension } from "./interface/loader.mjs";
import { withGraphChange } from "./interface/region.mjs";
import { setWidgetHidden } from "./interface/visibility.mjs";
import { appendInterfaceWidget } from "./interface/widget.mjs";
import { SANS, button, el } from "./interface/window_kit.mjs";

const EXT_NAME = "WASNodeSuite.H3ApplyDialUI";
const LOG_NAME = "WASNodeSuite.H3ApplyDial";
const NODE_NAME = "WASH3ApplyDial";
const SETTING_ID = "WAS.H3ApplyDial.ShowInterface";

const BLOCKS_WIDGET = "blocks";
const CURVE_WIDGET = "envelope_curve";
const ENVELOPE_WIDGET = "envelope";
const CURVE_UI_WIDGET = "was_curves_ui";

// MiniMax H3's transformer blocks, one bar each.
const GROUP = "blocks";
const BLOCK_COUNT = 50;
const INDICES = Array.from({ length: BLOCK_COUNT }, (_, index) => index);
const GROUPS = [{ group: GROUP, indices: INDICES }];

// A curve flat at full strength, which the envelope editor writes as empty text.
const FULL = [[0, 255], [255, 255]];

// The strip's height in node units. It keeps it; the node's run picture below takes any room the node
// is dragged to.
const STRIP_HEIGHT = 178;
const STRIP_MAX_HEIGHT = STRIP_HEIGHT;

// Presets offered above the bars, each a weight by block position.
const PRESETS = [
  { id: "all", label: "All", hint: "Every block at 1, the plain dial", weight: () => 1 },
  { id: "first_half", label: "First half", hint: "Blocks 0 to 24 at 1, the rest off", weight: (i, n) => (i < n / 2 ? 1 : 0) },
  { id: "second_half", label: "Second half", hint: "Blocks 25 to 49 at 1, the rest off", weight: (i, n) => (i >= n / 2 ? 1 : 0) },
  { id: "mid_band", label: "26-37", hint: "Blocks 26 to 37 at 1, the rest off", weight: (i) => (i >= 26 && i <= 37 ? 1 : 0) },
  ...BLOCK_PRESETS.filter((preset) => ["ramp_up", "ramp_down"].includes(preset.id)),
];

/**
 * Read whether the interface is drawn at all.
 *
 * @returns {boolean} True while the setting is on or cannot be read.
 */
function interfaceEnabled() {
  try {
    const value = app?.extensionManager?.setting?.get?.(SETTING_ID);
    if (typeof value === "boolean") return value;
  } catch (error) {
    console.error(`[${EXT_NAME}] Failed to read ${SETTING_ID}:`, error);
  }
  return true;
}

/**
 * Find one of a node's widgets by name.
 *
 * @param {object} node - The node.
 * @param {string} name - The widget's name.
 * @returns {object|undefined} The widget.
 */
function findWidget(node, name) {
  return node.widgets?.find((widget) => widget.name === name);
}

/**
 * Chain a callback onto a widget, after whatever it already runs.
 *
 * @param {object} widget - The widget.
 * @param {Function} after - Called with the new value.
 * @returns {void}
 */
function chainCallback(widget, after) {
  if (!widget) return;
  const original = widget.callback;
  widget.callback = function (...args) {
    const result = original?.apply(this, args);
    try {
      after(args[0]);
    } catch (error) {
      console.error(`[${LOG_NAME}] Failed to follow ${widget.name}:`, error);
    }
    return result;
  };
}

/**
 * Build the block strengths strip for one node.
 *
 * @param {object} node - The node.
 * @returns {{element: HTMLElement, height: number, maxHeight: number, sync: () => void,
 *   dispose: () => void}} The panel.
 */
function createBlockStrip(node) {
  const element = el("div", "display:flex;flex-direction:column;gap:6px;height:100%;min-height:0;padding:8px");
  const head = el("div", "flex:none;display:flex;align-items:center;gap:8px;min-width:0");
  const title = el("span", `flex:none;font:600 12px ${SANS};color:${CARD_LOOK.title}`, "Block strengths");
  const readout = el("span", `flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;`
    + `font:12px ${SANS};font-variant-numeric:tabular-nums;color:${CARD_LOOK.muted}`);
  head.append(title, readout);
  const presets = el("div", "flex:none;display:flex;flex-wrap:wrap;gap:3px;min-width:0");
  for (const preset of PRESETS) {
    const chip = button(preset.label, () => applyPreset(preset), { hint: preset.hint, kind: "tool", logName: LOG_NAME });
    // Presets sit in one or two short rows so the bars keep the panel's height.
    Object.assign(chip.style, { padding: "1px 7px", font: `11px ${SANS}`, lineHeight: "18px", minHeight: "0" });
    presets.append(chip);
  }
  let summary = "";
  const bars = createBlockBars({
    group: GROUP,
    indices: INDICES,
    logName: LOG_NAME,
    onCommit: (weights) => commit(weights),
    onHover: (text) => {
      readout.textContent = text ?? summary;
      readout.style.color = text ? CARD_LOOK.title : CARD_LOOK.muted;
    },
  });
  const well = bars.element;
  well.title = "Drag paints; double-click resets";
  Object.assign(well.style, {
    flex: "1 1 auto",
    minHeight: "48px",
    borderRadius: "6px",
    background: CARD_LOOK.inset,
    boxShadow: CARD_LOOK.well,
    border: `1px solid ${CARD_LOOK.edge}`,
  });
  element.append(head, presets, well);

  /**
   * The weights the widget's text gives every block.
   *
   * @returns {{weights: number[], kept: string[]}} One weight per block, and entries kept as written.
   */
  function reading() {
    const parsed = parseBlockText(findWidget(node, BLOCKS_WIDGET)?.value ?? "", GROUPS);
    return {
      weights: INDICES.map((index) => parsed.values.get(blockKey(GROUP, index)) ?? 1),
      kept: parsed.kept,
    };
  }

  /**
   * Write every block's weight into the widget, in its shortest form.
   *
   * @param {number[]} weights - One weight per block.
   * @returns {void}
   */
  function commit(weights) {
    const widget = findWidget(node, BLOCKS_WIDGET);
    if (!widget) return;
    const values = new Map(INDICES.map((index, at) => [blockKey(GROUP, index), roundWeight(weights[at])]));
    const next = formatBlockText(GROUPS, values, reading().kept);
    if (widget.value !== next) {
      withGraphChange(() => {
        widget.value = next;
        widget.callback?.(next, app.canvas, node);
      });
      node.setDirtyCanvas?.(true, true);
    }
    sync();
  }

  /**
   * Put one preset on every block.
   *
   * @param {object} preset - An entry of `PRESETS`.
   * @returns {void}
   */
  function applyPreset(preset) {
    commit(presetWeights(preset, BLOCK_COUNT));
  }

  /**
   * Redraw the bars and the summary from the widget.
   *
   * @returns {void}
   */
  function sync() {
    const { weights } = reading();
    bars.setWeights(weights);
    const off = weights.filter((weight) => weight === 0).length;
    const changed = weights.filter((weight) => weight !== 1).length;
    summary = changed === 0 ? "every block at 1" : `${BLOCK_COUNT - off} of ${BLOCK_COUNT} blocks on, ${changed} changed`;
    readout.textContent = summary;
  }

  sync();
  return {
    element,
    height: STRIP_HEIGHT,
    maxHeight: STRIP_MAX_HEIGHT,
    sync,
    dispose: () => bars.dispose(),
  };
}

/**
 * Show the envelope editor while the envelope is `manual`, and hide it otherwise.
 *
 * @param {object} node - The node.
 * @returns {void}
 */
function showEnvelopeEditor(node) {
  const manual = findWidget(node, ENVELOPE_WIDGET)?.value === "manual";
  const changed = setWidgetHidden(findWidget(node, CURVE_UI_WIDGET), !manual);
  if (changed) {
    const size = node.computeSize?.();
    if (size) node.setSize?.([Math.max(node.size[0], size[0]), size[1]]);
    node.setDirtyCanvas?.(true, true);
  }
}

registerExtension({
  name: EXT_NAME,
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_NAME) return;
    const proto = nodeType.prototype;
    if (proto.__was_h3_apply_dial_wrapped) return;
    proto.__was_h3_apply_dial_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      if (!interfaceEnabled()) return result;
      try {
        mountCurveEditor(this, {
          pointsWidget: CURVE_WIDGET,
          channels: false,
          identity: FULL,
          footer: false,
          logName: LOG_NAME,
          axes: {
            x: { title: "Steps", format: (level) => `${Math.round((level / 255) * 100)}%` },
            y: { title: "Strength", format: (level) => `${(level / 255).toFixed(2)}x` },
          },
        });
        chainCallback(findWidget(this, ENVELOPE_WIDGET), () => showEnvelopeEditor(this));
        showEnvelopeEditor(this);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the envelope editor:`, error);
      }
      try {
        const strip = createBlockStrip(this);
        appendInterfaceWidget(this, strip, { name: "was_dial_blocks_ui", type: "was_dial_blocks" });
        chainCallback(findWidget(this, BLOCKS_WIDGET), () => strip.sync());
        const node = this;
        const originalOnConfigure = node.onConfigure;
        node.onConfigure = function (...args) {
          const configured = originalOnConfigure?.apply(this, args);
          try {
            strip.sync();
            showEnvelopeEditor(node);
          } catch (error) {
            console.error(`[${LOG_NAME}] Failed to redraw after a workflow load:`, error);
          }
          return configured;
        };
        const originalOnRemoved = node.onRemoved;
        node.onRemoved = function (...args) {
          try {
            strip.dispose();
          } catch (error) {
            console.error(`[${LOG_NAME}] Failed to release the block strip:`, error);
          }
          return originalOnRemoved?.apply(this, args);
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the block strip:`, error);
      }
      return result;
    };
  },
});
