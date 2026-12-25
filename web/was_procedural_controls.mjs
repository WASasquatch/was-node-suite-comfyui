/**
 * Procedural Controls: a knob and an output for each name written, called by that name.
 */

import { growSockets } from "./interface/grow_sockets.mjs";
import { chainWidgetCallback } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";
import { setWidgetHidden } from "./interface/visibility.mjs";

const EXT_NAME = "WASNodeSuite.ProceduralControls";
const NODE_ID = "WASProceduralControls";
const KNOBS = Array.from({ length: 8 }, (unused, index) => `knob_${index + 1}`);

/**
 * The names written on a node, one to a knob.
 *
 * @param {object} node - The node.
 * @returns {string[]} Eight names at most and one at least.
 */
function namesOn(node) {
  const text = String(node.widgets?.find((widget) => widget.name === "names")?.value ?? "");
  const names = text.split("\n").map((line) => line.trim()).filter(Boolean).slice(0, KNOBS.length);
  return names.length ? names : ["Knob"];
}

registerExtension({
  name: EXT_NAME,
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_ID) return;
    const proto = nodeType.prototype;
    if (proto.__was_procedural_controls_wrapped) return;
    proto.__was_procedural_controls_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        const node = this;
        const fit = growSockets(node, KNOBS, { exactCount: () => namesOn(node).length });
        const name = () => {
          const names = namesOn(node);
          KNOBS.forEach((knob, index) => {
            const widget = node.widgets?.find((entry) => entry.name === knob);
            const output = node.outputs?.find((entry) => entry.name === knob);
            const wired = Boolean(output?.links?.length);
            const label = names[index] ?? knob;
            if (widget) {
              widget.label = label;
              setWidgetHidden(widget, index >= names.length && !wired);
            }
            if (output) output.label = label;
          });
          node.setDirtyCanvas?.(true, true);
        };
        const apply = () => {
          fit();
          name();
        };
        chainWidgetCallback(node, "names", apply, EXT_NAME);
        const originalOnConfigure = node.onConfigure;
        node.onConfigure = function (...args) {
          const configured = originalOnConfigure?.apply(this, args);
          queueMicrotask(apply);
          return configured;
        };
        queueMicrotask(apply);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to name the knobs:`, error);
      }
      return result;
    };
  },
});
