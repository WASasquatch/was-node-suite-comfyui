/**
 * The state readout on For Loop Close and While Loop Close, and the node a loop error came from.
 *
 * The readout shows the iteration, limit, frames and slots. An error names the copy and its pass.
 */

import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";
import { createLoopStatePanel } from "./interface/loop_state.mjs";
import { appendInterfaceWidget } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";
import { settingOn } from "./interface/settings.mjs";

const EXT_NAME = "WASNodeSuite.LoopReadout";
const SETTING_ID = "WAS.Loop.ShowState";

const NODES = ["WASForLoopClose", "WASWhileLoopClose"];

const UI_WIDGET_NAME = "was_loop_state_ui";
const UI_WIDGET_TYPE = "was_loop_state";

// The runs whose node states are remembered, newest last.
const RUN_LIMIT = 8;

// prompt id -> the node states of its last progress report, keyed by execution id.
const RUNS = new Map();

/**
 * Remember the node states a run last reported.
 *
 * @param {CustomEvent} event - ComfyUI's `progress_state` event.
 * @returns {void}
 */
function noteProgress(event) {
  const detail = event?.detail;
  if (!detail?.prompt_id || !detail.nodes || typeof detail.nodes !== "object") return;
  RUNS.delete(detail.prompt_id);
  RUNS.set(detail.prompt_id, detail.nodes);
  if (RUNS.size > RUN_LIMIT) RUNS.delete(RUNS.keys().next().value);
}

/**
 * Add the copied node and its pass to an error ComfyUI reports against a loop's closing node.
 *
 * @param {CustomEvent} event - ComfyUI's `execution_error` event.
 * @returns {void}
 */
function nameCopy(event) {
  const detail = event?.detail;
  const nodes = RUNS.get(detail?.prompt_id);
  const reported = String(detail?.node_id ?? "");
  if (!nodes || typeof detail.exception_message !== "string") return;
  // The deepest copy still running that the reported node made and that is drawn as another node.
  const copy = Object.values(nodes)
    .filter((entry) => entry?.state === "running" && String(entry.real_node_id) === reported
      && String(entry.node_id) !== String(entry.display_node_id) && String(entry.display_node_id) !== reported)
    .sort((a, b) => String(b.node_id).length - String(a.node_id).length)[0];
  if (!copy) return;
  let passes = 1;
  for (let parent = nodes[copy.parent_node_id]; parent; parent = nodes[parent.parent_node_id]) {
    if (String(parent.display_node_id) === reported) passes += 1;
  }
  const shownId = String(copy.display_node_id);
  const shown = app.graph?.getNodeById?.(shownId);
  const title = shown?.title || shown?.type || "";
  const where = NODES.includes(detail.node_type)
    ? `pass ${passes} of the loop node ${reported} closes`
    : `the nodes node ${reported} (${detail.node_type}) added to the run`;
  detail.exception_message = `${detail.exception_message.trimEnd()}\n\n${title} (node ${shownId}), on ${where}.`;
}

if (!globalThis.__was_loop_error_names) {
  globalThis.__was_loop_error_names = true;
  api.addEventListener("progress_state", noteProgress);
  api.addEventListener("execution_error", nameCopy);
}

/**
 * Whether the readout is drawn at all.
 *
 * @returns {boolean} True while the setting is on or cannot be read.
 */
function enabled() {
  return settingOn(SETTING_ID, true, EXT_NAME);
}

registerExtension({
  name: EXT_NAME,
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODES.includes(nodeData?.name)) return;

    const proto = nodeType.prototype;
    // Definitions are registered again on a refresh, which would otherwise append a second
    // panel to every node of this type.
    if (proto.__was_loop_readout_wrapped) return;
    proto.__was_loop_readout_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      if (!enabled()) return result;
      try {
        const panel = createLoopStatePanel(this);
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });

        const originalOnRemoved = this.onRemoved;
        this.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          try {
            panel.dispose();
          } catch (error) {
            console.error(`[${EXT_NAME}] Failed to release the loop readout:`, error);
          }
          return removed;
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the loop readout:`, error);
      }
      return result;
    };
  },
});
