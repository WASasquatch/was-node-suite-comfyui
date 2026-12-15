/**
 * What LiteCa Feature Cache did in the last sampling run, drawn on the node.
 *
 * The sampler files its full and cached steps, the cache's size, the correction weights and the
 * time taken through `run_result`.
 */

import { api } from "../../scripts/api.js";
import { executionId } from "./interface/preview.mjs";
import { createReportPanel } from "./interface/report_panel.mjs";
import { appendInterfaceWidget } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";
import { setWidgetHidden } from "./interface/visibility.mjs";

const EXT_NAME = "WASNodeSuite.LiteCaUI";
const NODE_ID = "WASLiteCa";

// Height of the panel in node units: the summary and six facts.
const PANEL_HEIGHT = 250;

// The widest fact name the sampler writes, which opens the fact column.
const LABEL_WIDTH = 104;

// The narrowest a 50-step pattern stays readable in.
const PANEL_MIN_WIDTH = 340;

const EMPTY_LABEL = "sample with the model to see which steps ran in full";

const UI_WIDGET_NAME = "was_liteca_ui";
const UI_WIDGET_TYPE = "was_liteca";

// The socket event the sampler sends when the run moves on a step.
const LIVE_EVENT = "was.liteca.live";

// The widget choosing between the model's preset and the values below it.
const SETTINGS_WIDGET = "settings";
const CUSTOM = "custom";

// The values a model preset replaces, drawn only under custom.
const CUSTOM_WIDGETS = ["gate_rank", "warmup_steps", "refresh_interval", "max_order", "forecast", "correction"];

/**
 * Draw the custom values only while settings is custom, and refit the node's height.
 *
 * @param {object} node - A LiteCa Feature Cache node.
 * @returns {void}
 */
function presentSettings(node) {
  const widgets = node.widgets || [];
  const custom = widgets.find(widget => widget.name === SETTINGS_WIDGET)?.value === CUSTOM;
  let moved = false;
  for (const name of CUSTOM_WIDGETS) {
    moved = setWidgetHidden(widgets.find(widget => widget.name === name), !custom) || moved;
  }
  if (!moved) return;
  const fitted = node.computeSize?.();
  if (fitted) node.setSize?.([Math.max(node.size?.[0] ?? 0, fitted[0]), fitted[1]]);
  node.setDirtyCanvas?.(true, true);
}

/**
 * Present the custom values now, and again whenever settings changes.
 *
 * @param {object} node - A LiteCa Feature Cache node.
 * @returns {void}
 */
function watchSettings(node) {
  const widget = (node.widgets || []).find(entry => entry.name === SETTINGS_WIDGET);
  if (widget) {
    const previous = widget.callback;
    widget.callback = function callback(...args) {
      const answer = previous?.apply(this, args);
      presentSettings(node);
      return answer;
    };
  }
  presentSettings(node);
}

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_ID) return;

    const proto = nodeType.prototype;
    if (proto.__was_liteca_wrapped) return;
    proto.__was_liteca_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        const panel = createReportPanel(this, {
          className: "was-liteca",
          height: PANEL_HEIGHT,
          labelWidth: LABEL_WIDTH,
          minWidth: PANEL_MIN_WIDTH,
          emptyLabel: EMPTY_LABEL,
          logName: EXT_NAME,
          failure: "Failed to read the LiteCa report:",
        });
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });
        watchSettings(this);

        // The run so far is read again each time the sampler moves on a step.
        const onLive = (event) => {
          if (String(event?.detail?.node_id ?? "") === executionId(this)) panel.refresh();
        };
        api.addEventListener(LIVE_EVENT, onLive);

        const originalOnRemoved = this.onRemoved;
        this.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          try {
            api.removeEventListener(LIVE_EVENT, onLive);
            panel.dispose();
          } catch (error) {
            console.error(`[${EXT_NAME}] Failed to release the LiteCa panel:`, error);
          }
          return removed;
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the LiteCa panel:`, error);
      }
      return result;
    };

    const originalOnConfigure = proto.onConfigure;
    proto.onConfigure = function (...args) {
      const result = originalOnConfigure?.apply(this, args);
      try {
        presentSettings(this);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to fold the LiteCa custom values:`, error);
      }
      return result;
    };
  },
});
