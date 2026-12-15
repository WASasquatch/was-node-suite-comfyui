/**
 * What LiteCa Feature Cache did in the last sampling run, drawn on the node.
 *
 * The sampler files its full and cached steps, the cache's size, the correction weights and the
 * time taken through `run_result`.
 */

import { createReportPanel } from "./interface/report_panel.mjs";
import { appendInterfaceWidget } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";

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

        const originalOnRemoved = this.onRemoved;
        this.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          try {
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
  },
});
