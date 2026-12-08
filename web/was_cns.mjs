/**
 * CNS Model Patch on the canvas: its tuning widgets drawn only in `manual`, and a panel of the
 * draws the last sampling run coloured and the profile it used, or a warning when it added no
 * noise.
 */

import { foldedByMode, followMode } from "./interface/mode_widgets.mjs";
import { foldedOnPlacing } from "./interface/node_preview.mjs";
import { createReportPanel } from "./interface/report_panel.mjs";
import { appendInterfaceWidget } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.CNS";

const NODE = "WASCNSModelPatch";
const CONTROLLER = "mode";

// Mode value -> the widgets that mode reads.
const BY_MODE = {
  auto: [],
  manual: ["bands", "divider", "power", "tilt_start", "tilt_end", "sharpness", "energy"],
};

// Height of the panel in node units: the summary and four facts.
const PANEL_HEIGHT = 180;

// The widest fact name the sampler writes, which opens the fact column.
const LABEL_WIDTH = 72;

// The narrowest the sampler advice stays readable in.
const PANEL_MIN_WIDTH = 320;

const EMPTY_LABEL = "sample with the model to see what was coloured";

const UI_WIDGET_NAME = "was_cns_report_ui";
const UI_WIDGET_TYPE = "was_cns_report";

foldedOnPlacing(NODE, (definition) => foldedByMode(definition, CONTROLLER, BY_MODE));

/**
 * Add the report panel to a node, released with it.
 *
 * @param {object} node - The CNS Model Patch node.
 * @returns {void}
 */
function attachReport(node) {
  const panel = createReportPanel(node, {
    className: "was-cns-report",
    height: PANEL_HEIGHT,
    labelWidth: LABEL_WIDTH,
    minWidth: PANEL_MIN_WIDTH,
    emptyLabel: EMPTY_LABEL,
    logName: EXT_NAME,
    failure: "Failed to read the CNS report:",
  });
  appendInterfaceWidget(node, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });

  const originalOnRemoved = node.onRemoved;
  node.onRemoved = function (...args) {
    const removed = originalOnRemoved?.apply(this, args);
    try {
      panel.dispose();
    } catch (error) {
      console.error(`[${EXT_NAME}] Failed to release the CNS panel:`, error);
    }
    return removed;
  };
}

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;

    const proto = nodeType.prototype;
    // Definitions are registered again on a refresh, which would otherwise wrap the mode
    // widget's callback and add the panel a second time.
    if (proto.__was_cns_wrapped) return;
    proto.__was_cns_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        followMode(this, CONTROLLER, BY_MODE);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to follow ${NODE}'s mode:`, error);
      }
      try {
        attachReport(this);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the CNS panel:`, error);
      }
      return result;
    };
  },
});
