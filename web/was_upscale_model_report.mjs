/**
 * The report drawn on Upscale Model Loader: the architecture, scale and size it loaded.
 */

import { createReportPanel } from "./interface/report_panel.mjs";
import { appendInterfaceWidget, boundTextBoxes } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.UpscaleModelReportUI";

// Node id -> how its report is drawn. Heights are node units.
const PANELS = {
  WASUpscaleModelLoader: {
    className: "was-upscale-model-report",
    height: 170,
    labelWidth: 104,
    emptyLabel: "run to load the model",
    failure: "Failed to read the model report:",
  },
};

const UI_WIDGET_NAME = "was_upscale_model_report_ui";
const UI_WIDGET_TYPE = "was_upscale_model_report";

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    const options = PANELS[nodeData?.name];
    if (!options) return;

    const proto = nodeType.prototype;
    // One panel per node type, however often the definitions are registered.
    if (proto.__was_upscale_model_report_wrapped) return;
    proto.__was_upscale_model_report_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        const panel = createReportPanel(this, { ...options, logName: EXT_NAME });
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });
        boundTextBoxes(this);

        const originalOnRemoved = this.onRemoved;
        this.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          try {
            panel.dispose();
          } catch (error) {
            console.error(`[${EXT_NAME}] Failed to release the report:`, error);
          }
          return removed;
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the report:`, error);
      }
      return result;
    };
  },
});
