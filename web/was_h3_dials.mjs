/**
 * The reports drawn on the H3 dial nodes and H3 Audio Guide.
 *
 * A dial node shows its dial's seam, size, pair agreement, labels and file; the guide shows its hold.
 */

import { createReportPanel } from "./interface/report_panel.mjs";
import { appendInterfaceWidget, boundTextBoxes } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.H3DialsUI";

// Node id -> how its report is drawn. Heights are node units.
const PANELS = {
  WASH3LoadDial: {
    className: "was-h3-dial-load",
    height: 170,
    labelWidth: 76,
    emptyLabel: "run to read the dial",
    failure: "Failed to read the dial report:",
  },
  WASH3MakeDial: {
    className: "was-h3-dial-make",
    height: 130,
    labelWidth: 112,
    emptyLabel: "run to make the dial",
    failure: "Failed to read the dial report:",
  },
  WASH3MakePictureDial: {
    className: "was-h3-dial-pictures",
    height: 130,
    labelWidth: 76,
    emptyLabel: "run to make the dial",
    failure: "Failed to read the dial report:",
  },
  WASH3AudioGuide: {
    className: "was-h3-audio-guide",
    height: 110,
    labelWidth: 72,
    emptyLabel: "run to hold the guide",
    failure: "Failed to read the guide report:",
  },
  WASH3CombineDials: {
    className: "was-h3-dial-combine",
    height: 110,
    labelWidth: 56,
    emptyLabel: "run to combine the dials",
    failure: "Failed to read the dial report:",
  },
};

const UI_WIDGET_NAME = "was_h3_dial_report_ui";
const UI_WIDGET_TYPE = "was_h3_dial_report";

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    const options = PANELS[nodeData?.name];
    if (!options) return;

    const proto = nodeType.prototype;
    // One panel per node type, however often the definitions are registered.
    if (proto.__was_h3_dials_wrapped) return;
    proto.__was_h3_dials_wrapped = true;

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
