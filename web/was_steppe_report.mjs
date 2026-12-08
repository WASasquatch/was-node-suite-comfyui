/**
 * What the Steppe loaders, upscale, translate and measure nodes did, drawn on the node.
 *
 * Draws each node's figures and facts from its last run: a loader's file, a latent's shapes, or
 * a batch's hff.
 */

import { createReportPanel } from "./interface/report_panel.mjs";
import { appendInterfaceWidget } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.SteppeReportUI";

// The nodes the panel is drawn on.
const NODES = new Set([
  "WASLoadSteppeUpscaler", "WASLoadSteppeTranslator", "WASSteppeUpscaleLatent",
  "WASSteppeTranslateLatent", "WASSteppeMeasureHFF",
]);

// Height of the panel in node units: the summary line, the figures and up to six fact rows.
const PANEL_HEIGHT = 170;

// The narrowest the summary line stays readable in.
const PANEL_MIN_WIDTH = 260;

// The widest fact name a report writes, which opens the fact column.
const LABEL_WIDTH = 72;

const EMPTY_LABEL = "run the node to see its report";

const UI_WIDGET_NAME = "was_steppe_report_ui";
const UI_WIDGET_TYPE = "was_steppe_report";

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODES.has(nodeData?.name)) return;

    const proto = nodeType.prototype;
    if (proto.__was_steppe_report_wrapped) return;
    proto.__was_steppe_report_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        const panel = createReportPanel(this, {
          className: "was-steppe-report",
          height: PANEL_HEIGHT,
          labelWidth: LABEL_WIDTH,
          minWidth: PANEL_MIN_WIDTH,
          emptyLabel: EMPTY_LABEL,
          logName: EXT_NAME,
          failure: "Failed to read the Steppe report:",
        });
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });

        const originalOnRemoved = this.onRemoved;
        this.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          try {
            panel.dispose();
          } catch (error) {
            console.error(`[${EXT_NAME}] Failed to release the Steppe panel:`, error);
          }
          return removed;
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the Steppe panel:`, error);
      }
      return result;
    };
  },
});
