/**
 * The report drawn on the batching nodes.
 *
 * Draws the frame count, the frame size, the mode and the memory on the node itself.
 */

import { createBatchStatePanel } from "./interface/batch_state.mjs";
import { appendInterfaceWidget } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";
import { settingOn } from "./interface/settings.mjs";

const EXT_NAME = "WASNodeSuite.BatchReadout";
const SETTING_ID = "WAS.Batch.ShowState";

const NODES = [
  "WASImageBatchAdvanced",
  "Image Batch",
  "Mask Batch",
  "Latent Batch",
  "WASLoadImageSequence",
  "WASLayersToImageBatch",
  "WASEMAVFIFrameInterpolation",
  "WASNSCameraMotionTrajectory",
];

const UI_WIDGET_NAME = "was_batch_state_ui";
const UI_WIDGET_TYPE = "was_batch_state";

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
    if (proto.__was_batch_readout_wrapped) return;
    proto.__was_batch_readout_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      if (!enabled()) return result;
      try {
        const panel = createBatchStatePanel(this);
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });

        const originalOnRemoved = this.onRemoved;
        this.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          try {
            panel.dispose();
          } catch (error) {
            console.error(`[${EXT_NAME}] Failed to release the batch readout:`, error);
          }
          return removed;
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the batch readout:`, error);
      }
      return result;
    };
  },
});
