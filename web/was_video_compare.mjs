/**
 * The two-video player drawn on Compare Video and on the nodes that work along a clip's motion.
 *
 * Both sides are written by the node and played from one clock, split by
 * a divider that drags across.
 */

import { createVideoComparePanel } from "./interface/video_compare.mjs";
import { appendInterfaceWidget } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";
import { settingOn } from "./interface/settings.mjs";

const EXT_NAME = "WASNodeSuite.VideoCompare";
const SETTING_ID = "WAS.Animation.ShowVideoCompare";

const NODES = [
  "WASVideoCompare",
  "WASVideoMotion",
  "WASVideoMotionBlur",
  "WASVideoTemporalConsistency",
  "WASVideoDenoise",
  "WASVideoRemoveDust",
  "WASVideoRemoveObject",
  "WASVideoTemporalUpscale",
  "WASVideoStabilize",
  "WASVideoMotionMask",
  "WASVideoColorKey",
  "WASVideoMotionTrails",
  "WASVideoDatamosh",
  "WASVideoCameraShake",
  "WASVideoRetime",
  "WASVideoSmoothMotion",
  "WASVideoSeamlessLoop",
  "WASVideoReframe",
  "WASVideoTrackCrop",
  "WASVideoTrackPaste",
  "WASH3UpscaleVideo",
];

const UI_WIDGET_NAME = "was_video_compare_ui";
const UI_WIDGET_TYPE = "was_video_compare";

/**
 * Whether the player is drawn at all.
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
    // player to every node of this type.
    if (proto.__was_video_compare_wrapped) return;
    proto.__was_video_compare_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      if (!enabled()) return result;
      try {
        const panel = createVideoComparePanel(this);
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });

        const originalOnRemoved = this.onRemoved;
        this.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          try {
            panel.dispose();
          } catch (error) {
            console.error(`[${EXT_NAME}] Failed to release the player:`, error);
          }
          return removed;
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the player:`, error);
      }
      return result;
    };
  },
});
