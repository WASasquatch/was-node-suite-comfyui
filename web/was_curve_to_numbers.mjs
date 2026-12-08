/**
 * The curve editor for the Curve to Numbers node.
 *
 * Drag a point to bend the curve, click empty grid to add one, right-click a point to drop it.
 * The plot writes `curve_points` as `0,0;128,200;255,255`.
 */

import { app } from "../../scripts/app.js";
import { mountCurveEditor } from "./interface/curve_editor.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.CurveToNumbersUI";
const LOG_NAME = "WASNodeSuite.CurveToNumbers";
const NODE_NAME = "WASCurveToNumbers";
const SETTING_ID = "WAS.CurveToNumbers.ShowInterface";

const POINTS_WIDGET = "curve_points";

/**
 * Read whether the editor is drawn at all.
 *
 * @returns {boolean} True while the setting is on or cannot be read.
 */
function interfaceEnabled() {
  try {
    const value = app?.extensionManager?.setting?.get?.(SETTING_ID);
    if (typeof value === "boolean") return value;
    const legacy = app?.ui?.settings?.getSettingValue?.(SETTING_ID, true);
    if (typeof legacy === "boolean") return legacy;
  } catch (error) {
    console.error(`[${EXT_NAME}] Failed to read ${SETTING_ID}:`, error);
  }
  return true;
}

registerExtension({
  name: EXT_NAME,
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_NAME) return;

    const proto = nodeType.prototype;
    if (proto.__was_curve_numbers_wrapped) return;
    proto.__was_curve_numbers_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        if (interfaceEnabled()) {
          mountCurveEditor(this, {
            pointsWidget: POINTS_WIDGET,
            channels: false,
            logName: LOG_NAME,
          });
        }
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the curve editor:`, error);
      }
      return result;
    };
  },
});
