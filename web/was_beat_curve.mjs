/**
 * The curve editor for Beat Curve.
 *
 * Drawn while `source` is `drawn`; the plot writes `points` as `0,0;128,255;255,0`, across the
 * clip from start to end and up from 0 to 1.
 */

import { app } from "../../scripts/app.js";
import { mountCurveEditor } from "./interface/curve_editor.mjs";
import { registerExtension } from "./interface/loader.mjs";
import { setWidgetHidden } from "./interface/visibility.mjs";

const EXT_NAME = "WASNodeSuite.BeatCurveUI";
const LOG_NAME = "WASNodeSuite.BeatCurve";
const NODE_NAME = "WASBeatCurve";
const SETTING_ID = "WAS.BeatCurve.ShowInterface";

const POINTS_WIDGET = "points";
const SOURCE_WIDGET = "source";
const CURVE_UI_WIDGET = "was_curves_ui";

/**
 * Read whether the editor is drawn at all.
 *
 * @returns {boolean} True while the setting is on or cannot be read.
 */
function interfaceEnabled() {
  try {
    const value = app?.extensionManager?.setting?.get?.(SETTING_ID);
    if (typeof value === "boolean") return value;
  } catch (error) {
    console.error(`[${EXT_NAME}] Failed to read ${SETTING_ID}:`, error);
  }
  return true;
}

/**
 * Find one of a node's widgets by name.
 *
 * @param {object} node - The node.
 * @param {string} name - The widget's name.
 * @returns {object|undefined} The widget.
 */
function findWidget(node, name) {
  return node.widgets?.find((widget) => widget.name === name);
}

/**
 * Show the editor while the source is `drawn`, and hide it otherwise.
 *
 * @param {object} node - The node.
 * @returns {void}
 */
function showEditor(node) {
  const drawn = findWidget(node, SOURCE_WIDGET)?.value === "drawn";
  if (setWidgetHidden(findWidget(node, CURVE_UI_WIDGET), !drawn)) {
    const size = node.computeSize?.();
    if (size) node.setSize?.([Math.max(node.size[0], size[0]), size[1]]);
    node.setDirtyCanvas?.(true, true);
  }
}

registerExtension({
  name: EXT_NAME,
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_NAME) return;
    const proto = nodeType.prototype;
    if (proto.__was_beat_curve_wrapped) return;
    proto.__was_beat_curve_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      if (!interfaceEnabled()) return result;
      try {
        mountCurveEditor(this, {
          pointsWidget: POINTS_WIDGET,
          channels: false,
          footer: false,
          logName: LOG_NAME,
          axes: {
            x: { title: "Clip", format: (level) => `${Math.round((level / 255) * 100)}%` },
            y: { title: "Strength", format: (level) => (level / 255).toFixed(2) },
          },
        });
        const source = findWidget(this, SOURCE_WIDGET);
        const node = this;
        const original = source?.callback;
        if (source) {
          source.callback = function (...args) {
            const answer = original?.apply(this, args);
            try {
              showEditor(node);
            } catch (error) {
              console.error(`[${LOG_NAME}] Failed to follow the source:`, error);
            }
            return answer;
          };
        }
        const originalOnConfigure = node.onConfigure;
        node.onConfigure = function (...args) {
          const configured = originalOnConfigure?.apply(this, args);
          try {
            showEditor(node);
          } catch (error) {
            console.error(`[${LOG_NAME}] Failed to redraw after a workflow load:`, error);
          }
          return configured;
        };
        showEditor(this);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the curve editor:`, error);
      }
      return result;
    };
  },
});
