/**
 * The panel on Difference: the first input under a divider, with the difference drawn from it.
 *
 * Pictures and sound are drawn by the image comparison and clips by the two-video player; the
 * one the last run wrote is shown.
 */

import { api } from "../../scripts/api.js";
import { createImageComparePanel } from "./interface/image_compare.mjs";
import { createVideoComparePanel } from "./interface/video_compare.mjs";
import { executionId } from "./interface/preview.mjs";
import { appendInterfaceWidget, keepOnNode } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";
import { settingOn } from "./interface/settings.mjs";

const EXT_NAME = "WASNodeSuite.Difference";
const SETTING_ID = "WAS.Difference.ShowInterface";

const NODE = "WASDifference";

const UI_WIDGET_NAME = "was_difference_ui";
const UI_WIDGET_TYPE = "was_difference";

// Which of the two views the last run wrote, kept with the node.
const VIEW_KEY = "was_difference_view";

/**
 * Whether the panel is drawn at all.
 *
 * @returns {boolean} True while the setting is on or cannot be read.
 */
function enabled() {
  return settingOn(SETTING_ID, true, EXT_NAME);
}

/**
 * Build the panel holding both views.
 *
 * @param {object} node - The Difference node.
 * @returns {object} The panel, for `appendInterfaceWidget`.
 */
function createDifferencePanel(node) {
  const root = document.createElement("div");
  root.style.cssText = "box-sizing:border-box;width:100%;height:100%;display:flex;flex-direction:column";

  const pictures = createImageComparePanel(node, { metrics: false });
  const clips = createVideoComparePanel(node);
  // The display each view lays itself out with, put back when it is shown.
  const layout = new Map();
  for (const view of [pictures, clips]) {
    view.element.style.flex = "1 1 auto";
    view.element.style.minHeight = "0";
    layout.set(view, view.element.style.display || "flex");
    root.appendChild(view.element);
  }

  /**
   * Show one view and hide the other.
   *
   * @param {string} view - `video` or `image`.
   * @returns {void}
   */
  const showView = (view) => {
    const video = view === "video";
    clips.element.style.display = video ? layout.get(clips) : "none";
    pictures.element.style.display = video ? "none" : layout.get(pictures);
  };

  const onExecuted = (event) => {
    try {
      const detail = event?.detail;
      const shown = String(detail?.display_node ?? detail?.node ?? "");
      if (!shown || shown !== executionId(node)) return;
      const output = detail?.output ?? {};
      const view = output.a_video?.length ? "video" : output.a_images?.length ? "image" : "";
      if (!view) return;
      showView(view);
      if (node.properties?.[VIEW_KEY] !== view) keepOnNode(node, VIEW_KEY, view);
    } catch (error) {
      console.error(`[${EXT_NAME}] Failed to read the node's report:`, error);
    }
  };
  api.addEventListener("executed", onExecuted);

  const originalOnConfigure = node.onConfigure;
  node.onConfigure = function (...args) {
    const configured = originalOnConfigure?.apply(this, args);
    showView(this.properties?.[VIEW_KEY]);
    return configured;
  };

  showView(node.properties?.[VIEW_KEY]);

  return {
    element: root,
    height: Math.max(pictures.height, clips.height),
    maxHeight: Number.MAX_SAFE_INTEGER,
    minWidth: Math.max(pictures.minWidth ?? 0, clips.minWidth ?? 0),
    refresh() {
      pictures.refresh?.();
      clips.refresh?.();
    },
    dispose() {
      api.removeEventListener?.("executed", onExecuted);
      pictures.dispose?.();
      clips.dispose?.();
    },
  };
}

registerExtension({
  name: EXT_NAME,
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;

    const proto = nodeType.prototype;
    // Definitions are registered again on a refresh, which would otherwise append a second
    // panel to every node of this type.
    if (proto.__was_difference_wrapped) return;
    proto.__was_difference_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      if (!enabled()) return result;
      try {
        const panel = createDifferencePanel(this);
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });

        const originalOnRemoved = this.onRemoved;
        this.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          try {
            panel.dispose();
          } catch (error) {
            console.error(`[${EXT_NAME}] Failed to release the panel:`, error);
          }
          return removed;
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the panel:`, error);
      }
      return result;
    };
  },
});
