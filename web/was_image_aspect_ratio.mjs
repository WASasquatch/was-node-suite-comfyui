/**
 * Image Aspect Ratio's choices, copied from the dropdown its aspect_ratio output feeds.
 */

import { app } from "../../scripts/app.js";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.ImageAspectRatio";
const NODE = "Image Aspect Ratio";
const OUTPUT = "aspect_ratio";
const WIDGET = "choices";

/**
 * One link of a graph by id.
 *
 * @param {object} graph - The graph.
 * @param {number} id - The link id.
 * @returns {object|null} The link.
 */
function linkOf(graph, id) {
  return graph?.links?.get?.(id) ?? graph?.links?.[id] ?? null;
}

/**
 * A dropdown's entries as a list.
 *
 * @param {object} widget - A widget.
 * @returns {string[]|null} Its entries, or null for a widget that is not a dropdown.
 */
function optionsOf(widget) {
  let values = widget?.options?.values;
  if (typeof values === "function") values = values(widget);
  return Array.isArray(values) && values.length ? values.map(String) : null;
}

/**
 * The entries of the first dropdown the node's aspect_ratio output feeds.
 *
 * @param {object} node - The Image Aspect Ratio node.
 * @returns {string[]|null} The entries, or null with no dropdown wired.
 */
function targetOptions(node) {
  const graph = node.graph ?? app.graph;
  const output = node.outputs?.find((slot) => slot.name === OUTPUT);
  for (const id of output?.links ?? []) {
    const link = linkOf(graph, id);
    const target = link ? graph.getNodeById?.(link.target_id) : null;
    const input = target?.inputs?.[link.target_slot];
    const name = input?.widget?.name ?? input?.name;
    const options = optionsOf(target?.widgets?.find((candidate) => candidate.name === name));
    if (options) return options;
  }
  return null;
}

/**
 * Write the wired dropdown's entries into choices, or empty it when nothing is wired.
 *
 * @param {object} node - The Image Aspect Ratio node.
 * @returns {void}
 */
function copyChoices(node) {
  const widget = node.widgets?.find((candidate) => candidate.name === WIDGET);
  if (!widget) return;
  const options = targetOptions(node);
  const text = options ? options.join("\n") : "";
  if (widget.value === text) return;
  widget.value = text;
  widget.callback?.(text);
  node.setDirtyCanvas?.(true, true);
}

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;
    const proto = nodeType.prototype;
    if (proto.__was_image_aspect_ratio_wrapped) return;
    proto.__was_image_aspect_ratio_wrapped = true;

    const originalOnConfigure = proto.onConfigure;
    proto.onConfigure = function (...args) {
      const result = originalOnConfigure?.apply(this, args);
      // Runs once the load has wired every node, so the target's dropdown is there to read.
      queueMicrotask(() => {
        try {
          copyChoices(this);
        } catch (error) {
          console.error(`[${EXT_NAME}] Failed to read the wired dropdown:`, error);
        }
      });
      return result;
    };

    const originalOnConnectionsChange = proto.onConnectionsChange;
    proto.onConnectionsChange = function (...args) {
      const result = originalOnConnectionsChange?.apply(this, args);
      try {
        copyChoices(this);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to read the wired dropdown:`, error);
      }
      return result;
    };
  },
});
