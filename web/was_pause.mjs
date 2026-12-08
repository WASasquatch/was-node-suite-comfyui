/**
 * Resume and Cancel on a node holding a run still.
 */

import { api } from "../../scripts/api.js";
import { fetchWithin } from "./interface/request.mjs";
import { addButton } from "./interface/decoration.mjs";
import { executionId, nodeForExecutionId } from "./interface/preview.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.Pause";

// The node this attaches to.
const NODE = "WASPause";

// The route a held run is released through.
const ROUTE = "/was/interface/api/pause";

// Node id -> the message it is waiting with, while it waits.
const held = new Map();

/**
 * Whether a node is holding a run still.
 *
 * @param {object} node - The node to ask about.
 * @returns {boolean} True while it waits.
 */
function waiting(node) {
  return held.has(executionId(node));
}

/**
 * Publish the held state to both canvas and reactive widget renderers.
 *
 * @param {object} node - The node whose buttons need updating.
 * @returns {void}
 */
function updateButtons(node) {
  const disabled = !waiting(node);
  for (const widget of node.widgets ?? []) {
    if (widget.name === "was_pause_resume" || widget.name === "was_pause_cancel") {
      widget.disabled = disabled;
    }
  }
}

/**
 * This tab's ComfyUI client id, which its prompts are queued under.
 *
 * @returns {string} The client id, or an empty string before the socket has connected.
 */
function clientId() {
  return String(api?.clientId || api?.initialClientId || "");
}

/**
 * Let a held node carry on.
 *
 * @param {object} node - The node to release.
 * @param {string} action - `resume` or `cancel`.
 * @returns {Promise<void>} Settled once the server has answered.
 */
async function release(node, action) {
  try {
    const answer = await fetchWithin(ROUTE, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ node_id: executionId(node), action, client_id: clientId() }),
    });
    if (!answer.ok) {
      const reply = await answer.json().catch(() => ({}));
      console.error(`[${EXT_NAME}] ${node?.id} was not released:`, reply?.error ?? answer.status);
    }
  } catch (error) {
    console.error(`[${EXT_NAME}] Failed to ${action} ${node?.id}:`, error);
  }
}

/**
 * Show a held viewer the content it is offering, which nothing else can deliver.
 *
 * @param {object} node - The held node.
 * @param {string} nodeId - Its id, as the route reports it.
 * @returns {Promise<void>} Settled once the content is on screen.
 */
async function showHeldContent(node, nodeId) {
  if (typeof node?.onExecuted !== "function") return;
  try {
    const answer = await (await fetchWithin(`${ROUTE}?client_id=${encodeURIComponent(clientId())}`)).json();
    const entry = (answer?.waiting ?? []).find((w) => String(w.node_id) === String(nodeId));
    if (!entry?.content) return;
    node.onExecuted({
      text: [entry.content],
      source_content: [entry.content],
      content_hash: [`held_${nodeId}`],
    });
  } catch (error) {
    console.error(`[${EXT_NAME}] Failed to show what ${nodeId} is holding:`, error);
  }
}

/**
 * Draw the node again with its waiting state.
 *
 * @param {string} nodeId - The node to redraw.
 * @returns {void}
 */
function redraw(nodeId) {
  const node = nodeForExecutionId(nodeId);
  if (node) {
    const held = waiting(node);
    node.__was_hold_id = held ? String(nodeId) : undefined;
    updateButtons(node);
    node.color = held ? "#7a5a1e" : undefined;
    node.__was_viewer_held = held;
    node.__was_paint_hold?.();
    node.setDirtyCanvas(true, true);
  }
}

registerExtension({
  name: EXT_NAME,

  async setup() {
    api.addEventListener("was-pause", ({ detail }) => {
      held.set(String(detail?.node_id), detail?.message ?? "");
      const node = nodeForExecutionId(detail?.node_id);
      if (node) node.__was_viewer_kind = detail?.kind ?? "none";
      redraw(detail?.node_id);
      // A held node never reaches its own `ui` payload, so the content it wants edited is
      // fetched and pushed through the same path a finished run would use.
      if (node && detail?.kind && detail.kind !== "none") {
        showHeldContent(node, detail.node_id);
      }
    });
    api.addEventListener("was-pause-done", ({ detail }) => {
      held.delete(String(detail?.node_id));
      redraw(detail?.node_id);
    });
    api.addEventListener("execution_start", () => {
      const ids = [...held.keys()];
      held.clear();
      for (const id of ids) redraw(id);
    });
  },

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;
    const proto = nodeType.prototype;
    if (proto.__was_pause_wrapped) return;
    proto.__was_pause_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        addButton(this, {
          name: "was_pause_resume",
          label: "▶ Resume",
          onClick: (node) => release(node, "resume"),
        });
        addButton(this, {
          name: "was_pause_cancel",
          label: "✕ Cancel run",
          onClick: (node) => release(node, "cancel"),
        });
        updateButtons(this);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to add the resume controls:`, error);
      }
      return result;
    };
  },
});
