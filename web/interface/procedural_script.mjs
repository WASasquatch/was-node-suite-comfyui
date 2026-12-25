/**
 * A Procedural Script set out on the canvas as the nodes it stands for.
 */

import { clientId, workflowId } from "./preview.mjs";
import { readProcedural } from "./procedural_graph.mjs";
import { fetchWithin } from "./request.mjs";

const ROUTE = "/was/interface/api/procedural_script";
const REFUSAL_HEADER = "X-WAS-Refusal";

// Gaps kept between columns and under every node, in graph units.
const ACROSS = 80;
const DOWN = 60;

// Room above a group's nodes for its title, and round them.
const TITLE = 80;
const EDGE = 30;

const PICTURE_ID = "WASProceduralPicture";

/**
 * How far each node stands from the start of the graph.
 *
 * @param {object[]} nodes - The nodes as the route answers them, each after those it reads.
 * @returns {Map<number, number>} Columns by id.
 */
function columnsOf(nodes) {
  const columns = new Map();
  for (const { id, links } of nodes) {
    const before = Object.values(links).map(([from]) => (columns.get(from) ?? 0) + 1);
    columns.set(id, Math.max(0, ...before));
  }
  // Each block is brought up beside the first one that reads it.
  const next = new Map();
  for (const { id, links } of [...nodes].reverse()) {
    if (next.has(id)) columns.set(id, Math.max(columns.get(id), next.get(id) - 1));
    for (const [from] of Object.values(links)) {
      next.set(from, Math.min(next.get(from) ?? Infinity, columns.get(id)));
    }
  }
  return columns;
}

/**
 * A node's outer height.
 *
 * @param {object} node - The node.
 * @returns {number} Its height with its title, in graph units.
 */
function heightOf(node) {
  const bar = window.LiteGraph?.NODE_TITLE_HEIGHT ?? 30;
  const shown = document.querySelector(`[data-node-id="${CSS.escape(String(node.id))}"]`);
  const scale = window.app?.canvas?.ds?.scale || 1;
  const drawn = shown ? shown.getBoundingClientRect().height / scale : 0;
  return Math.max(drawn, node.size[1] + bar);
}

/**
 * Ask for a script's nodes.
 *
 * @param {object} node - The Procedural Script.
 * @returns {Promise<object>} What the route answers.
 */
async function askFor(node) {
  const { graph, ids } = readProcedural();
  const response = await fetchWithin(ROUTE, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ graph, node: ids.get(node), client_id: clientId(), workflow: workflowId() }),
  });
  if (response.status === 204) throw new Error(response.headers.get(REFUSAL_HEADER) || "The script could not be read");
  if (!response.ok) throw new Error("ComfyUI did not answer");
  return response.json();
}

/**
 * Set a script out as nodes, below all that is on the canvas.
 *
 * @param {object} node - The Procedural Script.
 * @returns {Promise<number>} How many nodes were added.
 */
export async function layOut(node) {
  const { nodes } = await askFor(node);
  const { graph } = node;
  const canvas = window.app.canvas;
  const LiteGraph = window.LiteGraph;
  const made = new Map();
  const extra = [];
  canvas.emitBeforeChange?.();
  graph.beforeChange?.();
  try {
    for (const { id, type, values } of nodes) {
      const block = LiteGraph.createNode(type);
      if (!block) throw new Error(`${type} is not installed`);
      graph.add(block);
      made.set(id, block);
      for (const [name, value] of Object.entries(values)) {
        const widget = block.widgets?.find((entry) => entry.name === name);
        if (!widget) continue;
        widget.value = value;
        widget.callback?.(value, canvas, block);
      }
    }
    const plug = (from, slot, to, name) => {
      const index = to.inputs?.findIndex((input) => input.name === name) ?? -1;
      return index >= 0 ? from.connect(slot, to, index) : null;
    };
    for (const { id, links, wires } of nodes) {
      for (const [name, [from, slot]] of Object.entries(links)) plug(made.get(from), slot, made.get(id), name);
      for (const [name, outside] of Object.entries(wires)) {
        const own = node.inputs?.find((input) => input.name === outside);
        const link = own?.link == null ? null : (graph.links.get?.(own.link) ?? graph.links[own.link]);
        const source = link && graph.getNodeById(link.origin_id);
        if (source && plug(source, link.origin_slot, made.get(id), name)) continue;
        const widget = node.widgets?.find((entry) => entry.name === outside);
        const taker = made.get(id).widgets?.find((entry) => entry.name === name);
        if (!source && widget && taker && typeof taker.value === typeof widget.value) {
          taker.value = widget.value;
          continue;
        }
        if (beside(outside)) {
          // A picture reaches an input that only takes looks through a block of its own.
          const picture = LiteGraph.createNode(PICTURE_ID);
          graph.add(picture);
          extra.push(picture);
          if (source) plug(source, link.origin_slot, picture, "image");
          plug(picture, 0, made.get(id), name);
        }
      }
    }
    await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(resolve, 60))));
    place(node, nodes, made, extra);
  } finally {
    graph.afterChange?.();
    canvas.emitAfterChange?.();
  }
  canvas.deselectAll?.();
  canvas.selectItems?.([...made.values(), ...extra]);
  canvas.centerOnNode?.([...made.values()].at(-1));
  canvas.setDirty(true, true);
  return made.size + extra.length;
}

/**
 * Whether something wired into a script is a picture or a look.
 *
 * @param {string} name - Its name in the script.
 * @returns {boolean} True for pictures and masks.
 */
function beside(name) {
  return name.startsWith("image") || name === "mask";
}

/**
 * Stand the nodes in columns, each as near as it can be to what it reads.
 *
 * @param {object} node - The Procedural Script they came from.
 * @param {object[]} nodes - The nodes as the route answered them.
 * @param {Map<number, object>} made - The nodes on the canvas by the route's ids.
 * @param {object[]} extra - Pictures standing before them.
 */
function place(node, nodes, made, extra) {
  const bar = window.LiteGraph?.NODE_TITLE_HEIGHT ?? 30;
  const columns = columnsOf(nodes);
  const shift = extra.length ? 1 : 0;
  const rows = extra.length ? [extra.slice()] : [];
  for (const { id } of nodes) (rows[columns.get(id) + shift] ??= []).push(made.get(id));
  // Below everything already on the canvas, starting under the script.
  const added = new Set([...made.values(), ...extra]);
  const lowest = [
    ...(node.graph.nodes ?? node.graph._nodes ?? []).filter((other) => !added.has(other))
      .map((other) => other.pos[1] + heightOf(other)),
    ...(node.graph.groups ?? node.graph._groups ?? []).map((other) => other.pos[1] + other.size[1]),
  ];
  const left = node.pos[0] + EDGE;
  const top = Math.max(...lowest) + TITLE + bar + DOWN * 2;
  let x = left;
  let bottom = top;
  for (const column of rows) {
    let y = top;
    for (const block of column ?? []) {
      block.pos = [x, y];
      y += heightOf(block) + DOWN;
    }
    bottom = Math.max(bottom, y - DOWN);
    x += Math.max(0, ...(column ?? []).map((block) => block.size[0])) + ACROSS;
  }
  const Group = window.LiteGraph?.LGraphGroup;
  if (!Group) return;
  const group = new Group("Laid out from Procedural Script");
  group.pos = [left - EDGE, top - bar - TITLE];
  group.size = [x - ACROSS - left + EDGE * 2, bottom - top + TITLE + EDGE];
  node.graph.add(group);
}
