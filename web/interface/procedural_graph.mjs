/**
 * The procedural blocks on the canvas and their wiring, as the live view's route takes them.
 *
 * Wires are followed through reroutes and subgraphs. Nodes carry the ids a queued prompt gives them.
 */

import { answerOf } from "./upstream.mjs";

/** How every procedural node's id begins. */
export const PREFIX = "WASProcedural";

// The ids a link carries at a subgraph's own input and output.
const SUBGRAPH_INPUT_ID = -10;

// Links followed for one wire, and graphs opened inside one another.
const MAX_STEPS = 64;
const MAX_NESTING = 12;

// Modes that leave a node out of a run: muted and bypassed.
const OFF = new Set([2, 4]);

/**
 * A node's class.
 *
 * @param {object} node - The node.
 * @returns {string} The id it was registered under.
 */
function classOf(node) {
  return String(node?.type ?? "");
}

/**
 * A graph's link by id.
 *
 * @param {object} graph - The graph.
 * @param {number|null} id - The link's id.
 * @returns {object|null} The link.
 */
function linkOf(graph, id) {
  if (id == null) return null;
  const links = graph?.links;
  return (typeof links?.get === "function" ? links.get(id) : links?.[id]) ?? null;
}

/**
 * A node's id as a queued prompt writes it.
 *
 * @param {object} node - The node.
 * @param {object[]} hosts - The subgraph nodes it lies inside, outermost first.
 * @returns {string} The id, such as `12` or `5:12`.
 */
function pathId(node, hosts) {
  return [...hosts.map((host) => host.id), node.id].join(":");
}

/**
 * What feeds one input: another procedural block, a node outside, or a plain value.
 *
 * @param {object} node - The node.
 * @param {number} slot - The input's index.
 * @param {object[]} hosts - The subgraph nodes it lies inside.
 * @returns {{from: string, node?: string, slot?: number, value?: *}|null} The source, or null where
 *   the wire leads nowhere.
 */
function sourceAt(node, slot, hosts) {
  let graph = node.graph;
  let around = hosts;
  let link = linkOf(graph, node.inputs?.[slot]?.link);
  for (let step = 0; link && step < MAX_STEPS; step += 1) {
    if (Number(link.origin_id) === SUBGRAPH_INPUT_ID) {
      const host = around[around.length - 1];
      const outer = host?.inputs?.[link.origin_slot];
      if (!outer) return null;
      if (outer.link == null) {
        const widget = host.widgets?.find((entry) => entry?.name === (outer.widget?.name ?? outer.name));
        return widget ? { from: "value", value: widget.value } : null;
      }
      around = around.slice(0, -1);
      graph = host.graph;
      link = linkOf(graph, outer.link);
      continue;
    }
    const origin = graph?.getNodeById?.(link.origin_id);
    if (!origin || OFF.has(origin.mode)) return null;
    if (origin.isSubgraphNode?.()) {
      const inner = origin.subgraph?.outputs?.[link.origin_slot]?.linkIds?.[0];
      around = [...around, origin];
      graph = origin.subgraph;
      link = linkOf(graph, inner);
      continue;
    }
    if (classOf(origin) === "Reroute") {
      link = linkOf(graph, origin.inputs?.[0]?.link);
      continue;
    }
    const id = pathId(origin, around);
    if (classOf(origin).startsWith(PREFIX)) return { from: "block", node: id, slot: link.origin_slot };
    // A number or a choice set on the page is read as it stands; the rest waits for a run.
    const told = answerOf(origin, link.origin_slot);
    if (told.known && ["number", "string", "boolean"].includes(typeof told.value)) {
      return { from: "value", value: told.value };
    }
    return { from: "outside", node: id, slot: link.origin_slot };
  }
  return null;
}

/**
 * Every procedural block on the canvas, those inside subgraphs included.
 *
 * @returns {{graph: Record<string, object>, ids: Map<object, string>}} `graph` in the shape the
 *   route takes, and each node's id in it. A node shared by several copies of a subgraph is listed
 *   under the first.
 */
export function readProcedural() {
  const graph = {};
  const ids = new Map();
  const walk = (level, hosts) => {
    for (const node of level?.nodes ?? level?._nodes ?? []) {
      if (OFF.has(node?.mode)) continue;
      if (node?.isSubgraphNode?.()) {
        if (hosts.length < MAX_NESTING) walk(node.subgraph, [...hosts, node]);
        continue;
      }
      const type = classOf(node);
      if (!type.startsWith(PREFIX)) continue;
      const inputs = {};
      for (const widget of node.widgets ?? []) {
        if (widget?.name && widget.serialize !== false && widget.options?.serialize !== false) {
          inputs[widget.name] = widget.value;
        }
      }
      (node.inputs ?? []).forEach((input, slot) => {
        if (input?.link == null) return;
        const source = sourceAt(node, slot, hosts);
        if (source?.from === "value") {
          if (source.value !== undefined) inputs[input.name] = source.value;
          return;
        }
        inputs[input.name] = source;
      });
      const id = pathId(node, hosts);
      graph[id] = { class_type: type, inputs };
      if (!ids.has(node)) ids.set(node, id);
    }
  };
  walk(window.app?.rootGraph ?? window.app?.graph, []);
  return { graph, ids };
}
