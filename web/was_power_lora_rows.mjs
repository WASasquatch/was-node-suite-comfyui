/**
 * Adding, removing and clearing the rows on the two Power LoRA nodes, and the loader's per-row
 * strength curves.
 *
 * A row's `lora_<n>_curve` and `lora_<n>_blocks` widgets are hidden, move with their row, and are
 * drawn small on its header.
 */

import { app } from "../../scripts/app.js";
import { addButton, addSectionHeader, refreshButtons } from "./interface/decoration.mjs";
import {
  closeLoraWindow,
  curveMark,
  followRows,
  hasBlockWeights,
  hasCurves,
  openLoraWindow,
  parkedBlocks,
  parkedCurve,
  refreshLoraWindow,
  setParkedBlocks,
  setParkedCurve,
} from "./interface/lora_info_window.mjs";
import { withGraphChange } from "./interface/region.mjs";
import {
  addHeaderBadge,
  addHeaderEntries,
  menuOpener,
  menuText,
  rowColour,
  rowFolded,
  rowName,
  setRowColours,
  setRowFolded,
  setRowNames,
} from "./interface/row_headers.mjs";
import { setWidgetHidden } from "./interface/visibility.mjs";
import { graphLoading } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.PowerLoraRows";

// The nodes this attaches to.
const NODES = ["WASPowerLoraLoader", "WASNSPowerLoraMerger"];

// Rows either node declares.
const MAX_ROWS = 26;

// ComfyUI's own "Refresh Node Definitions".
const REFRESH_COMMAND = "Comfy.RefreshNodeDefinitions";

// What a row's file widget holds when the row carries no LoRA.
const EMPTY = "None";

// A row with no LoRA: on, full weight, and full strength at every step and on every block.
const DEFAULT_ROW = { on: true, name: EMPTY, weight: 1.0, curve: "", parked: "", blocks: "", blocksParked: "" };

// The Power LoRA Merger input whose LoRAs replace the rows while it is wired.
const STACK_INPUT = "stack_data";

// The bar above the rows, and what it reads with stack_data wired and without.
const ROWS_HEADER = "was_rows_header";

// Header the row bars put above row 1.
const FIRST_ROW_HEADER = "was_lora_header_1";
const ROWS_TITLE = "LoRAs";
const STACK_TITLE = "Using stack_data (rows ignored)";

/**
 * Whether the node's stack_data input is wired, so its rows take no part.
 *
 * @param {object} node - The node to read.
 * @returns {boolean} True while a link reaches stack_data.
 */
function stackLinked(node) {
  return (node?.inputs ?? []).some((input) => input?.name === STACK_INPUT && input.link != null);
}

/**
 * Grey the row widgets out while stack_data is wired, and back in once it is not.
 *
 * @param {object} node - The node whose rows to set.
 * @returns {void}
 */
function applyStackState(node) {
  const linked = stackLinked(node);
  let changed = false;
  for (let index = 1; index <= MAX_ROWS; index += 1) {
    for (const row of Object.values(rowWidgets(node, index))) {
      if (!row || Boolean(row.disabled) === linked) continue;
      row.disabled = linked;
      changed = true;
    }
  }
  if (changed) node.setDirtyCanvas?.(true, true);
}

/**
 * One of a node's widgets by name.
 *
 * @param {object} node - The node to look on.
 * @param {string} name - The widget's name.
 * @returns {object|null} The widget, or null when the node has no such widget.
 */
function widget(node, name) {
  return (node?.widgets ?? []).find((found) => found?.name === name) ?? null;
}

/**
 * The widgets making up one row: the switch, the file, the strength and, on the loader, the
 * strength curve and block weights.
 *
 * @param {object} node - The node the row is on.
 * @param {number} index - The row's number, from one.
 * @returns {{on: object, name: object, weight: object, curve: object|null, blocks: object|null}}
 *   The row's widgets.
 */
function rowWidgets(node, index) {
  return {
    on: widget(node, `lora_${index}_enabled`),
    name: widget(node, `lora_${index}`),
    weight: widget(node, `lora_${index}_weight`),
    curve: widget(node, `lora_${index}_curve`),
    blocks: widget(node, `lora_${index}_blocks`),
  };
}

/**
 * Every row carrying a LoRA, in the order they are drawn.
 *
 * @param {object} node - The node to read.
 * @returns {Array<{on: boolean, name: string, weight: number, curve: string, parked: string,
 *   blocks: string, blocksParked: string, colour: string|null, title: string|null, from: number}>}
 *   The rows in use, each with its curve and block weights and what each held before being
 *   switched off this session, its header colour and name, and the row number it was read from.
 */
function readRows(node) {
  const rows = [];
  for (let index = 1; index <= MAX_ROWS; index += 1) {
    const row = rowWidgets(node, index);
    const name = row.name?.value;
    if (!name || name === EMPTY) continue;
    rows.push({
      on: row.on?.value ?? true,
      name,
      weight: row.weight?.value ?? 1.0,
      curve: String(row.curve?.value ?? ""),
      parked: row.curve ? parkedCurve(node, index) : "",
      blocks: String(row.blocks?.value ?? ""),
      blocksParked: row.blocks ? parkedBlocks(node, index) : "",
      colour: rowColour(node, index),
      title: rowName(node, index),
      folded: rowFolded(node, index),
      from: index,
    });
  }
  return rows;
}

/**
 * How many rows the node is drawing, filled or not.
 *
 * @param {object} node - The node to read.
 * @returns {number} Rows on screen, up to every row the node declares.
 */
function visibleRows(node) {
  let count = 0;
  for (let index = 1; index <= MAX_ROWS; index += 1) {
    const row = rowWidgets(node, index).name;
    if (row && !row.hidden) count += 1;
  }
  return count;
}

/**
 * How many rows the node's contents call for: every row up to the last LoRA, and one empty.
 *
 * @param {object} node - The node to read.
 * @returns {number} Rows drawn with none held open.
 */
function naturalRows(node) {
  let last = 0;
  for (let index = 1; index <= MAX_ROWS; index += 1) {
    const name = rowWidgets(node, index).name?.value;
    if (name && name !== EMPTY) last = index;
  }
  return Math.min(MAX_ROWS, last + 1);
}

/**
 * Whether the node is already drawing every row it has.
 *
 * @param {object} node - The node to read.
 * @returns {boolean} True when there is no row left to open.
 */
function atCeiling(node) {
  return visibleRows(node) >= MAX_ROWS;
}

/**
 * Whether the node carries no LoRA at all.
 *
 * @param {object} node - The node to read.
 * @returns {boolean} True when there is nothing to remove or clear.
 */
function isEmpty(node) {
  return readRows(node).length === 0;
}

/**
 * Whether the node is already showing as little as it can.
 *
 * @param {object} node - The node to read.
 * @returns {boolean} True when there is neither a LoRA to drop nor an opened row to close.
 */
function nothingToClear(node) {
  return isEmpty(node) && visibleRows(node) <= 1;
}

/**
 * Lay LoRAs back over the rows, packed to the top, each curve, block weights, header colour and
 * name with its LoRA, the open window following.
 *
 * @param {object} node - The node to write to.
 * @param {Array<{on: boolean, name: string, weight: number, curve?: string, parked?: string,
 *   blocks?: string, blocksParked?: string, colour: string|null, title: string|null,
 *   folded?: boolean, from?: number}>} rows - The LoRAs to keep.
 * @returns {void}
 */
function writeRows(node, rows) {
  const colours = {};
  const titles = {};
  const folds = {};
  const moves = {};
  for (let index = 1; index <= MAX_ROWS; index += 1) {
    const row = rowWidgets(node, index);
    const wanted = rows[index - 1] ?? DEFAULT_ROW;
    if (row.on) row.on.value = wanted.on;
    if (row.name) row.name.value = wanted.name;
    if (row.weight) row.weight.value = wanted.weight;
    if (row.curve) {
      row.curve.value = wanted.curve ?? "";
      setParkedCurve(node, index, wanted.parked ?? "");
    }
    if (row.blocks) {
      row.blocks.value = wanted.blocks ?? "";
      setParkedBlocks(node, index, wanted.blocksParked ?? "");
    }
    if (Number.isFinite(wanted.from)) moves[String(wanted.from)] = index;
    colours[index] = wanted.colour ?? null;
    titles[index] = wanted.title ?? null;
    folds[index] = wanted.folded === true;
  }
  setRowColours(node, colours);
  setRowNames(node, titles);
  setRowFolded(node, folds);
  followRows(node, moves);
}

/**
 * Draw the node again with however many rows its contents now call for.
 *
 * @param {object} node - The node to redraw.
 * @param {number} [forced] - Rows to hold open regardless of what they hold.
 * @returns {void}
 */
function refold(node, forced = 0) {
  node.__was_forced_groups = forced;
  node.__was_refold?.();
  const computed = node.computeSize?.();
  if (computed) node.setSize([node.size[0], computed[1]]);
  node.setDirtyCanvas(true, true);
  refreshButtons(node);
}

/**
 * Hold one more empty row open, so there is somewhere to put another LoRA.
 *
 * @param {object} node - The node to add a row to.
 * @returns {void}
 */
function addRow(node) {
  if (atCeiling(node)) return;
  refold(node, Math.min(MAX_ROWS, visibleRows(node) + 1));
}

/**
 * Take away the bottom row: an empty one held open, or else the last LoRA.
 *
 * @param {object} node - The node to remove from.
 * @returns {void}
 */
function removeLast(node) {
  const shown = visibleRows(node);
  if (shown > naturalRows(node)) {
    refold(node, shown - 1);
    return;
  }
  const rows = readRows(node);
  if (rows.length) removeRow(node, rows.length - 1);
}

/**
 * Take one LoRA out of the list and close the gap behind it.
 *
 * @param {object} node - The node to remove from.
 * @param {number} at - Position in the list of LoRAs in use, from zero.
 * @returns {void}
 */
function removeRow(node, at) {
  const rows = readRows(node);
  if (at < 0 || at >= rows.length) return;
  rows.splice(at, 1);
  withGraphChange(() => {
    writeRows(node, rows);
    refold(node);
  });
}

/**
 * Whether a row carries a LoRA.
 *
 * @param {object} node - The node to read.
 * @param {number} index - The row's number, from one.
 * @returns {boolean} True when the row's file is set.
 */
function rowFilled(node, index) {
  const name = rowWidgets(node, index).name?.value;
  return Boolean(name) && name !== EMPTY;
}

/**
 * Whether an empty row has a LoRA somewhere below it, so taking it away closes a gap.
 *
 * @param {object} node - The node to read.
 * @param {number} index - The row's number, from one.
 * @returns {boolean} True when a later row carries a LoRA.
 */
function filledBelow(node, index) {
  for (let later = index + 1; later <= MAX_ROWS; later += 1) {
    if (rowFilled(node, later)) return true;
  }
  return false;
}

/**
 * Whether one row can be taken away: it carries a LoRA, it leaves a gap above another, or it
 * is an empty row held open.
 *
 * @param {object} node - The node to read.
 * @param {number} index - The row's number, from one.
 * @returns {boolean} True when removing the row changes the node.
 */
function canRemoveAt(node, index) {
  if (stackLinked(node)) return false;
  if (rowFilled(node, index) || filledBelow(node, index)) return true;
  return visibleRows(node) > naturalRows(node);
}

/**
 * Take one row away by its number and close the gap behind it.
 *
 * @param {object} node - The node to remove from.
 * @param {number} index - The row's number, from one.
 * @returns {void}
 */
function removeAt(node, index) {
  if (!canRemoveAt(node, index)) return;
  if (rowFilled(node, index)) {
    let at = 0;
    for (let earlier = 1; earlier < index; earlier += 1) {
      if (rowFilled(node, earlier)) at += 1;
    }
    removeRow(node, at);
    return;
  }
  if (filledBelow(node, index)) {
    withGraphChange(() => {
      writeRows(node, readRows(node));
      refold(node);
    });
    return;
  }
  refold(node, visibleRows(node) - 1);
}

/**
 * Take every LoRA off the node.
 *
 * @param {object} node - The node to clear.
 * @returns {void}
 */
function clearRows(node) {
  withGraphChange(() => {
    writeRows(node, []);
    refold(node);
  });
}

/**
 * Read the LoRA files again, so one added since the page loaded is offered in every row.
 *
 * @param {object} node - The node to redraw once the lists are new.
 * @returns {Promise<void>} Settled once the rows carry the new list.
 */
async function refreshCatalog(node) {
  const command = app?.extensionManager?.command;
  try {
    if (typeof command?.execute === "function") {
      await command.execute(REFRESH_COMMAND);
    } else if (typeof app?.refreshComboInNodes === "function") {
      await app.refreshComboInNodes();
    }
  } catch (error) {
    console.error(`[${EXT_NAME}] Failed to refresh the LoRA list:`, error);
  }
  refold(node);
}

/**
 * The LoRAs currently on the node, each entry removing the one it names.
 *
 * @param {object} node - The node the menu belongs to.
 * @returns {object[]} One entry per LoRA in use, or a note when there are none.
 */
function removeEntries(node) {
  const rows = readRows(node);
  if (!rows.length) return [{ content: "No LoRAs to remove", disabled: true }];
  return rows.map((row, at) => ({
    content: menuText(`${at + 1}. ${row.title ?? row.name}`),
    callback: () => removeRow(node, at),
  }));
}

/**
 * Grey the row buttons out or back in once the change in hand has been drawn.
 *
 * @param {object} node - The node whose buttons to read again.
 * @returns {void}
 */
function queueButtonRefresh(node) {
  if (node.__was_buttons_queued) return;
  node.__was_buttons_queued = true;
  setTimeout(() => {
    node.__was_buttons_queued = false;
    applyStackState(node);
    refreshButtons(node);
    refreshLoraWindow(node);
  }, 0);
}

/**
 * Entries a row header's menu takes: the row's strength curve, block weights and LoRA info on the
 * loader, then removing the row.
 *
 * @param {object} node - The node the header belongs to.
 * @param {number|string} row - The header's row number, from one.
 * @param {string} label - The header's name in menus, as `LoRA 2`.
 * @returns {object[]} Menu entries.
 */
function headerEntries(node, row, label) {
  const index = Number(row);
  const entries = [];
  if (hasCurves(node)) {
    const filled = rowFilled(node, index);
    const curved = String(rowWidgets(node, index).curve?.value ?? "").trim() !== "";
    entries.push(
      {
        content: menuText(`📈 Strength Curve…${curved ? " ✓" : ""}`),
        disabled: !filled && !curved,
        callback: () => openLoraWindow(node, index, "curve"),
      },
    );
    if (hasBlockWeights(node)) {
      const weighted = String(rowWidgets(node, index).blocks?.value ?? "").trim() !== "";
      entries.push({
        content: menuText(`📊 Block Weights…${weighted ? " ✓" : ""}`),
        disabled: !filled && !weighted,
        callback: () => openLoraWindow(node, index, "blocks"),
      });
    }
    entries.push(
      {
        content: "ℹ️ LoRA Info…",
        disabled: !filled,
        callback: () => openLoraWindow(node, index, "overview"),
      },
    );
  }
  entries.push({
    content: menuText(`➖ Remove ${label}`),
    disabled: !canRemoveAt(node, index),
    callback: () => removeAt(node, index),
  });
  return entries;
}

registerExtension({
  name: EXT_NAME,

  getNodeMenuItems(node) {
    if (!NODES.includes(node?.comfyClass)) return [];
    const rows = readRows(node);
    const linked = stackLinked(node);
    return [
      null,
      { content: "➕ Add LoRA", disabled: linked || atCeiling(node), callback: () => addRow(node) },
      menuOpener({
        content: "➖ Remove LoRA",
        disabled: linked || rows.length === 0,
        entries: () => removeEntries(node),
      }),
      {
        content: "❌ Clear LoRAs",
        disabled: linked || nothingToClear(node),
        callback: () => clearRows(node),
      },
      { content: "♻️ Refresh LoRA List", callback: () => refreshCatalog(node) },
    ];
  },

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODES.includes(nodeData?.name)) return;

    const proto = nodeType.prototype;
    if (proto.__was_power_lora_rows_wrapped) return;
    proto.__was_power_lora_rows_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        if (this.inputs?.some((input) => input?.name === STACK_INPUT)) {
          // Above the first row's own header where it has one.
          const first = this.widgets?.some((widget) => widget?.name === FIRST_ROW_HEADER)
            ? FIRST_ROW_HEADER
            : "lora_1_enabled";
          addSectionHeader(this, {
            name: ROWS_HEADER,
            title: (node) => (stackLinked(node) ? STACK_TITLE : ROWS_TITLE),
            before: first,
          });
        }
        addButton(this, {
          name: "was_row_add",
          label: "➕ Add LoRA",
          onClick: addRow,
          disabled: (node) => stackLinked(node) || atCeiling(node),
        });
        addButton(this, {
          name: "was_row_remove",
          label: "➖ Remove LoRA",
          onClick: removeLast,
          disabled: (node) => stackLinked(node) || nothingToClear(node),
        });
        addButton(this, {
          name: "was_row_clear",
          label: "❌ Clear LoRAs",
          onClick: clearRows,
          disabled: (node) => stackLinked(node) || nothingToClear(node),
        });
        addButton(this, {
          name: "was_row_refresh",
          label: "♻️ Refresh LoRA List",
          onClick: refreshCatalog,
        });
        addHeaderEntries(this, headerEntries);
        if (hasCurves(this)) {
          // Each row's curve and block weights are edited in the LoRA info window and drawn small
          // on its header.
          for (let index = 1; index <= MAX_ROWS; index += 1) {
            const row = rowWidgets(this, index);
            setWidgetHidden(row.curve, true);
            if (row.blocks) setWidgetHidden(row.blocks, true);
          }
          addHeaderBadge(this, curveMark);
        }
        // Picking, switching or wiring a row changes what the buttons can do.
        for (let index = 1; index <= MAX_ROWS; index += 1) {
          for (const row of Object.values(rowWidgets(this, index))) {
            if (!row) continue;
            const original = row.callback;
            const node = this;
            row.callback = function (...args) {
              const answer = original?.apply(this, args);
              queueButtonRefresh(node);
              return answer;
            };
          }
        }
        const originalConnections = this.onConnectionsChange;
        this.onConnectionsChange = function (...args) {
          const answer = originalConnections?.apply(this, args);
          queueButtonRefresh(this);
          return answer;
        };
        queueButtonRefresh(this);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to add ${nodeData.name}'s row buttons:`, error);
      }
      return result;
    };

    const originalOnConfigure = proto.onConfigure;
    proto.onConfigure = function () {
      const result = originalOnConfigure?.apply(this, arguments);
      queueButtonRefresh(this);
      return result;
    };

    const originalOnRemoved = proto.onRemoved;
    proto.onRemoved = function () {
      const result = originalOnRemoved?.apply(this, arguments);
      try {
        // Closes the window on a real removal, and not while a graph load swaps the nodes.
        if (!graphLoading()) closeLoraWindow(this);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to close the LoRA info window:`, error);
      }
      return result;
    };
  },
});
