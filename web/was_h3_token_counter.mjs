/**
 * The tokens a MiniMax H3 run attends over, drawn on H3 Token Counter.
 *
 * The node files figures as `run_result` counts, segments as tallies and the rest as facts,
 * again after every pass while its model samples.
 */

import { api } from "../../scripts/api.js";
import { CARD_LOOK, cardChip } from "./interface/card.mjs";
import { registerExtension } from "./interface/loader.mjs";
import { executionId } from "./interface/preview.mjs";
import { createReportPanel, readableBytes } from "./interface/report_panel.mjs";
import { themeVar } from "./interface/theme.mjs";
import { appendInterfaceWidget } from "./interface/widget.mjs";

const EXT_NAME = "WASNodeSuite.H3TokenCounterUI";
const NODE_ID = "WASH3TokenCounter";

const UI_WIDGET_NAME = "was_h3_token_counter_ui";
const UI_WIDGET_TYPE = "was_h3_token_counter";

// Height of the panel in node units: the title, the figure with both memory tiles, the bar,
// four segments and three facts.
const PANEL_HEIGHT = 284;

// The narrowest the figure and its memory tiles sit side by side in.
const PANEL_MIN_WIDTH = 320;

// The widest fact name the node writes, which opens the fact column.
const LABEL_WIDTH = 50;

const EMPTY_LABEL = "Run the graph to count the tokens";

// The socket event the node sends each time its report moves on.
const LIVE_EVENT = "was.h3_tokens.live";

// The headline figure and the memory figures beside it, in CSS pixels.
const FIGURE_SIZE = 30;
const MEMORY_SIZE = 13;
const LABEL_SIZE = 8;

// Height of the proportion bar, in CSS pixels.
const BAR_HEIGHT = 12;

// The colour each segment is drawn in, by the name the node files it under.
const ACCENT = themeVar("accent");
const SEGMENT_COLOURS = {
  text: themeVar("fgMuted"),
  keyframes: themeVar("warning"),
  "keyframe sound": `color-mix(in srgb, ${themeVar("warning")} 55%, ${themeVar("fg")})`,
  references: themeVar("success"),
  "reference sound": `color-mix(in srgb, ${themeVar("success")} 55%, ${themeVar("fg")})`,
  sound: `color-mix(in srgb, ${ACCENT} 50%, ${themeVar("fg")})`,
  video: ACCENT,
  image: ACCENT,
};

// The chip each state of a report is named by: counted, sampling, sampled.
const STATES = [
  { text: "counted", tone: "plain" },
  { text: "in use", tone: "accent" },
  { text: "sampled", tone: "success" },
];

const WHOLE = new Intl.NumberFormat("en-US");

/**
 * One named number out of a report.
 *
 * @param {object} report - The report, whose `counts` is an array of `{name, value}`.
 * @param {string} name - The count to find.
 * @returns {number} The value, or 0 when the report carries no such count.
 */
function countOf(report, name) {
  for (const row of report?.counts ?? []) {
    if (row?.name === name) return Number(row.value) || 0;
  }
  return 0;
}

/**
 * A share of a whole as a percentage a small share still reads in.
 *
 * @param {number} part - The share.
 * @param {number} whole - What it is a share of.
 * @returns {string} Such as `65.7%`, or `<0.1%` for a share that would round to nothing.
 */
function percent(part, whole) {
  if (!(whole > 0) || !(part > 0)) return "0%";
  const share = (part / whole) * 100;
  return share < 0.1 ? "<0.1%" : `${share.toFixed(1)}%`;
}

/**
 * One memory figure over its name.
 *
 * @param {string} name - What the figure is called, drawn under it in uppercase.
 * @param {string} hint - A sentence shown on hover.
 * @returns {{tile: HTMLElement, figure: HTMLElement}} The tile and the span its figure is
 *   written into.
 */
function memoryTile(name, hint) {
  const tile = document.createElement("div");
  tile.style.cssText = "display:flex;flex-direction:column;align-items:flex-end;line-height:1.1;"
    + "min-width:0";
  tile.title = hint;
  const figure = document.createElement("span");
  figure.style.cssText = `font-size:${MEMORY_SIZE}px;font-weight:650;white-space:nowrap;`
    + `color:${themeVar("fg")}`;
  const label = document.createElement("span");
  label.style.cssText = `font-size:${LABEL_SIZE}px;letter-spacing:0.08em;text-transform:uppercase;`
    + `white-space:nowrap;color:${themeVar("fgMuted")}`;
  label.textContent = name;
  tile.append(figure, label);
  return { tile, figure };
}

/**
 * Build the headline figure, the proportion bar and its legend, as the band
 * `report_panel.mjs` draws between the title and the facts.
 *
 * @returns {{element: HTMLElement, update: (report: object) => void, clear: () => void,
 *   dispose: () => void}} The band, in the shape `createReportPanel` calls a sketch in.
 */
function createTokenBand() {
  const band = document.createElement("div");
  band.className = "was-h3-token-band";
  // Drawn above the panel's own title line, so a node dragged small keeps the figure.
  band.style.cssText = "display:none;flex-direction:column;gap:7px;flex:0 0 auto;min-width:0;"
    + "order:-1";

  const head = document.createElement("div");
  head.style.cssText = "display:flex;align-items:flex-end;justify-content:space-between;"
    + "gap:12px;min-width:0";

  const headline = document.createElement("div");
  headline.style.cssText = "display:flex;flex-direction:column;gap:3px;min-width:0;flex:0 1 auto";
  const figure = document.createElement("span");
  figure.style.cssText = `font-size:${FIGURE_SIZE}px;font-weight:700;line-height:1;`
    + `letter-spacing:-0.01em;white-space:nowrap;color:${CARD_LOOK.title}`;
  const caption = document.createElement("div");
  caption.style.cssText = "display:flex;align-items:center;gap:6px;min-width:0";
  const unit = document.createElement("span");
  unit.style.cssText = `font-size:${LABEL_SIZE + 1}px;letter-spacing:0.1em;`
    + `text-transform:uppercase;color:${themeVar("fgMuted")}`;
  unit.textContent = "tokens";
  caption.appendChild(unit);
  headline.append(figure, caption);

  const memory = document.createElement("div");
  memory.style.cssText = "display:flex;flex-direction:column;align-items:flex-end;gap:3px;"
    + "flex:0 0 auto";
  const copy = memoryTile("one copy", "");
  const peak = memoryTile(
    "peak pass",
    "The most memory one model pass allocated on top of what was already loaded, measured while "
      + "this node's model sampled.",
  );
  memory.append(copy.tile, peak.tile);
  head.append(headline, memory);

  const bar = document.createElement("div");
  bar.style.cssText = `display:flex;height:${BAR_HEIGHT}px;border-radius:999px;overflow:hidden;`
    + `box-sizing:border-box;border:1px solid ${CARD_LOOK.edge};background:${CARD_LOOK.inset};`
    + `box-shadow:${CARD_LOOK.well};flex:0 0 auto`;

  // One grid shared by every row, so the counts and the shares line up down the list.
  const legend = document.createElement("div");
  legend.style.cssText = "display:grid;align-items:baseline;gap:1px 8px;min-width:0;"
    + "grid-template-columns:auto minmax(0,1fr) auto auto";

  band.append(head, bar, legend);

  let chip = null;

  /**
   * Redraw the band from one report.
   *
   * @param {object} report - The report the node filed.
   * @returns {void} Nothing. The band is hidden where the report counts no tokens.
   */
  const update = (report) => {
    const total = countOf(report, "tokens");
    if (!(total > 0)) {
      band.style.display = "none";
      return;
    }
    band.style.display = "flex";
    figure.textContent = WHOLE.format(total);

    const state = STATES[countOf(report, "state")] ?? STATES[0];
    chip?.remove();
    chip = cardChip(state.text, state.tone);
    caption.appendChild(chip);

    const copyBytes = countOf(report, "copy bytes");
    copy.figure.textContent = readableBytes(copyBytes);
    copy.tile.title = `One copy of the sequence: ${WHOLE.format(total)} tokens of `
      + `${WHOLE.format(countOf(report, "values"))} values each in ${countOf(report, "bits")}-bit, `
      + "this model's width. Sampling holds several copies at once, and the peak of a pass is "
      + "drawn here once the model has sampled.";
    const peakBytes = countOf(report, "peak bytes");
    peak.tile.style.display = peakBytes > 0 ? "flex" : "none";
    peak.figure.textContent = readableBytes(peakBytes);

    bar.textContent = "";
    legend.textContent = "";
    for (const { name, value } of report?.tallies ?? []) {
      const tokens = Number(value) || 0;
      if (!(tokens > 0)) continue;
      const colour = SEGMENT_COLOURS[name] ?? themeVar("fgDisabled");
      const share = percent(tokens, total);
      const said = `${name}: ${WHOLE.format(tokens)} tokens, ${share} of the sequence, `
        + `${readableBytes((copyBytes * tokens) / total)} of one copy`;

      const piece = document.createElement("div");
      piece.style.cssText = `flex:${tokens} 1 0;min-width:2px;background:${colour}`;
      piece.title = said;
      bar.appendChild(piece);

      const row = document.createElement("div");
      row.style.cssText = "display:contents";
      const swatch = document.createElement("span");
      swatch.style.cssText = `width:7px;height:7px;border-radius:2px;align-self:center;`
        + `background:${colour}`;
      const label = document.createElement("span");
      label.style.cssText = `min-width:0;overflow:hidden;text-overflow:ellipsis;`
        + `white-space:nowrap;color:${themeVar("fgMuted")}`;
      label.textContent = name;
      const count = document.createElement("span");
      count.style.cssText = `text-align:right;white-space:nowrap;font-weight:650;`
        + `color:${themeVar("fg")}`;
      count.textContent = WHOLE.format(tokens);
      const part = document.createElement("span");
      part.style.cssText = `text-align:right;white-space:nowrap;color:${themeVar("fgMuted")}`;
      part.textContent = share;
      for (const cell of [swatch, label, count, part]) cell.title = said;
      row.append(swatch, label, count, part);
      legend.appendChild(row);
    }
  };

  return {
    element: band,
    update,
    clear() {
      band.style.display = "none";
    },
    dispose() {},
  };
}

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_ID) return;

    const proto = nodeType.prototype;
    if (proto.__was_h3_token_counter_wrapped) return;
    proto.__was_h3_token_counter_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        const panel = createReportPanel(this, {
          className: "was-h3-token-counter",
          counts: false,
          height: PANEL_HEIGHT,
          labelWidth: LABEL_WIDTH,
          minWidth: PANEL_MIN_WIDTH,
          emptyLabel: EMPTY_LABEL,
          logName: EXT_NAME,
          failure: "Failed to read the token count:",
          sketch: createTokenBand,
        });
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });

        // The count is read again each time the node files it, which is once per model pass
        // while its model samples.
        const onLive = (event) => {
          if (String(event?.detail?.node_id ?? "") === executionId(this)) panel.refresh();
        };
        api.addEventListener(LIVE_EVENT, onLive);

        const originalOnRemoved = this.onRemoved;
        this.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          try {
            api.removeEventListener(LIVE_EVENT, onLive);
            panel.dispose();
          } catch (error) {
            console.error(`[${EXT_NAME}] Failed to release the token panel:`, error);
          }
          return removed;
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the token panel:`, error);
      }
      return result;
    };
  },
});
