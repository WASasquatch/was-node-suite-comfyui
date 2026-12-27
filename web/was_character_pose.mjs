/**
 * Character Pose's stick figure, posed by dragging its joints from the front or the side.
 *
 * A joint turns the bone it hangs from and writes `turns`, the hips `hips_x`, `hips_y` and `hips_z`.
 */

import { createReportPanel } from "./interface/report_panel.mjs";
import { elementPoint } from "./interface/pointer.mjs";
import { surfaceRatio, watchSurfaceRatio } from "./interface/resolution.mjs";
import { onThemeChange, readTheme, themeVar } from "./interface/theme.mjs";
import { appendInterfaceWidget, boundTextBoxes, chainWidgetCallback } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.CharacterPose";
const NODE_ID = "WASCharacterPose";

const UI_WIDGET_NAME = "was_character_pose_ui";
const UI_WIDGET_TYPE = "was_character_pose";

const PANEL_HEIGHT = 520;
const STAGE_HEIGHT = 300;
const PANEL_MIN_WIDTH = 460;

const EMPTY_LABEL = "run the node once to draw its figure";

// How near a joint a press has to be, and how large joints are drawn, in CSS pixels.
const GRAB = 14;
const DOT = 4.5;

// Fingers are too small to take hold of here.
const FINGER = /(Thumb|Index|Middle|Ring|Little)/;

const LEGS = [
  ["leftUpperLeg", "leftLowerLeg", "leftFoot", "leftToes"],
  ["rightUpperLeg", "rightLowerLeg", "rightFoot", "rightToes"],
];

// The two views: which way screen right and the axis towards the viewer run in the figure's space,
// and the share of the width each is given.
const VIEWS = [
  { name: "front", right: [1, 0, 0], axis: [0, 0, 1], slide: ["hips_x", 1], share: 0.64 },
  { name: "side", right: [0, 0, -1], axis: [1, 0, 0], slide: ["hips_z", -1], share: 0.36 },
];

const NONE = [0, 0, 0, 1];

const product = (a, b) => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const undone = (a) => [-a[0], -a[1], -a[2], a[3]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const plus = (a, b, by = 1) => [a[0] + b[0] * by, a[1] + b[1] * by, a[2] + b[2] * by];
const size = (a) => Math.hypot(a[0], a[1], a[2]);
const unit = (a) => { const long = size(a) || 1; return [a[0] / long, a[1] / long, a[2] / long]; };
const about = (axis, angle) => {
  const half = angle / 2;
  const s = Math.sin(half);
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(half)];
};

/** A place turned. */
function turned(turn, place) {
  const side = cross(turn, place).map((value) => value * 2);
  return plus(plus(place, side, turn[3]), cross(turn, side));
}

/** A turn from degrees about x, then y, then z. */
function fromDegrees(degrees) {
  let made = NONE;
  [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((axis, index) => {
    made = product(about(axis, (degrees[index] * Math.PI) / 180), made);
  });
  return made;
}

/** The degrees about x, then y, then z a turn comes to. */
function toDegrees(turn) {
  const [right, up, ahead] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((axis) => turned(turn, axis));
  const y = Math.asin(Math.min(1, Math.max(-1, -right[2])));
  const flat = Math.abs(right[2]) > 0.99999;
  const x = flat ? Math.atan2(-ahead[1], up[1]) : Math.atan2(up[2], ahead[2]);
  const z = flat ? 0 : Math.atan2(right[1], right[0]);
  return [x, y, z].map((angle) => (angle * 180) / Math.PI);
}

/**
 * The turns a `turns` box holds.
 *
 * @param {string} text - One bone a line, as `leftUpperArm: 0, 0, -60`.
 * @returns {Map<string, number[]>} Degrees by bone.
 */
function parsed(text) {
  const found = new Map();
  for (const line of String(text ?? "").split(/[\n;]/)) {
    const read = /^\s*([A-Za-z]{2,40})\s*[:=]\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*$/.exec(line);
    if (read) found.set(read[1], read.slice(2, 5).map(Number));
  }
  return found;
}

/** The text of some turns, bones hardly turned left out. */
function written(turns) {
  const lines = [];
  for (const [bone, degrees] of turns) {
    if (degrees.every((value) => Math.abs(value) < 0.05)) continue;
    lines.push(`${bone}: ${degrees.map((value) => String(Math.round(value * 10) / 10 + 0)).join(", ")}`);
  }
  return lines.join("\n");
}

/** The figure's joints read from the node's report, or null. */
function jointsOf(report) {
  const body = (report?.bodies ?? []).find((entry) => entry?.name === "joints");
  if (!body?.text) return null;
  try {
    const rows = JSON.parse(body.text);
    const joints = new Map();
    for (const [bone, parent, x, y, z] of rows) {
      if (typeof bone === "string" && [x, y, z].every(Number.isFinite)) {
        joints.set(bone, { bone, parent: String(parent || ""), rest: [x, y, z] });
      }
    }
    // Something to take hold of past the last joint.
    for (const [bone, under, reach] of [["headTip", "head", 0.75], ["leftHandTip", "leftHand", 0.6], ["rightHandTip", "rightHand", 0.6]]) {
      const held = joints.get(under);
      const before = held && joints.get(held.parent);
      if (!held || !before) continue;
      const way = under === "head" ? [0, Math.max(0.12, size(plus(held.rest, before.rest, -1)) * 1.6), 0]
        : plus(held.rest, before.rest, -1).map((value) => value * reach);
      joints.set(bone, { bone, parent: under, rest: plus(held.rest, way) });
    }
    return joints.has("hips") ? joints : null;
  } catch (error) {
    console.error(`[${EXT_NAME}] Failed to read the figure's joints:`, error);
    return null;
  }
}

/**
 * Where every joint stands.
 *
 * @param {Map<string, object>} joints - The figure at rest.
 * @param {Map<string, number[]>} turns - Degrees by bone.
 * @param {number[]} move - How far the hips are moved.
 * @param {boolean} plant - Whether feet stay where they stood.
 * @returns {{places: Map<string, number[]>, deltas: Map<string, number[]>}} Places, and how far each bone
 *   is turned from rest in the figure's own axes.
 */
function stood(joints, turns, move, plant) {
  const places = new Map();
  const deltas = new Map();
  const place = (bone) => {
    if (places.has(bone)) return;
    const joint = joints.get(bone);
    const parent = joints.get(joint.parent);
    if (parent) place(parent.bone);
    const above = parent ? deltas.get(parent.bone) : NONE;
    const own = turns.get(bone);
    deltas.set(bone, own ? product(above, fromDegrees(own)) : above);
    places.set(bone, parent
      ? plus(places.get(parent.bone), turned(above, plus(joint.rest, parent.rest, -1)))
      : bone === "hips" ? plus(joint.rest, move) : joint.rest);
  };
  for (const bone of joints.keys()) place(bone);
  if (plant) {
    for (const [upper, knee, foot, toes] of LEGS) {
      if (![upper, knee, foot].every((bone) => joints.has(bone)) || turns.has(upper) || turns.has(knee)) continue;
      const [a, b, c] = [upper, knee, foot].map((bone) => joints.get(bone).rest);
      const thigh = size(plus(b, a, -1));
      const shin = size(plus(c, b, -1));
      const hip = places.get(upper);
      const way = plus(c, hip, -1);
      const reach = Math.min(Math.max(size(way), Math.abs(thigh - shin) + 1e-4), (thigh + shin) * 0.9995);
      const along = unit(way);
      const ahead = turned(deltas.get("hips"), [0, 0, 1]);
      const out = unit(plus(ahead, along, -dot(ahead, along)));
      const cos = Math.min(1, Math.max(-1, (thigh ** 2 + reach ** 2 - shin ** 2) / (2 * thigh * reach)));
      places.set(knee, plus(plus(hip, along, thigh * cos), out, thigh * Math.sqrt(1 - cos * cos)));
      places.set(foot, plus(hip, along, reach));
      if (joints.has(toes)) places.set(toes, plus(places.get(foot), plus(joints.get(toes).rest, c, -1)));
    }
  }
  return { places, deltas };
}

/**
 * Build the band the figure is drawn and posed in.
 *
 * @param {object} node - The Character Pose node.
 * @returns {object} The band, in the shape a report panel's sketch takes.
 */
function createFigureBand(node) {
  const widget = (name) => node.widgets?.find((entry) => entry?.name === name);
  const read = (name) => Number(widget(name)?.value) || 0;
  const set = (name, value) => {
    const held = widget(name);
    if (!held) return;
    held.value = value;
    held.callback?.(value, null, node);
  };

  const band = document.createElement("div");
  band.className = "was-character-pose";
  band.style.cssText = `display:flex;flex-direction:column;gap:4px;flex:3 1 auto;min-height:${STAGE_HEIGHT}px;overflow:hidden`;

  const bar = document.createElement("div");
  bar.style.cssText = "display:flex;gap:6px;align-items:center;flex:0 0 auto";
  band.appendChild(bar);
  const told = document.createElement("div");
  told.style.cssText = `flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:${themeVar("fgMuted")}`;
  told.textContent = "drag a joint";
  bar.appendChild(told);
  const button = (words, title, act) => {
    const made = document.createElement("button");
    made.type = "button";
    made.textContent = words;
    made.title = title;
    made.style.cssText = `flex:0 0 auto;padding:3px 8px;border-radius:4px;cursor:pointer;font:inherit;`
      + `border:1px solid ${themeVar("border")};background:${themeVar("bgLight")};color:${themeVar("fg")}`;
    made.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      act();
      paint();
    });
    made.addEventListener("pointerdown", (event) => event.stopPropagation());
    bar.appendChild(made);
  };
  const copied = (from, to) => {
    const turns = parsed(widget("turns")?.value);
    for (const bone of [...turns.keys()]) if (bone.startsWith(to)) turns.delete(bone);
    for (const [bone, [x, y, z]] of [...turns]) if (bone.startsWith(from)) turns.set(to + bone.slice(from.length), [x, -y, -z]);
    set("turns", written(turns));
  };
  button("left to right", "Give the right side the left side's turns", () => copied("left", "right"));
  button("right to left", "Give the left side the right side's turns", () => copied("right", "left"));
  button("reset", "Back to the pose it came in", () => {
    set("turns", "");
    for (const name of ["hips_x", "hips_y", "hips_z"]) set(name, 0);
  });

  const frame = document.createElement("div");
  frame.style.cssText = "position:relative;flex:1 1 auto;min-width:0;min-height:0;align-self:stretch";
  band.appendChild(frame);
  const stage = document.createElement("canvas");
  stage.style.cssText = "position:absolute;inset:0;width:100%;height:100%;border-radius:3px;display:block;touch-action:none";
  frame.appendChild(stage);

  let joints = null;
  let spots = [];
  let over = null;
  let held = null;
  let disposed = false;

  const state = () => stood(joints, parsed(widget("turns")?.value), ["hips_x", "hips_y", "hips_z"].map(read),
    widget("plant_feet")?.value !== false);

  /** Where a view draws the figure's space, in CSS pixels. */
  const framing = (index) => {
    const wide = stage.clientWidth * VIEWS[index].share;
    const left = index ? stage.clientWidth - wide : 0;
    const tall = stage.clientHeight;
    let low = Infinity;
    let high = -Infinity;
    const reach = VIEWS.map(() => 0);
    for (const joint of joints.values()) {
      low = Math.min(low, joint.rest[1]);
      high = Math.max(high, joint.rest[1]);
      VIEWS.forEach((view, each) => { reach[each] = Math.max(reach[each], Math.abs(dot(joint.rest, view.right))); });
    }
    const span = Math.max(high - low, 0.01);
    // Both views draw the figure at one size.
    const scale = Math.min((tall - 34) / span, ...VIEWS.map((view, each) =>
      (stage.clientWidth * view.share - 24) / (Math.max(reach[each], span * 0.3) * 2)));
    return { left, wide, scale, middle: [left + wide / 2, tall / 2 + 4 + ((low + high) / 2) * scale] };
  };

  const paint = () => {
    if (disposed) return;
    const theme = readTheme();
    const ratio = surfaceRatio(stage);
    const wide = Math.max(1, Math.round(stage.clientWidth * ratio));
    const tall = Math.max(1, Math.round(stage.clientHeight * ratio));
    if (stage.width !== wide) stage.width = wide;
    if (stage.height !== tall) stage.height = tall;
    const pen = stage.getContext("2d");
    if (!pen) return;
    pen.setTransform(ratio, 0, 0, ratio, 0, 0);
    pen.fillStyle = theme.bgDark;
    pen.fillRect(0, 0, stage.clientWidth, stage.clientHeight);
    spots = [];
    pen.font = "11px ui-sans-serif,system-ui,sans-serif";
    if (!joints) {
      pen.fillStyle = theme.fgMuted;
      pen.textAlign = "center";
      pen.textBaseline = "middle";
      pen.fillText(EMPTY_LABEL, stage.clientWidth / 2, stage.clientHeight / 2);
      return;
    }
    const { places } = state();
    VIEWS.forEach((view, index) => {
      const at = framing(index);
      const seen = (place) => [at.middle[0] + dot(place, view.right) * at.scale, at.middle[1] - place[1] * at.scale];
      pen.save();
      pen.beginPath();
      pen.rect(at.left, 0, at.wide, stage.clientHeight);
      pen.clip();
      if (index) {
        pen.fillStyle = theme.borderLight;
        pen.fillRect(at.left, 0, 1, stage.clientHeight);
      }
      const ground = Math.min(...["leftFoot", "rightFoot", "leftToes", "rightToes"].map((bone) => joints.get(bone)?.rest[1] ?? Infinity));
      if (Number.isFinite(ground)) {
        pen.strokeStyle = theme.border;
        pen.beginPath();
        pen.moveTo(at.left + 8, seen([0, ground, 0])[1] + 5);
        pen.lineTo(at.left + at.wide - 8, seen([0, ground, 0])[1] + 5);
        pen.stroke();
      }
      pen.lineCap = "round";
      for (const joint of joints.values()) {
        const parent = places.get(joint.parent);
        if (!parent) continue;
        const [x0, y0] = seen(parent);
        const [x1, y1] = seen(places.get(joint.bone));
        // The figure's left and right are told apart where they cross.
        pen.strokeStyle = joint.bone.startsWith("left") ? theme.accent : joint.bone.startsWith("right") ? theme.warning : theme.fg;
        pen.globalAlpha = FINGER.test(joint.bone) ? 0.5 : 0.95;
        pen.lineWidth = FINGER.test(joint.bone) ? 1.5 : 4;
        pen.beginPath();
        pen.moveTo(x0, y0);
        pen.lineTo(x1, y1);
        pen.stroke();
      }
      pen.globalAlpha = 1;
      for (const joint of joints.values()) {
        if (FINGER.test(joint.bone)) continue;
        const [x, y] = seen(places.get(joint.bone));
        const lit = (held ?? over)?.bone === joint.bone;
        pen.beginPath();
        pen.arc(x, y, lit ? DOT * 1.6 : joint.bone === "hips" ? DOT * 1.5 : DOT, 0, Math.PI * 2);
        pen.fillStyle = lit ? theme.success : theme.bg;
        pen.fill();
        pen.lineWidth = 2;
        pen.strokeStyle = theme.fg;
        pen.stroke();
        spots.push({ x, y, bone: joint.bone, view: index });
      }
      pen.fillStyle = theme.fgMuted;
      pen.textAlign = "left";
      pen.textBaseline = "top";
      pen.fillText(view.name, at.left + 8, 6);
      pen.restore();
    });
  };

  const nearest = (point) => {
    let best = null;
    let far = GRAB;
    for (const spot of spots) {
      const away = Math.hypot(spot.x - point.x, spot.y - point.y);
      if (away < far) [best, far] = [spot, away];
    }
    return best;
  };

  /** The bone that turns when a joint is dragged. */
  const turning = (bone) => joints.get(bone)?.parent;

  const drag = (point) => {
    const view = VIEWS[held.view];
    const at = framing(held.view);
    if (held.bone === "hips") {
      const [name, sign] = view.slide;
      const dx = ((point.x - held.from.x) / at.scale) * sign;
      const dy = -(point.y - held.from.y) / at.scale;
      set(name, Math.round((held.start[name] + dx) * 1000) / 1000);
      set("hips_y", Math.round((held.start.hips_y + dy) * 1000) / 1000);
      return;
    }
    const bone = turning(held.bone);
    if (!bone) return;
    const { places, deltas } = state();
    const base = places.get(bone);
    const [px, py] = [at.middle[0] + dot(base, view.right) * at.scale, at.middle[1] - base[1] * at.scale];
    const now = Math.atan2(-(point.y - py), point.x - px);
    const tip = places.get(held.bone);
    const was = Math.atan2(tip[1] - base[1], dot(plus(tip, base, -1), view.right));
    // Up and right on the screen, turning left about the axis that points at the viewer.
    const spin = about(view.axis, now - was);
    const parent = joints.get(joints.get(bone).parent);
    const above = parent ? deltas.get(parent.bone) : NONE;
    const turns = parsed(widget("turns")?.value);
    turns.set(bone, toDegrees(product(undone(above), product(spin, deltas.get(bone)))));
    set("turns", written(turns));
  };

  stage.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || !joints) return;
    const point = elementPoint(stage, event);
    const spot = nearest(point);
    if (!spot) return;
    event.preventDefault();
    event.stopPropagation();
    held = { ...spot, from: point, start: Object.fromEntries(["hips_x", "hips_y", "hips_z"].map((name) => [name, read(name)])) };
    stage.setPointerCapture?.(event.pointerId);
    paint();
  });
  stage.addEventListener("pointermove", (event) => {
    if (!joints) return;
    const point = elementPoint(stage, event);
    if (held) {
      drag(point);
    } else {
      over = nearest(point);
      stage.style.cursor = over ? "grab" : "default";
      const bone = over && (over.bone === "hips" ? "hips" : turning(over.bone));
      told.textContent = bone ? (bone === "hips" && over.bone === "hips" ? "moves the hips" : `turns ${bone}`) : "drag a joint";
    }
    paint();
    node.setDirtyCanvas?.(true, false);
  });
  for (const name of ["pointerup", "pointercancel"]) {
    stage.addEventListener(name, () => {
      held = null;
      paint();
    });
  }
  stage.addEventListener("dblclick", (event) => {
    if (!joints) return;
    const spot = nearest(elementPoint(stage, event));
    if (!spot) return;
    event.preventDefault();
    event.stopPropagation();
    const turns = parsed(widget("turns")?.value);
    if (spot.bone !== "hips") turns.delete(turning(spot.bone));
    set("turns", written(turns));
    paint();
  });

  const stopRatio = watchSurfaceRatio(stage, () => paint());
  const stopTheme = onThemeChange(() => paint());
  const resize = typeof ResizeObserver === "function" ? new ResizeObserver(() => paint()) : null;
  resize?.observe(frame);
  for (const name of ["turns", "hips_x", "hips_y", "hips_z", "plant_feet"]) chainWidgetCallback(node, name, () => paint(), EXT_NAME);

  return {
    element: band,
    update(report) {
      joints = jointsOf(report) ?? joints;
      paint();
    },
    clear() {
      paint();
    },
    dispose() {
      disposed = true;
      try { stopRatio(); } catch (error) { /* the watcher is already gone */ }
      try { stopTheme(); } catch (error) { /* the listener is already gone */ }
      resize?.disconnect();
    },
  };
}

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_ID) return;
    const proto = nodeType.prototype;
    if (proto.__was_character_pose_wrapped) return;
    proto.__was_character_pose_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        const panel = createReportPanel(this, {
          className: "was-character-pose-panel",
          height: PANEL_HEIGHT,
          minWidth: PANEL_MIN_WIDTH,
          emptyLabel: EMPTY_LABEL,
          bodies: false,
          counts: false,
          logName: EXT_NAME,
          failure: "Failed to read the pose:",
          sketch: () => createFigureBand(this),
        });
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });
        boundTextBoxes(this);

        const originalOnRemoved = this.onRemoved;
        this.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          try {
            panel.dispose();
          } catch (error) {
            console.error(`[${EXT_NAME}] Failed to release the pose panel:`, error);
          }
          return removed;
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the pose panel:`, error);
      }
      return result;
    };
  },
});
