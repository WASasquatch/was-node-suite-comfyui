/**
 * What a 3D node made of the model, drawn on the mesh, model and character nodes.
 *
 * Figures: parts, vertices, triangles, quads, joints, height. Rows: the node's own numbers and
 * the model's before it. Facts below.
 */

import { createPictureBand } from "./interface/picture_band.mjs";
import { createReportPanel } from "./interface/report_panel.mjs";
import { appendInterfaceWidget } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.Model3DReport";

// The nodes that publish a model's figures after a run.
const NODES = [
  "WASModel3DLoad",
  "WASModel3DSave",
  "WASModel3DMeta",
  "WASModel3DParts",
  "WASModel3DTransform",
  "WASModel3DMerge",
  "WASModel3DMaterial",
  "WASMeshDecimate",
  "WASMeshRemesh",
  "WASMeshSmooth",
  "WASMeshSubdivide",
  "WASMeshRetopology",
  "WASMeshClean",
  "WASMeshSymmetrize",
  "WASMeshCut",
  "WASMeshInspect",
  "WASMeshUnwrap",
  "WASProceduralMesh",
  "WASMeshShape",
  "WASMeshExtrude",
  "WASMeshLathe",
  "WASMeshSweep",
  "WASMeshBoolean",
  "WASMeshDisplace",
  "WASMeshPaint",
  "WASMeshArray",
  "WASMeshScatter",
  "WASMeshAnchor",
  "WASMeshAttach",
  "WASCharacterMannequin",
  "WASCharacterMotion",
  "WASCharacterLipSync",
  "WASMeshHair",
  "WASMeshCloth",
  "WASMeshShatter",
  "WASMeshRigidBodies",
  "WASMeshBakeTextures",
  "WASCharacterAssemble",
  "WASCharacterRig",
  "WASCharacterSprings",
  "WASCharacterNeckJoin",
  "WASMeshRenderViews",
  "WASMeshProjectViews",
];

// The nodes that draw a picture under their figures, and the word drawn under it.
const PICTURES = {
  WASMeshRenderViews: "views",
  WASMeshProjectViews: "texture",
  WASMeshAnchor: "click to place it",
  WASCharacterLipSync: "sounds and mouth",
};

// The nodes whose picture is clicked, and the inputs a click sets from 0 to 1 across and up.
const PICKED = {
  WASMeshAnchor: ["across", "up"],
};

/**
 * A picture band whose picture is clicked to set two of the node's inputs.
 *
 * @param {object} node - The node the band is on.
 * @param {object} options - What `createPictureBand` takes.
 * @param {string[]} names - The inputs set, across then up.
 * @returns {object} The band.
 */
function createPickedBand(node, options, names) {
  const find = (name) => node.widgets?.find((widget) => widget?.name === name);
  let place = null;
  const band = createPictureBand(node, {
    ...options,
    overlay(pen, box) {
      place = box;
      const [across, up] = names.map((name) => Number(find(name)?.value));
      if (!Number.isFinite(across) || !Number.isFinite(up)) return;
      const x = box.x + across * box.width;
      const y = box.y + (1 - up) * box.height;
      const reach = 9 * (box.ratio || 1);
      pen.save();
      pen.lineWidth = 2 * (box.ratio || 1);
      for (const [color, grow] of [["rgba(0,0,0,0.7)", 1.5], ["#ffffff", 0]]) {
        pen.strokeStyle = color;
        pen.beginPath();
        pen.arc(x, y, reach + grow * (box.ratio || 1), 0, Math.PI * 2);
        pen.stroke();
      }
      pen.restore();
    },
  });
  const stage = band.element.querySelector("canvas");
  stage.style.cursor = "crosshair";
  let held = false;
  const pick = (event) => {
    if (!place?.width || !place?.height) return;
    const edge = stage.getBoundingClientRect();
    if (!edge.width || !edge.height) return;
    const x = ((event.clientX - edge.left) / edge.width) * stage.width;
    const y = ((event.clientY - edge.top) / edge.height) * stage.height;
    const shares = [(x - place.x) / place.width, 1 - (y - place.y) / place.height];
    names.forEach((name, index) => {
      const widget = find(name);
      if (!widget) return;
      const value = Math.round(Math.min(1, Math.max(0, shares[index])) * 1000) / 1000;
      widget.value = value;
      widget.callback?.(value, null, node);
    });
    band.update();
    node.setDirtyCanvas?.(true, true);
  };
  stage.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    held = true;
    stage.setPointerCapture?.(event.pointerId);
    pick(event);
  });
  stage.addEventListener("pointermove", (event) => {
    if (held) pick(event);
  });
  for (const name of ["pointerup", "pointercancel"]) {
    stage.addEventListener(name, () => {
      held = false;
    });
  }
  return band;
}

// Height of the panel in node units when it carries a picture, and of the picture in CSS pixels.
const PICTURE_PANEL_HEIGHT = 460;
const PICTURE_HEIGHT = 180;

// Height of the panel in node units: the summary, eight figures, eight rows and the facts.
const PANEL_HEIGHT = 300;

// The narrowest the summary line stays readable in.
const PANEL_MIN_WIDTH = 260;

// The widest row name the nodes write, which is what the name column is opened at.
const LABEL_WIDTH = 110;

const EMPTY_LABEL = "run the node to see the model's figures";

const UI_WIDGET_NAME = "was_model3d_report_ui";
const UI_WIDGET_TYPE = "was_model3d_report";

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODES.includes(nodeData?.name)) return;

    const proto = nodeType.prototype;
    // Definitions are registered again on a refresh, which would otherwise append a second
    // panel to every node of this type.
    if (proto.__was_model3d_report_wrapped) return;
    proto.__was_model3d_report_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        const picture = PICTURES[nodeData.name];
        const panel = createReportPanel(this, {
          className: "was-model3d-report",
          height: picture ? PICTURE_PANEL_HEIGHT : PANEL_HEIGHT,
          minWidth: PANEL_MIN_WIDTH,
          labelWidth: LABEL_WIDTH,
          emptyLabel: EMPTY_LABEL,
          logName: EXT_NAME,
          failure: "Failed to read the 3D report:",
          sketch: picture
            ? () => (PICKED[nodeData.name]
              ? createPickedBand(this, { label: picture, height: PICTURE_HEIGHT }, PICKED[nodeData.name])
              : createPictureBand(this, { label: picture, height: PICTURE_HEIGHT }))
            : undefined,
        });
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });

        const originalOnRemoved = this.onRemoved;
        this.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          try {
            panel.dispose();
          } catch (error) {
            console.error(`[${EXT_NAME}] Failed to release the 3D report:`, error);
          }
          return removed;
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the 3D report:`, error);
      }
      return result;
    };
  },
});
