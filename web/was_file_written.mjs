/**
 * The report drawn on the nodes that write a file.
 *
 * Draws the file count and the write count as figures, and the folder, the format, the first
 * and last names and the bytes as rows.
 */

import { createCaptionGallery } from "./interface/caption_gallery.mjs";
import { createReportPanel } from "./interface/report_panel.mjs";
import { appendInterfaceWidget } from "./interface/widget.mjs";
import { registerExtension } from "./interface/loader.mjs";
import { settingOn } from "./interface/settings.mjs";

const EXT_NAME = "WASNodeSuite.FileWritten";
const SETTING_ID = "WAS.Files.ShowWritten";
const LOG_NAME = "WASNodeSuite.FileWritten";

// Every node in the pack that writes a file.
const NODES = [
  "Image Save",
  "Save Text File",
  "WASSaveDataset",
  "WASDNGSave",
  "WASEXRSave",
  "WASLayersSave",
  "Write to GIF",
  "Write to Video",
  "WASFastSaveAnimatedWEBP",
  "WASSaveAnimatedGIF",
  "Create Morph Image",
  "WASH3SaveClip",
  "WASSaveSVG",
];

// Height of the panel in node units: the summary line, the two figures, the five fact rows the
// report writes itself and the three a node adds, with nothing scrolling.
const PANEL_HEIGHT = 228;

// The node that draws its saved pictures in the panel, and the panel's height with them.
const GALLERY_NODE = "Image Save";
const GALLERY_PANEL_HEIGHT = 480;

// The widest name the report writes, which is what the fact column is opened at.
const LABEL_WIDTH = 78;

const EMPTY_LABEL = "run the node once to see what it wrote";

const UI_WIDGET_NAME = "was_file_written_ui";
const UI_WIDGET_TYPE = "was_file_written";

/**
 * Whether the report is drawn at all.
 *
 * @returns {boolean} True while the setting is on or cannot be read.
 */
function enabled() {
  return settingOn(SETTING_ID, true, EXT_NAME);
}

registerExtension({
  name: EXT_NAME,
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODES.includes(nodeData?.name)) return;

    const proto = nodeType.prototype;
    // Definitions are registered again on a refresh, which would otherwise append a second
    // panel to every node of this type.
    if (proto.__was_file_written_wrapped) return;
    proto.__was_file_written_wrapped = true;
    const gallery = nodeData.name === GALLERY_NODE;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      if (!enabled()) return result;
      try {
        const panel = createReportPanel(this, {
          className: "was-file-written",
          height: gallery ? GALLERY_PANEL_HEIGHT : PANEL_HEIGHT,
          ...(gallery ? { sketch: () => createCaptionGallery(this) } : {}),
          labelWidth: LABEL_WIDTH,
          emptyLabel: EMPTY_LABEL,
          logName: LOG_NAME,
          failure: "Failed to read the file report:",
        });
        appendInterfaceWidget(this, panel, { name: UI_WIDGET_NAME, type: UI_WIDGET_TYPE });

        const originalOnRemoved = this.onRemoved;
        this.onRemoved = function (...args) {
          const removed = originalOnRemoved?.apply(this, args);
          try {
            panel.dispose();
          } catch (error) {
            console.error(`[${EXT_NAME}] Failed to release the file report:`, error);
          }
          return removed;
        };
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to build the file report:`, error);
      }
      return result;
    };
  },
});
