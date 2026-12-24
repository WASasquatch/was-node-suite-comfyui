/**
 * Saved v2 widget values, put back on the widget they were written for: earlier widget orders,
 * former combos and sliders that are now checkboxes, and renamed options.
 */

import { migrateWidgetValues } from "./interface/widget_migration.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.WidgetMigration";

// MiniMax H3 Conditioning's row widgets, in the order each row took them.
const H3_ROW_FIELDS = [
  "prompt", "duration", "overlap", "continuity", "source", "header_footer", "model", "strength", "sound", "seed",
  "enabled",
];

/**
 * One earlier MiniMax H3 Conditioning widget order, from before `ref_min_edge`.
 *
 * @param {number} fields - How many of each row's widgets the layout held.
 * @param {boolean} refSize - Whether the layout holds `ref_image_size` after the rows.
 * @param {boolean} [loop] - Whether the layout holds `loop` after that.
 * @param {boolean} [cache] - Whether the layout ends on `cache_prompts`.
 * @param {boolean} [windows] - Whether the layout holds the context window widgets after `height`.
 * @returns {string[]} The widget names, in saved order.
 */
function h3Layout(fields, refSize, loop = false, cache = false, windows = false) {
  return [
    "mode", "aspect_ratio", "megapixels", "width", "height",
    ...(windows ? ["context_windows", "context_length", "context_overlap"] : []),
    "prompt_header", "prompt_footer",
    ...Array.from({ length: 24 }, (unused, index) =>
      H3_ROW_FIELDS.slice(0, fields).map((field) => `${field}_${index + 1}`)).flat(),
    ...(refSize ? ["ref_image_size"] : []),
    ...(loop ? ["loop"] : []),
    ...(cache ? ["cache_prompts"] : []),
  ];
}

// The Tiled Captioned samplers' `tiling: manual` and `affine: on` widgets, as their groups hold them.
const TILED_TILING = ["tiling.tile_width", "tiling.tile_height", "tiling.overlap"];
const TILED_AFFINE = [
  "affine.affine_interval", "affine.max_scale", "affine.max_bias", "affine.pattern", "affine.affine_seed",
  "affine.affine_seed_increment", "affine.temporal_mode", "affine.affine_space", "affine.affine_acts_on",
];

/**
 * A Tiled Captioned sampler's widget orders from before `affine_keep_colour`, its affine group open.
 *
 * @param {string[]} lead - The widgets ahead of `tiling`.
 * @returns {string[][]} The order with tiling `auto`, then with tiling `manual`.
 */
function tiledLayouts(lead) {
  return [false, true].map((manual) => [
    ...lead, "tiling", ...(manual ? TILED_TILING : []), "affine", ...TILED_AFFINE,
    "prompt", "style", "system_prompt",
  ]);
}

// LiteCa Feature Cache's widgets before its advanced inputs were reordered.
const LITECA_ORDER = [
  "settings", "gate_rank", "warmup_steps", "refresh_interval", "max_order", "forecast", "correction",
  "anchor_steps", "rank_policy", "rank_tolerance", "rank_scope", "basis_scope", "stream_ranks", "ridge",
  "bound_low", "bound_high", "fit_min_gap", "ema_alpha", "cache_precision", "cache_device", "schedule",
  "threshold",
];

// LiteCa Feature Cache's widgets before start_percent and end_percent, advanced inputs reordered.
const LITECA_SPEED_ORDER = [
  "settings", "gate_rank", "warmup_steps", "refresh_interval", "max_order", "forecast", "correction",
  "anchor_steps", "schedule", "threshold", "cache_device", "cache_precision", "rank_policy", "rank_tolerance",
  "rank_scope", "basis_scope", "stream_ranks", "ridge", "bound_low", "bound_high", "fit_min_gap", "ema_alpha",
  "capture_device",
];

// Node id -> the widgets an earlier save's `widgets_values` holds, in the order it holds them. Read
// left to right against the node's current widgets: anything the node has that is not named here
// is new, and takes its default rather than a value that was meant for the widget before it. A
// `{names, when}` layout is read only when `when` holds for the saved array.
const V2_WIDGET_ORDER = {
  // The Tiled Captioned samplers' affine group gained `affine_keep_colour`. A save made with the
  // group open puts its prompt, style and system prompt back on those widgets.
  // `control_after_generate` rides on `seed`, and the migration adds it after `seed` itself.
  "WASTiledCaptionedKSampler": tiledLayouts([
    "upscale_by", "seed", "steps", "cfg", "sampler_name", "scheduler", "denoise",
  ]),
  "WASTiledCaptionedCustomSampler": tiledLayouts(["upscale_by"]),
  // Three Custom Material took a typed body before it took a module file. The saved body is
  // dropped rather than landing on the module menu.
  "WASThreeCustomMaterial": ["javascript", "module"],
  "WASImageGradientMapNative": ["flip_left_right"],
  // Resolution Selector (Advanced) took the shape's orientation from a widget of its own, and
  // later took no realworld_mp. A save holding portrait opens on the landscape entry of the same
  // shape, and a save with no realworld_mp opens with it off.
  "WASResolutionSelector": [
    {
      names: ["aspect_ratio", "orientation", "size_by", "size", "multiple_of", "megapixels"],
      when: (saved) => ["landscape", "portrait", "square"].includes(saved[1]),
    },
    ["aspect_ratio", "size_by", "size", "megapixels", "multiple_of"],
  ],
  // Multiline Text Lists took a `precompile_list` switch before `precompile` was a combine mode.
  // The switch's value is dropped and `num_items` takes its own.
  "WASStringList": [
    ["lines", "skip_blank_lines", "skip_comment_lines", "seed", "combine", "join_with", "precompile_list", "num_items"],
  ],
  // Film Grain's v2 settings name no current widget, so a v2 save opens on the defaults.
  "Image Film Grain": ["density", "intensity", "highlights", "supersample_factor"],
  "Image SSAO (Ambient Occlusion)": [
    "strength",
    "radius",
    "ao_blur",
    "specular_threshold",
    "enable_specular_masking",
    "tile_size",
  ],
  "Load Image Batch": [
    "mode",
    "seed",
    "index",
    "label",
    "path",
    "pattern",
    "allow_RGBA_output",
    "filename_text_extension",
  ],
  "Save Text File": [
    "path",
    "filename_prefix",
    "filename_delimiter",
    "filename_number_padding",
    "file_extension",
    "encoding",
    "filename_suffix",
  ],
  "Text Add Token by Input": ["print_current_tokens"],
  "Text Dictionary New": [
    "key_1", "value_1", "key_2", "value_2", "key_3", "value_3", "key_4", "value_4",
    "key_5", "value_5", "key_6", "value_6", "key_7", "value_7", "key_8", "value_8",
    "list_values",
  ],
  "Text Compare": ["mode", "tolerance"],
  "Text Find": ["substring", "pattern"],
  "Text Find and Replace by Dictionary": ["replacement_key", "seed"],
  "Text Random Line": ["seed"],
  "Text Shuffle": ["separator", "seed"],
  "Text Sort": ["separator"],
  "Text String Truncate": ["truncate_by", "truncate_from", "truncate_to"],
  // CNS Model Patch replaced its manual widgets with the published allocation's own knobs.
  WASCNSModelPatch: ["mode", "strength", "bands", "slope", "start", "end"],
  "Text to Console": ["label"],
  // MiniMax H3 Conditioning gained a continuity menu on each row, after that row's overlap,
  // then a source, a header and footer menu, a model menu, then a hold, a sound and a seed,
  // then an on switch after each row's seed, then cache_prompts at the end, then
  // context_windows, context_length and context_overlap after height, then ref_min_edge after
  // ref_image_size. One earlier order per layout a save may hold.
  WASMiniMaxH3Conditioning: [
    h3Layout(3, false),
    h3Layout(4, false),
    h3Layout(4, true),
    h3Layout(5, true),
    h3Layout(6, true),
    h3Layout(7, true),
    h3Layout(10, true, true),
    h3Layout(11, true, true),
    h3Layout(11, true, true, true),
    h3Layout(11, true, true, true, true),
  ],
  // LiteCa Feature Cache before its advanced inputs were reordered, with and without the host schedule,
  // and before start_percent and end_percent joined the speed.
  WASLiteCa: [
    { names: LITECA_ORDER, when: (saved) => ["global", "per_stream"].includes(saved[10]) },
    LITECA_ORDER.slice(0, 20),
    LITECA_SPEED_ORDER,
    LITECA_SPEED_ORDER.slice(0, 22),
  ],
};

// Node id -> widgets that took the strings "false" and "true" before becoming a checkbox. A
// saved "false" is truthy, so it would arrive ticked without this.
const V2_BOOLEAN_WIDGETS = {
  "Create Grid Image": ["include_subfolders"],
  "Image Canny Filter": ["enable_threshold"],
  "Image Dragan Photography Filter": ["colorize"],
  "Image Filter Adjustments": ["detail_enhance"],
  "WASImageGradientMapNative": ["flip_left_right"],
  "Image High Pass Filter": ["color_output", "neutral_background"],
  "Image Load": ["RGBA", "filename_text_extension"],
  "Image Padding": ["feather_second_pass"],
  "Image Pixelate": ["dither", "reverse_palette"],
  "Image Resize": ["supersample"],
  "Image SSAO (Ambient Occlusion)": ["enable_specular_masking"],
  "Image SSDO (Direct Occlusion)": ["colored_occlusion"],
  "Image Save": [
    "filename_number_start",
    "optimize_image",
    "lossless_webp",
    { name: "overwrite_mode", on: "prefix_as_filename" },
    "show_history",
    "show_history_by_prefix",
    "embed_workflow",
  ],
  "Image Seamless Texture": ["tiled"],
  "Image Voronoi Noise Filter": ["flat", "RGB_output"],
  "Latent Upscale by Factor (WAS)": ["align"],
  "Load Image Batch": ["allow_RGBA_output", "filename_text_extension"],
  "MiDaS Depth Approximation": ["use_cpu", "invert_depth"],
  "MiDaS Mask Image": ["use_cpu", "threshold"],
  "Text Add Token by Input": ["print_current_tokens"],
  "Text Add Tokens": ["print_current_tokens"],
  "Text Concatenate": ["clean_whitespace"],
};

// Node id -> widgets that took a number from 0 to 1 before becoming a checkbox, read as ticked
// above 0.5. A saved 0.3 is truthy, so it would arrive ticked without this.
const V2_NUMBER_BOOLEAN_WIDGETS = {
  "Logic Boolean": ["boolean"],
};

// Continuity menus on the H3 nodes, and the options each once offered under another name.
const H3_CONTINUITY_RENAMED = { reference: "reference (video)" };

// Node id -> `[widget names, {saved option: current option}]` for combos whose options were renamed.
const RENAMED_OPTIONS = {
  WASH3ExtendWindow: [["continuity"], H3_CONTINUITY_RENAMED],
  // Three Load Model's `centre` checkbox became the `origin` menu in the same place.
  WASThreeLoadModel: [["origin"], { true: "centre", false: "as saved" }],
  WASStringList: [["combine"], { "line by line": "precompile" }],
  // Image Save's `show_previews` switch became the `gallery` menu in the same place.
  "Image Save": [["gallery"], { true: "node gallery", false: "interface gallery" }],
  WASMiniMaxH3Conditioning: [
    Array.from({ length: 24 }, (unused, index) => `continuity_${index + 1}`),
    { ...H3_CONTINUITY_RENAMED, "as set": "carry" },
  ],
  WASRembgModelLoader: [
    ["model"],
    {
      "BiRefNet General": "birefnet/General.safetensors",
      "BiRefNet General HR": "birefnet/General-HR.safetensors",
      "BiRefNet General Dynamic": "birefnet/General-dynamic.safetensors",
      "BiRefNet General 512": "birefnet/General-reso_512.safetensors",
      "BiRefNet Portrait": "birefnet/Portrait.safetensors",
      "BiRefNet Matting HR": "birefnet/Matting-HR.safetensors",
      "BiRefNet Fine Detail": "birefnet/DIS.safetensors",
      "BiRefNet Fine Detail Extended": "birefnet/DIS-TR_TEs.safetensors",
      "BiRefNet Camouflage": "birefnet/COD.safetensors",
      "BiRefNet Salient Object": "birefnet/HRSOD.safetensors",
      BEN2: "ben2/ben2-base.safetensors",
    },
  ],
  // LiteCa Feature Cache's `model preset` became the speeds, and its caches moved off the GPU.
  WASLiteCa: [["settings", "cache_device"], { "model preset": "balanced", gpu: "system memory" }],
};

// Node id -> a function rewriting a save in place before the node builds its widgets from it.
const REWRITTEN_SAVES = {
  WASH3SparseAttention: rewriteSparkSave,
};

/**
 * Open an H3 Sparse Attention save made with the `spark` method on `spark-attn`, its settings
 * and a `triton` kernel kept.
 *
 * @param {object} info - The serialised node, rewritten in place.
 * @returns {void}
 */
function rewriteSparkSave(info) {
  const saved = info?.widgets_values;
  if (!Array.isArray(saved) || saved[0] !== "spark") return;
  // `spark` held keep_percent and replan_every under it, then kernel as well.
  const held = ["auto", "triton", "comfy_kitchen"].includes(saved[3]) ? 3 : 2;
  const kernel = saved[3] === "triton" ? "triton" : "comfy_kitchen";
  const keep = Number.isFinite(Number(saved[1])) ? Number(saved[1]) : 20.0;
  info.widgets_values = ["spark-attn", keep, ...saved.slice(1 + held), kernel];
  const named = info.widgets_values_named;
  if (named && typeof named === "object" && !Array.isArray(named)) {
    const rest = Object.entries(named).filter(([name]) => name !== "method" && !name.startsWith("method."));
    info.widgets_values_named = {
      method: "spark-attn", "method.keep_percent": keep, ...Object.fromEntries(rest), kernel,
    };
  }
}

/**
 * Put a renamed option's current name on each combo still holding the old one.
 *
 * @param {object} node - The node being configured.
 * @param {[string[], Object<string, string>]} entry - Widget names and the renames.
 * @returns {void}
 */
function renameOptions(node, [names, renamed]) {
  for (const widget of node.widgets ?? []) {
    if (!names.includes(widget?.name)) continue;
    if (Object.hasOwn(renamed, widget.value)) widget.value = renamed[widget.value];
  }
}

/**
 * Whether a widget is a checkbox.
 *
 * @param {object} widget - The widget.
 * @returns {boolean} True for a toggle widget.
 */
function isToggle(widget) {
  return Boolean(widget) && (widget.type === "toggle" || widget.type === "boolean")
    && !Array.isArray(widget.options?.values);
}

/**
 * Read the saved strings of a node's former combo widgets back as booleans.
 *
 * @param {object} node - The node being configured.
 * @param {(string|{name: string, on: string})[]} entries - The widgets to coerce.
 * @returns {void}
 */
function coerceBooleans(node, entries) {
  // A bare name ticked on "true"; a `{name, on}` pair names the string that stood for ticked.
  for (const entry of entries) {
    const name = typeof entry === "string" ? entry : entry.name;
    const ticked = (typeof entry === "string" ? "true" : entry.on).toLowerCase();
    const widget = (node.widgets ?? []).find((candidate) => candidate.name === name);
    if (isToggle(widget) && typeof widget.value === "string") widget.value = widget.value.toLowerCase() === ticked;
  }
}

/**
 * Read the saved numbers of a node's former 0 to 1 sliders back as booleans.
 *
 * @param {object} node - The node being configured.
 * @param {string[]} names - The widgets to coerce.
 * @returns {void}
 */
function numbersToBooleans(node, names) {
  for (const widget of node.widgets ?? []) {
    if (names.includes(widget?.name) && isToggle(widget) && typeof widget.value === "number") {
      widget.value = widget.value > 0.5;
    }
  }
}

registerExtension({
  name: EXT_NAME,

  beforeRegisterNodeDef(nodeType, nodeData) {
    const order = V2_WIDGET_ORDER[nodeData?.name];
    const booleans = V2_BOOLEAN_WIDGETS[nodeData?.name];
    const numbers = V2_NUMBER_BOOLEAN_WIDGETS[nodeData?.name];
    const renamed = RENAMED_OPTIONS[nodeData?.name];
    const rewrite = REWRITTEN_SAVES[nodeData?.name];
    if (!order && !booleans && !numbers && !renamed && !rewrite) return;

    const proto = nodeType.prototype;
    // Definitions are registered again on a refresh, which would otherwise wrap `onConfigure`
    // twice and migrate an already migrated array a second time.
    if (proto.__was_widget_migration_wrapped) return;
    proto.__was_widget_migration_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        if (order) migrateWidgetValues(this, order);
        if (rewrite) {
          const originalConfigure = this.configure;
          this.configure = function (info, ...rest) {
            rewrite(info);
            return originalConfigure.apply(this, [info, ...rest]);
          };
        }
        if (booleans || numbers || renamed) {
          const originalOnConfigure = this.onConfigure;
          this.onConfigure = function (...args) {
            const configured = originalOnConfigure?.apply(this, args);
            if (booleans) coerceBooleans(this, booleans);
            if (numbers) numbersToBooleans(this, numbers);
            if (renamed) renameOptions(this, renamed);
            return configured;
          };
        }
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to arm ${nodeData.name}'s migration:`, error);
      }
      return result;
    };
  },
});
