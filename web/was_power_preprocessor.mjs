/**
 * Drawing only the settings and models the chosen preprocessor reads, on Power Preprocessor,
 * and wiring the transformer and naming the files `Marigold v2` and `Comfy Tatami` read when one
 * is chosen.
 */
// Every setting is saved and sent whether it is drawn or not.

import { app } from "../../scripts/app.js";
import { clearSpot, inputLink, slotOf } from "./interface/h3_asset_chain.mjs";
import { withGraphChange } from "./interface/region.mjs";
import { foldedOnPlacing, startingInput } from "./interface/node_preview.mjs";
import { foldedByRelevance, refreshRelevantWidgets, watchRelevantWidgets } from "./interface/relevant_widgets.mjs";
import { growSockets } from "./interface/grow_sockets.mjs";
import { setWidgetHidden } from "./interface/visibility.mjs";
import { registerExtension } from "./interface/loader.mjs";

const EXT_NAME = "WASNodeSuite.PowerPreprocessorUI";
const NODE_NAME = "WASPowerPreprocessor";
const SETTING_ID = "WAS.PowerPreprocessor.HideIrrelevant";

const CONTROL_WIDGET = "preprocessor";

const CUT = (label, start) => ({ label, min: 0, max: 255, start, step: 1, precision: 0 });
// Name of the control widget the frontend draws under a seed.
const SEED_CONTROL = "fixed";
const SEED_PAIR = {
  seed: { label: "seed", min: 0, max: 0xffffffffffffffff, start: 0, step: 1, precision: 0 },
  [SEED_CONTROL]: { label: SEED_CONTROL },
};
const TILE = {
  tile: { label: "tile", min: 0, max: 4096, start: 0, step: 64, precision: 0 },
};
const INTRINSIC_STEPS = {
  steps: { label: "steps", min: 1, max: 20, start: 4, step: 1, precision: 0 },
};
// The models read from the node's own inputs.
const MARIGOLD = "Marigold v2";
const TATAMI = "Comfy Tatami";
const WIRED_MODELS = [MARIGOLD, TATAMI];
const DEPTH = [
  "Depth Anything V2 Small", "Depth Anything V2 Base", "Depth Anything V2 Large",
  "DPT SwinV2 Tiny", "DPT Large", MARIGOLD,
];
const model = (values) => ({ model_name: { label: "model", values } });
// Read by every map of a surface.
const SEAMLESS = { seamless: { label: "seamless" } };

/** Preprocessor -> the shared widgets it reads, each under its label, bounds and models. */
// A widget no preprocessor lists is left alone, `resolution` among them.
const MODES = {
  canny_pyramid: {
    threshold_low: { label: "low_threshold", min: 1, max: 255, start: 100, step: 1, precision: 0 },
    threshold_high: CUT("high_threshold", 200),
  },
  lineart_simple: {
    radius: { label: "blur_radius", min: 0.5, max: 32.0, start: 6.0, step: 0.1, precision: 1 },
    threshold_low: { label: "noise_floor", min: 0, max: 64, start: 8, step: 1, precision: 0 },
  },
  scribble_xdog: {
    threshold_low: { label: "stroke_threshold", min: 1, max: 64, start: 32, step: 1, precision: 0 },
  },
  binary: { threshold_low: CUT("split_level", 100) },
  shuffle: SEED_PAIR,
  depth_map: { ...model(DEPTH), ...SEAMLESS },
  normal_map: {
    ...model([...DEPTH, TATAMI]),
    ...SEAMLESS,
    strength: { label: "relief", min: 0.5, max: 64.0, start: 16.0, step: 0.5, precision: 1 },
    radius: { label: "smoothing", min: 0, max: 8, start: 3, step: 1, precision: 0 },
  },
  openpose: {
    ...model(["ViTPose Base", "ViTPose Small", "ViTPose Wholebody"]),
    threshold_low: {
      label: "detection_threshold", min: 0.05, max: 0.95, start: 0.3, step: 0.05, precision: 2,
    },
  },
  animal_pose: {
    ...model(["ViTPose Animal"]),
    threshold_low: {
      label: "detection_threshold", min: 0.05, max: 0.95, start: 0.3, step: 0.05, precision: 2,
    },
  },
  ade20k_segments: model(["SegFormer B0 ADE20K", "SegFormer B2 ADE20K", "SegFormer B4 ADE20K"]),
  soft_edge: model(["HED Soft Edge", "PiDiNet Soft Edge", "TEED Soft Edge"]),
  lineart_model: model(["Lineart", "Lineart Coarse", "Lineart Anime", "Manga Line"]),
  denoise: { ...model(["SCUNet", "NAFNet SIDD width32", "NAFNet SIDD width64"]), ...TILE },
  low_light: { ...model([
    "DarkIR", "Retinexformer NTIRE", "Retinexformer LOL v1", "Retinexformer LOL v2 Real",
    "Retinexformer LOL v2 Synthetic", "Retinexformer FiveK", "Retinexformer Extreme Dark",
    "Retinexformer Dark Motion", "Retinexformer Indoor Night", "Retinexformer Outdoor Night",
    "HVI-CIDNet Generalization", "HVI-CIDNet FiveK", "HVI-CIDNet SICE",
    "HVI-CIDNet Extreme Dark",
  ]), ...TILE },
  albedo: {
    ...model(["Marigold IID Appearance", "Marigold IID Lighting", MARIGOLD, TATAMI]),
    ...INTRINSIC_STEPS,
    ...SEED_PAIR,
    ...SEAMLESS,
  },
  roughness: {
    ...model(["Marigold IID Appearance", TATAMI]), ...INTRINSIC_STEPS, ...SEED_PAIR, ...SEAMLESS,
  },
  metallicity: {
    ...model(["Marigold IID Appearance"]), ...INTRINSIC_STEPS, ...SEED_PAIR, ...SEAMLESS,
  },
  material: {
    ...model(["Marigold IID Appearance"]), ...INTRINSIC_STEPS, ...SEED_PAIR, ...SEAMLESS,
  },
  shading: { ...model(["Marigold IID Lighting"]), ...INTRINSIC_STEPS, ...SEED_PAIR, ...SEAMLESS },
  residual: { ...model(["Marigold IID Lighting"]), ...INTRINSIC_STEPS, ...SEED_PAIR, ...SEAMLESS },
  height_map: { ...model([TATAMI]), ...SEAMLESS },
  ambient_occlusion: { ...model([TATAMI]), ...SEAMLESS },
  anyline: {
    ...model(["AnyLine"]),
    threshold_low: { label: "speck_size", min: 1, max: 256, start: 36, step: 1, precision: 0 },
  },
  line_segments: {
    ...model(["MLSD Line Segments"]),
    threshold_low: {
      label: "score_threshold", min: 0.01, max: 0.4, start: 0.1, step: 0.01, precision: 2,
    },
    threshold_high: {
      label: "shortest_segment", min: 1, max: 60, start: 20, step: 1, precision: 0,
    },
  },
};

/**
 * Read whether irrelevant settings are hidden at all.
 *
 * @returns {boolean} True while the setting is on or cannot be read.
 */
function hidingEnabled() {
  try {
    const value = app?.extensionManager?.setting?.get?.(SETTING_ID);
    if (typeof value === "boolean") return value;
    const legacy = app?.ui?.settings?.getSettingValue?.(SETTING_ID, true);
    if (typeof legacy === "boolean") return legacy;
  } catch (error) {
    console.error(`[${EXT_NAME}] Failed to read ${SETTING_ID}:`, error);
  }
  return true;
}

// What the wired model reads.
const WIRED_INPUTS = ["model", "vae", "conditioning"];
const WIRED_WIDGETS = ["adapter_name", "vae_name", "conditioning_name"];
// What a wired model leaves unread.
const UNREAD_WIDGETS = ["steps", "seed", SEED_CONTROL, "strength", "radius"];
const MODEL_WIDGET = "model_name";

/**
 * Draw the wired model's own inputs only while that model is chosen.
 *
 * A socket carrying a link stays drawn whatever is chosen.
 *
 * @param {object} node - The node to lay out.
 * @returns {void}
 */
function wiredModelChosen(node) {
  const widgets = node.widgets || [];
  const chosen = widgets.find(widget => widget.name === MODEL_WIDGET)?.value;
  const question = widgets.find(widget => widget.name === CONTROL_WIDGET)?.value;
  // The question is read as well as the model.
  const offered = MODES[question]?.model_name?.values || [];
  return WIRED_MODELS.includes(chosen) && offered.includes(chosen);
}

/**
 * The widgets and wired-model sockets a newly placed node folds away.
 *
 * @param {object} definition - The node definition the frontend files.
 * @returns {{inputs: string[], widgets: string[]}} The names folded away.
 */
function foldedWhenPlaced(definition) {
  if (!hidingEnabled()) return { inputs: [], widgets: [] };
  const { widgets } = foldedByRelevance(definition, CONTROL_WIDGET, MODES);
  const offered = MODES[startingInput(definition, CONTROL_WIDGET)]?.model_name?.values || [];
  const named = startingInput(definition, MODEL_WIDGET);
  // A model the question does not offer is moved to the first it does.
  const chosen = offered.includes(named) ? named : offered[0];
  if (WIRED_MODELS.includes(chosen)) return { inputs: [], widgets: [...widgets, ...UNREAD_WIDGETS] };
  return { inputs: WIRED_INPUTS, widgets: [...widgets, ...WIRED_WIDGETS] };
}

/**
 * Draw the wired model's own widgets only while that model is chosen, and the settings it leaves
 * unread only while it is not.
 *
 * @param {object} node - The node to lay out.
 * @returns {void}
 */
function presentWiredWidget(node) {
  const wanted = wiredModelChosen(node);
  let moved = false;
  for (const name of WIRED_WIDGETS) {
    const widget = (node.widgets || []).find(entry => entry.name === name);
    moved = setWidgetHidden(widget, !wanted) || moved;
  }
  const question = widgetOf(node, CONTROL_WIDGET)?.value;
  for (const name of UNREAD_WIDGETS) {
    if (!MODES[question]?.[name]) continue;
    const widget = widgetOf(node, name);
    if (widget) moved = setWidgetHidden(widget, wanted) || moved;
  }
  if (moved) {
    node.setSize?.(node.computeSize());
    node.setDirtyCanvas?.(true, true);
  }
}

/**
 * Present the wired inputs now, and again whenever the model changes.
 *
 * @param {object} node - The node to govern.
 * @returns {void}
 */
function watchWiredInputs(node) {
  // One group, so the sockets appear together.
  const refit = growSockets(node, [WIRED_INPUTS], {
    exactCount: () => (wiredModelChosen(node) ? 1 : 0),
  });
  const present = () => {
    refit();
    presentWiredWidget(node);
  };
  // The question can change the model with it.
  for (const name of [MODEL_WIDGET, CONTROL_WIDGET]) {
    const widget = (node.widgets || []).find(entry => entry.name === name);
    if (!widget) continue;
    const previous = widget.callback;
    widget.callback = function callback(...args) {
      const answer = previous?.apply(this, args);
      present();
      return answer;
    };
  }
  present();
  return present;
}

// Load Diffusion Model, and the widget naming its file.
const LOADER_TYPE = "UNETLoader";
const LOADER_WIDGET = "unet_name";
const LOADER_FOLDER = "diffusion_models";
// The socket the transformer arrives on.
const TRANSFORMER_INPUT = "model";
// The transformer both wired models run on, and the stem every build of it starts with.
const TRANSFORMER = "qwen_image_edit_2509_int8_convrot.safetensors";
const TRANSFORMER_FAMILY = "qwen_image_edit_2509";
// Where the files are published, under the name of their models folder: the transformer and every
// `Marigold v2` file, and the `Comfy Tatami` adapters.
const PUBLISHED_AT = "https://huggingface.co/Comfy-Org/marigold-v2-0/resolve/main";
const TATAMI_AT = "https://huggingface.co/Comfy-Org/Comfy-Tatami/resolve/main";
// Space between a new loader and the node it feeds, in graph units.
const LOADER_GAP = 40;
// The file widgets' automatic entry.
const AUTOMATIC = "auto";
// Node modes that never run: muted and bypassed.
const IDLE_MODES = new Set([2, 4]);

/**
 * Wired model -> preprocessor -> its adapter's file stem and published file, and the task naming
 * its decoder and prompt embedding.
 */
const WIRED_MAPS = {
  [MARIGOLD]: {
    depth_map: {
      task: "depth", stem: "marigold_v2_depth", file: "marigold_v2_depth_log_stage2.safetensors",
    },
    normal_map: {
      task: "normals", stem: "marigold_v2_normals", file: "marigold_v2_normals.safetensors",
    },
    albedo: { task: "albedo", stem: "marigold_v2_albedo", file: "marigold_v2_albedo.safetensors" },
  },
  [TATAMI]: {
    normal_map: {
      task: "normals", stem: "comfy_tatami_normal", file: "comfy_tatami_normal.safetensors",
    },
    albedo: {
      task: "albedo", stem: "comfy_tatami_basecolor", file: "comfy_tatami_basecolor.safetensors",
    },
    roughness: {
      task: "albedo", stem: "comfy_tatami_roughness", file: "comfy_tatami_roughness.safetensors",
    },
    height_map: {
      task: "depth", stem: "comfy_tatami_height", file: "comfy_tatami_height.safetensors",
    },
    ambient_occlusion: {
      task: "depth", stem: "comfy_tatami_ao", file: "comfy_tatami_ao.safetensors",
    },
  },
};

/** Task -> the decoder it is read through and the prompt embedding it is conditioned on. */
const DECODERS = {
  depth: "marigold_v2_depth_log_stage2_vae.safetensors",
  normals: "marigold_v2_normals_vae.safetensors",
  albedo: "marigold_v2_albedo_vae.safetensors",
};
const EMBEDDINGS = {
  depth: "marigold_v2_depth_conditioning.safetensors",
  normals: "marigold_v2_normals_conditioning.safetensors",
  albedo: "marigold_v2_albedo_conditioning.safetensors",
};

/**
 * File widget -> its models folder, every published file it can name, a map's own file, and how
 * that file is recognised in the folder.
 */
const WIRED_FILES = {
  adapter_name: {
    folder: "loras",
    published: Object.values(WIRED_MAPS).flatMap((maps) => Object.values(maps).map((map) => map.file)),
    own: (map) => map.file,
    matches: (stem, map) => stem === map.stem || stem.startsWith(`${map.stem}_`),
  },
  vae_name: {
    folder: "vae",
    published: Object.values(DECODERS),
    own: (map) => DECODERS[map.task],
    matches: (stem, map) => stem.startsWith(`marigold_v2_${map.task}`),
  },
  conditioning_name: {
    folder: "embeddings",
    published: Object.values(EMBEDDINGS),
    own: (map) => EMBEDDINGS[map.task],
    matches: (stem, map) => stem === `marigold_v2_${map.task}_conditioning`,
  },
};

// The working size `Comfy Tatami` was trained at, and the node's own starting size.
const RESOLUTION_WIDGET = "resolution";
const TATAMI_RESOLUTION = 1024;
const STARTING_RESOLUTION = 512;

/** Node -> the model its files and resolution were last set for. */
const FOLLOWED = new WeakMap();

/**
 * A file name without its folders.
 *
 * @param {*} name - A menu entry, folders separated by either slash.
 * @returns {string} The last part.
 */
function baseOf(name) {
  return String(name ?? "").replace(/\\/g, "/").split("/").pop();
}

/**
 * A file name without its folders or its extension.
 *
 * @param {*} name - A menu entry.
 * @returns {string} The stem.
 */
function stemOf(name) {
  const text = String(name ?? "");
  const dot = text.lastIndexOf(".");
  return baseOf(dot === -1 ? text : text.slice(0, dot));
}

/**
 * A node's widget by name.
 *
 * @param {object} node - The node.
 * @param {string} name - The widget's name.
 * @returns {object|undefined} The widget.
 */
function widgetOf(node, name) {
  return (node?.widgets ?? []).find((widget) => widget.name === name);
}

/**
 * The entries a combo widget offers.
 *
 * @param {object} widget - The widget.
 * @returns {string[]} Its options, or none.
 */
function optionsOf(widget) {
  const values = widget?.options?.values;
  const listed = typeof values === "function" ? values(widget) : values;
  return Array.isArray(listed) ? listed : [];
}

/**
 * The map a wired model is reading, when one is chosen.
 *
 * @param {object} node - A Power Preprocessor.
 * @returns {object|null} An entry of `WIRED_MAPS`, or null.
 */
function wiredMap(node) {
  const maps = WIRED_MAPS[widgetOf(node, MODEL_WIDGET)?.value];
  return maps?.[widgetOf(node, CONTROL_WIDGET)?.value] ?? null;
}

/**
 * Whether a file name is a build of the transformer the wired models run on.
 *
 * @param {*} name - A menu entry.
 * @returns {boolean} True for any `qwen_image_edit_2509` file.
 */
function transformerBuild(name) {
  return stemOf(name).toLowerCase().startsWith(TRANSFORMER_FAMILY);
}

/**
 * One link of a graph, by id.
 *
 * @param {object} graph - The graph.
 * @param {number} id - The link's id.
 * @returns {object|null} The link.
 */
function linkOf(graph, id) {
  const links = graph?.links;
  return (links instanceof Map ? links.get(id) : links?.[id]) ?? null;
}

/**
 * A Load Diffusion Model already in the graph on a build of the transformer.
 *
 * @param {object} node - The Power Preprocessor to feed.
 * @returns {object|null} One already feeding a Power Preprocessor, else the nearest, else null.
 */
function existingLoader(node) {
  const graph = node.graph;
  const loaders = (graph?._nodes ?? graph?.nodes ?? []).filter((other) =>
    other?.type === LOADER_TYPE
    && !IDLE_MODES.has(other.mode)
    && transformerBuild(widgetOf(other, LOADER_WIDGET)?.value));
  const feeding = loaders.find((loader) => (loader.outputs?.[0]?.links ?? []).some((id) =>
    graph.getNodeById?.(linkOf(graph, id)?.target_id)?.type === NODE_NAME));
  if (feeding) return feeding;
  const distance = (other) => Math.hypot(other.pos[0] - node.pos[0], other.pos[1] - node.pos[1]);
  return loaders.sort((a, b) => distance(a) - distance(b))[0] ?? null;
}

/**
 * Add a Load Diffusion Model on the transformer, left of the node, clear of other nodes.
 *
 * @param {object} node - The Power Preprocessor it feeds.
 * @returns {{loader: object, missing: boolean}} The new node, and whether the file it names is
 *   absent from the folder.
 * @throws {Error} Load Diffusion Model is not registered.
 */
function addLoader(node) {
  const loader = window.LiteGraph?.createNode?.(LOADER_TYPE);
  if (!loader) throw new Error("Load Diffusion Model is not registered on this server");
  const widget = widgetOf(loader, LOADER_WIDGET);
  const offered = optionsOf(widget);
  const found = offered.find((option) => baseOf(option) === TRANSFORMER)
    ?? offered.find(transformerBuild);
  if (widget) widget.value = found ?? TRANSFORMER;
  if (!found) {
    // Read by the frontend's missing-model list, which offers the download.
    loader.properties = {
      ...(loader.properties ?? {}),
      models: [{ name: TRANSFORMER, url: `${PUBLISHED_AT}/${LOADER_FOLDER}/${TRANSFORMER}`, directory: LOADER_FOLDER }],
    };
  }
  const width = loader.computeSize?.()?.[0] ?? loader.size?.[0] ?? 0;
  loader.pos = clearSpot(node.graph, loader, [node.pos[0] - width - LOADER_GAP, node.pos[1]]);
  node.graph.add(loader);
  return { loader, missing: !found };
}

/**
 * Wire a transformer into the node, reusing a loader already in the graph.
 *
 * @param {object} node - A Power Preprocessor with a wired model chosen.
 * @returns {boolean} True where a loader was added naming a file the folder lacks.
 */
function wireTransformer(node) {
  const slot = slotOf(node, TRANSFORMER_INPUT);
  if (slot < 0 || inputLink(node, slot)) return false;
  let loader = existingLoader(node);
  let missing = false;
  if (!loader) ({ loader, missing } = addLoader(node));
  loader.connect(0, node, slot);
  return missing;
}

/**
 * Take a transformer loader's link off the node once no wired model is chosen.
 *
 * @param {object} node - A Power Preprocessor.
 * @returns {boolean} True where a link was removed. Anything other than a Load Diffusion Model
 *   on the transformer stays wired.
 */
function unwireTransformer(node) {
  const slot = slotOf(node, TRANSFORMER_INPUT);
  const link = inputLink(node, slot);
  if (!link) return false;
  const source = node.graph?.getNodeById?.(link.origin_id);
  if (source?.type !== LOADER_TYPE || !transformerBuild(widgetOf(source, LOADER_WIDGET)?.value)) {
    return false;
  }
  node.disconnectInput(slot);
  return true;
}

/**
 * Point each file widget on `auto` or a published file at the map's own, or name the absent file.
 *
 * @param {object} node - A Power Preprocessor.
 * @param {object|null} map - The map read, from `wiredMap`.
 * @returns {{changed: boolean, named: boolean}} Whether any value moved, and whether a missing
 *   file was newly named.
 */
function followFiles(node, map) {
  let changed = false;
  let named = false;
  for (const [name, spec] of Object.entries(WIRED_FILES)) {
    const widget = widgetOf(node, name);
    if (!widget) continue;
    const offered = optionsOf(widget);
    const current = widget.value;
    if (current !== AUTOMATIC && !spec.published.includes(baseOf(current))) continue;

    let wanted = current;
    if (map) {
      const held = offered.some((option) => option !== AUTOMATIC && spec.matches(stemOf(option), map));
      const kept = offered.includes(current) && spec.matches(stemOf(current), map);
      if (!held) wanted = spec.own(map);
      else if (!kept) wanted = AUTOMATIC;
    } else if (current !== AUTOMATIC && !offered.includes(current)) {
      wanted = AUTOMATIC;
    }
    if (wanted === current) continue;
    widget.value = wanted;
    changed = true;
    if (!offered.includes(wanted)) named = true;
  }
  return { changed, named };
}

/**
 * List the node's named but absent files where the frontend's missing-model list reads them.
 *
 * @param {object} node - A Power Preprocessor.
 * @returns {void}
 */
function recordMissing(node) {
  const listed = [];
  for (const [name, spec] of Object.entries(WIRED_FILES)) {
    const widget = widgetOf(node, name);
    const value = widget?.value;
    if (!spec.published.includes(value) || optionsOf(widget).includes(value)) continue;
    const base = value.startsWith("comfy_tatami_") ? TATAMI_AT : PUBLISHED_AT;
    listed.push({ name: value, url: `${base}/${spec.folder}/${value}`, directory: spec.folder });
  }
  const properties = node.properties ?? (node.properties = {});
  const kept = (properties.models ?? []).filter((entry) =>
    ![PUBLISHED_AT, TATAMI_AT].some((base) => String(entry?.url ?? "").startsWith(base)));
  if (kept.length || listed.length) properties.models = [...kept, ...listed];
  else delete properties.models;
}

/**
 * Move a working size still on the node's own start to the one `Comfy Tatami` was trained at,
 * where that model has just been chosen.
 *
 * @param {object} node - A Power Preprocessor.
 * @returns {void}
 */
function followResolution(node) {
  const chosen = widgetOf(node, MODEL_WIDGET)?.value;
  const widget = widgetOf(node, RESOLUTION_WIDGET);
  if (chosen === TATAMI && FOLLOWED.get(node) !== TATAMI && widget?.value === STARTING_RESOLUTION) {
    widget.value = TATAMI_RESOLUTION;
  }
  FOLLOWED.set(node, chosen);
}

/**
 * Bring the transformer link, the file widgets and the working size in line with the chosen model
 * and map.
 *
 * @param {object} node - A Power Preprocessor.
 * @returns {void}
 */
function followWiredModel(node) {
  const map = wiredMap(node);
  let changed = false;
  let named = false;
  withGraphChange(() => {
    followResolution(node);
    if (map) named = wireTransformer(node);
    else changed = unwireTransformer(node);
    const files = followFiles(node, map);
    changed = changed || files.changed;
    named = named || files.named;
    recordMissing(node);
  });
  node.setDirtyCanvas?.(true, true);
  if (!changed && !named) return;
  // Opens the frontend's error panel only where this change named a missing file.
  queueMicrotask(() => {
    Promise.resolve(app.refreshMissingModels?.({ silent: !named, reloadDefs: false }))
      .catch((error) => console.error(`[${EXT_NAME}] Failed to list missing models:`, error));
  });
}

/**
 * Follow the wired models whenever the model or the preprocessor is changed by hand.
 *
 * @param {object} node - The node to govern.
 * @returns {void}
 */
function watchWiredModel(node) {
  for (const name of [MODEL_WIDGET, CONTROL_WIDGET]) {
    const widget = widgetOf(node, name);
    if (!widget) continue;
    const previous = widget.callback;
    widget.callback = function callback(...args) {
      const answer = previous?.apply(this, args);
      try {
        followWiredModel(node);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to wire the chosen model:`, error);
      }
      return answer;
    };
  }
}

foldedOnPlacing(NODE_NAME, foldedWhenPlaced);

registerExtension({
  name: EXT_NAME,
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_NAME) return;

    const proto = nodeType.prototype;
    if (proto.__was_power_preprocessor_wrapped) return;
    proto.__was_power_preprocessor_wrapped = true;

    const originalOnNodeCreated = proto.onNodeCreated;
    proto.onNodeCreated = function onNodeCreated() {
      const result = originalOnNodeCreated?.apply(this, arguments);
      try {
        if (hidingEnabled()) {
          watchRelevantWidgets(this, CONTROL_WIDGET, MODES);
          watchWiredInputs(this);
        }
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to lay the node out:`, error);
      }
      // Wrapped after the layout callbacks above, which draw the socket it wires.
      watchWiredModel(this);
      return result;
    };

    const originalOnConfigure = proto.onConfigure;
    proto.onConfigure = function onConfigure() {
      const result = originalOnConfigure?.apply(this, arguments);
      // A loaded workflow keeps the working size it was saved with.
      FOLLOWED.set(this, widgetOf(this, MODEL_WIDGET)?.value);
      if (!hidingEnabled()) return result;
      try {
        refreshRelevantWidgets(this, CONTROL_WIDGET, MODES);
        presentWiredWidget(this);
      } catch (error) {
        console.error(`[${EXT_NAME}] Failed to lay the node out after loading:`, error);
      }
      return result;
    };
  },
});
