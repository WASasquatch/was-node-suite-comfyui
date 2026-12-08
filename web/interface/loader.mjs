/**
 * Extension modules imported with the nodes they serve.
 *
 * `startLoader` imports what every page uses, then each other module when a node it serves is
 * opened, added or pasted. `registerExtension` applies a late extension to what already exists.
 */

import { app } from "../../../scripts/app.js";

const LOG_NAME = "WASNodeSuite.Loader";

// Modules imported at once at startup.
const AT_ONCE = 8;

// Node methods replayed on a node created before its module arrived.
const REPLAYED = ["onNodeCreated", "onConfigure", "onAdded"];

// Set on a node while its late module's own part of a method runs, so the part ComfyUI already
// ran is not run twice.
const REPLAYING = Symbol("was-replaying");

// The saved state a node was configured with before its module arrived.
const CONFIGURED = Symbol("was-configured");

// Marks a node class whose methods already wait for its modules.
const WAITING_CLASS = Symbol("was-waiting-class");

// A panel's module's place in path order.
const RANK = Symbol("was-rank");

// Marks the element of an interface panel.
const PANEL_ATTRIBUTE = "data-was-interface";

// The clipboard ComfyUI pastes from.
const CLIPBOARD_KEY = "litegrapheditor_clipboard";

// A node type named in serialised nodes, clipboards and prompts.
const TYPE_PATTERN = /"(?:type|class_type)"\s*:\s*"((?:[^"\\]|\\.)*)"/g;

const definitions = new Map();
const modulesByType = new Map();
const loaded = new Set();
const loading = new Map();
const preloaded = new Set();
const waitingNodes = new Set();
const replays = new Map();
const repasted = new WeakSet();
const arrivals = [];
const ranks = new Map();
let queue = Promise.resolve();
let importing = null;
let base = null;
let catalogue = { onDemand: {}, rules: {} };
let started = false;

/**
 * Register an extension, and apply it at once to the node classes and nodes that already exist.
 *
 * @param {object} extension - What `app.registerExtension` takes.
 * @returns {void}
 */
export function registerExtension(extension) {
  app.registerExtension(extension);
  if (!definitions.size) return;
  arrivals.push(extension);
  applyLate(extension, ranks.get(importing) ?? -1);
}

/**
 * Wait until every module asked for so far has been imported.
 *
 * @returns {Promise<void>} Settles once nothing is loading.
 */
export async function settled() {
  while (loading.size) await Promise.allSettled([...loading.values()]);
}

/**
 * The modules imported so far, as paths under `web/`.
 *
 * @returns {string[]} Paths, in the order they finished.
 */
export function loadedModules() {
  return [...loaded];
}

/**
 * The modules a node type is served by that have not been imported yet.
 *
 * @param {string} type - A node type.
 * @returns {string[]} Module paths.
 */
function missingFor(type) {
  const paths = modulesByType.get(type);
  if (!paths) return [];
  return [...paths].filter((path) => !loaded.has(path));
}

/**
 * The modules a set of node types is served by that have not been imported yet.
 *
 * @param {Iterable<string>} types - Node types.
 * @returns {string[]} Module paths, each once.
 */
function missingForAll(types) {
  const paths = new Set();
  for (const type of types) for (const path of missingFor(type)) paths.add(path);
  return [...paths];
}

/**
 * Start fetching a module without running it.
 *
 * @param {string} href - The module's URL.
 * @returns {void}
 */
function preload(href) {
  if (preloaded.has(href)) return;
  preloaded.add(href);
  const link = document.createElement("link");
  link.rel = "modulepreload";
  link.href = href;
  document.head.appendChild(link);
}

/**
 * Import modules, each once however often it is asked for. They are fetched together and run
 * one at a time, each batch in path order.
 *
 * @param {string[]} paths - Module paths under `web/`.
 * @returns {Promise<void>} Settles once every one has been imported or has failed.
 */
function ensure(paths) {
  const wanted = [...new Set(paths)].filter((path) => !loaded.has(path)).sort();
  for (const path of wanted) if (!loading.has(path)) preload(new URL(path, base).href);
  const pending = wanted.map((path) => {
    let promise = loading.get(path);
    if (!promise) {
      promise = queue.then(() => {
        importing = path;
        return import(new URL(path, base).href);
      })
        .catch((error) => console.error(`[${LOG_NAME}] Error loading extension ${path}:`, error))
        .finally(() => {
          importing = null;
          loaded.add(path);
          loading.delete(path);
          releaseWaiting();
        });
      queue = promise;
      loading.set(path, promise);
    }
    return promise;
  });
  return Promise.allSettled(pending).then(() => undefined);
}

/**
 * Wrap an extension's `onNodeCreated` to rank the panels it adds by its module, and keep a node's
 * ranked panels in that order.
 *
 * @param {Function} method - The extension's `onNodeCreated`.
 * @param {number} rank - The module's place in path order.
 * @returns {Function} The wrapped method.
 */
function rankPanels(method, rank) {
  return function (...args) {
    const before = new Set(this.widgets ?? []);
    const result = method.apply(this, args);
    const widgets = this.widgets;
    if (!Array.isArray(widgets)) return result;
    for (const widget of widgets) {
      const panel = widget?.serialize === false && widget.element?.hasAttribute?.(PANEL_ATTRIBUTE);
      if (!before.has(widget) && panel && widget[RANK] === undefined) widget[RANK] = rank;
    }
    const slots = [];
    widgets.forEach((widget, index) => {
      if (widget?.[RANK] !== undefined) slots.push(index);
    });
    // Panels carry no value, so moving them among their own slots shifts nothing that is saved.
    const ranked = slots.map((index) => widgets[index]).sort((a, b) => a[RANK] - b[RANK]);
    slots.forEach((index, at) => {
      widgets[index] = ranked[at];
    });
    return result;
  };
}

/**
 * Finish and forget nodes whose modules have all arrived.
 *
 * @returns {void}
 */
function releaseWaiting() {
  for (const node of waitingNodes) {
    if (missingFor(node.type).length) continue;
    waitingNodes.delete(node);
    const parts = replays.get(node);
    replays.delete(node);
    // A node removed while it waited is left alone.
    if (parts?.length && node.graph) replayNode(node, parts);
    delete node[CONFIGURED];
  }
}

/**
 * Every node type named anywhere in a value: a workflow, its subgraphs, a clipboard, a prompt.
 *
 * @param {...string} texts - Serialised values.
 * @returns {Set<string>} The types found.
 */
function typesInText(...texts) {
  const found = new Set();
  for (const text of texts) {
    if (typeof text !== "string" || !text) continue;
    for (const match of text.matchAll(TYPE_PATTERN)) {
      try {
        found.add(JSON.parse(`"${match[1]}"`));
      } catch {
        found.add(match[1]);
      }
    }
  }
  return found;
}

/**
 * Every node type a workflow holds, its subgraphs and group nodes included.
 *
 * @param {object} graphData - A serialised workflow.
 * @returns {Set<string>} The types found.
 */
function typesInGraph(graphData) {
  try {
    return typesInText(JSON.stringify(graphData));
  } catch {
    return new Set();
  }
}

/**
 * Make a node class import its modules when a node of it is created before they have arrived.
 *
 * @param {Function} nodeType - The node class.
 * @param {string} type - Its node type.
 * @returns {void}
 */
function waitOnClass(nodeType, type) {
  const proto = nodeType.prototype;
  if (Object.prototype.hasOwnProperty.call(proto, WAITING_CLASS)) return;
  proto[WAITING_CLASS] = true;

  const originalOnNodeCreated = proto.onNodeCreated;
  proto.onNodeCreated = function (...args) {
    const result = originalOnNodeCreated?.apply(this, args);
    if (!this[REPLAYING]) {
      const missing = missingFor(type);
      if (missing.length) {
        waitingNodes.add(this);
        ensure(missing);
      }
    }
    return result;
  };

  const originalOnConfigure = proto.onConfigure;
  proto.onConfigure = function (info, ...rest) {
    if (!this[REPLAYING] && waitingNodes.has(this)) this[CONFIGURED] = info;
    return originalOnConfigure?.call(this, info, ...rest);
  };
}

/**
 * Run a late extension's node definition hook against one node class, through a stand-in
 * prototype whose writes are copied onto the real one.
 *
 * @param {object} extension - The extension.
 * @param {Function} nodeType - The node class.
 * @param {object} nodeData - Its definition.
 * @param {number} rank - The extension's module's place in path order, or -1.
 * @returns {object | null} The extension's replayed methods by name, or null where it left the
 *   class alone.
 */
function patchClass(extension, nodeType, nodeData, rank) {
  const real = nodeType.prototype;
  const standIn = Object.create(real);
  const shims = {};
  for (const key of REPLAYED) {
    const previous = real[key];
    const shim = function (...args) {
      if (this[REPLAYING]) return undefined;
      return previous?.apply(this, args);
    };
    shims[key] = shim;
    Object.defineProperty(standIn, key, { value: shim, writable: true, configurable: true, enumerable: false });
  }
  // The class as the extension sees it: the stand-in as its prototype, the class for the rest.
  const shell = function () {};
  shell.prototype = standIn;
  const view = new Proxy(shell, {
    get(_shell, key) {
      return key === "prototype" ? standIn : Reflect.get(nodeType, key);
    },
    set(_shell, key, value) {
      return key === "prototype" ? false : Reflect.set(nodeType, key, value);
    },
    has(_shell, key) {
      return key in nodeType;
    },
    construct(_shell, args) {
      return Reflect.construct(nodeType, args);
    },
  });
  extension.beforeRegisterNodeDef(view, nodeData, app);

  let changed = false;
  const replayed = {};
  for (const key of Reflect.ownKeys(standIn)) {
    const descriptor = Object.getOwnPropertyDescriptor(standIn, key);
    if (REPLAYED.includes(key) && descriptor.value === shims[key]) continue;
    if (key === "onNodeCreated" && rank >= 0 && typeof descriptor.value === "function") {
      descriptor.value = rankPanels(descriptor.value, rank);
    }
    Object.defineProperty(real, key, descriptor);
    changed = true;
    if (REPLAYED.includes(key)) replayed[key] = descriptor.value;
  }
  return changed ? replayed : null;
}

/**
 * Apply an extension registered after the node classes to every node class and waiting node.
 *
 * @param {object} extension - The extension.
 * @param {number} rank - Its module's place in path order, or -1.
 * @returns {void}
 */
function applyLate(extension, rank) {
  const patched = new Map();
  if (typeof extension.beforeRegisterNodeDef === "function") {
    for (const [type, { nodeType, nodeData }] of definitions) {
      try {
        const replayed = patchClass(extension, nodeType, nodeData, rank);
        if (replayed) patched.set(type, replayed);
      } catch (error) {
        console.error(`[${LOG_NAME}] ${extension.name} failed on ${type}:`, error);
      }
    }
  }
  // Before setup, ComfyUI still calls it for every registered extension.
  if (started && typeof extension.setup === "function") {
    try {
      Promise.resolve(extension.setup(app)).catch((error) => console.error(`[${LOG_NAME}] ${extension.name} setup failed:`, error));
    } catch (error) {
      console.error(`[${LOG_NAME}] ${extension.name} setup failed:`, error);
    }
  }
  const created = typeof extension.nodeCreated === "function" ? extension : null;
  for (const node of waitingNodes) {
    const replayed = patched.get(node.type);
    if (!replayed && !created) continue;
    if (!replays.has(node)) replays.set(node, []);
    replays.get(node).push({ replayed: replayed ?? {}, created });
  }
}

/**
 * Run late extensions' parts of a node's creation in ComfyUI's order: `nodeCreated`,
 * `onNodeCreated`, the saved state, then `onAdded`.
 *
 * @param {object} node - The node.
 * @param {{replayed: object, created: object | null}[]} parts - Each late extension's methods by
 *   name, and the extension itself where it has a `nodeCreated` hook.
 * @returns {void}
 */
function replayNode(node, parts) {
  const configured = node[CONFIGURED];
  const run = (label, call) => {
    try {
      call();
    } catch (error) {
      console.error(`[${LOG_NAME}] ${label} failed on ${node.type} #${node.id}:`, error);
    }
  };
  node[REPLAYING] = true;
  try {
    for (const { created } of parts) if (created) run(created.name, () => created.nodeCreated(node, app));
    for (const { replayed } of parts) if (replayed.onNodeCreated) run("onNodeCreated", () => replayed.onNodeCreated.call(node));
    if (configured) {
      // A saved node keeps the size it was saved at, as it does when its modules are in place.
      const size = configured.size;
      if (Array.isArray(size) && size.length >= 2) run("setSize", () => node.setSize?.([size[0], size[1]]));
      for (const { replayed } of parts) if (replayed.onConfigure) run("onConfigure", () => replayed.onConfigure.call(node, configured));
    }
  } finally {
    node[REPLAYING] = false;
  }
  // Every extension's `onAdded` follows every `onNodeCreated`, the late ones' included.
  if (node.graph && parts.some(({ replayed }) => replayed.onNodeCreated || replayed.onAdded)) {
    run("onAdded", () => node.onAdded?.(node.graph));
  }
  node.setDirtyCanvas?.(true, true);
}

/**
 * The node types on ComfyUI's clipboard and in a paste event.
 *
 * @param {ClipboardEvent} [event] - The paste, when there is one.
 * @returns {Set<string>} The types found.
 */
function clipboardTypes(event) {
  const texts = [];
  try {
    for (let index = 0; index < localStorage.length; index++) {
      const key = localStorage.key(index);
      if (key?.startsWith(CLIPBOARD_KEY)) texts.push(localStorage.getItem(key));
    }
  } catch {
    // Storage can be refused; the paste event still names its types.
  }
  const data = event?.clipboardData;
  if (data) {
    for (const kind of data.types ?? []) {
      if (kind === "Files") continue;
      const text = data.getData(kind);
      texts.push(text);
      for (const match of text.matchAll(/data-metadata="([^"]+)"/g)) {
        try {
          texts.push(atob(match[1]));
        } catch {
          // Not base64; already scanned as it stands.
        }
      }
    }
  }
  return typesInText(...texts);
}

/**
 * Hold a paste until the modules of the nodes it carries have arrived, then paste it again.
 *
 * @param {ClipboardEvent} event - The paste.
 * @returns {void}
 */
function holdPaste(event) {
  if (repasted.has(event) || event.defaultPrevented) return;
  const missing = missingForAll(clipboardTypes(event));
  if (!missing.length) return;
  const target = event.target;
  const copy = new DataTransfer();
  for (const kind of event.clipboardData?.types ?? []) {
    if (kind !== "Files") copy.setData(kind, event.clipboardData.getData(kind));
  }
  for (const file of event.clipboardData?.files ?? []) copy.items.add(file);
  event.preventDefault();
  event.stopImmediatePropagation();
  ensure(missing).then(() => {
    const again = new ClipboardEvent("paste", { clipboardData: copy, bubbles: true, cancelable: true });
    repasted.add(again);
    (target?.isConnected ? target : document).dispatchEvent(again);
  });
}

/**
 * Make the canvas's own paste, which the canvas menu calls, wait for the modules it needs.
 *
 * @returns {void}
 */
function waitOnCanvasPaste() {
  const proto = app.canvas?.constructor?.prototype;
  const original = proto?._pasteFromClipboard;
  if (typeof original !== "function" || original.__wasWaits) return;
  const wrapped = function (...args) {
    const missing = missingForAll(clipboardTypes());
    if (!missing.length) return original.apply(this, args);
    ensure(missing).then(() => original.apply(this, args));
    return undefined;
  };
  wrapped.__wasWaits = true;
  proto._pasteFromClipboard = wrapped;
}

/**
 * Import the modules a prompt in API form needs before ComfyUI builds its nodes.
 *
 * @returns {void}
 */
function waitOnApiPrompts() {
  const original = app.loadApiJson;
  if (typeof original !== "function" || original.__wasWaits) return;
  const wrapped = async function (apiData, ...rest) {
    let types = new Set();
    try {
      types = new Set(Object.values(apiData ?? {}).map((entry) => entry?.class_type).filter(Boolean));
    } catch {
      // A prompt that cannot be read is ComfyUI's to report.
    }
    await ensure(missingForAll(types));
    return original.call(this, apiData, ...rest);
  };
  wrapped.__wasWaits = true;
  app.loadApiJson = wrapped;
}

/**
 * Import the modules every page uses, and serve the rest as their nodes appear.
 *
 * @param {object} options - What to load.
 * @param {string[]} options.always - Modules imported now, as paths under `web/`.
 * @param {Object<string, string[]>} options.onDemand - Module path to the node types it serves.
 * @param {Object<string, {category: string}>} options.rules - Module path to a rule naming the
 *   node types it serves: every type whose category starts with `category`.
 * @param {string} options.root - The URL paths resolve against.
 * @returns {Promise<void>} Settles once the modules every page uses are registered.
 */
export async function startLoader({ always, onDemand, rules, root }) {
  base = root;
  catalogue = { onDemand: onDemand ?? {}, rules: rules ?? {} };
  [...always, ...Object.keys(catalogue.onDemand), ...Object.keys(catalogue.rules)].sort()
    .forEach((path, index) => ranks.set(path, index));
  for (const [path, types] of Object.entries(catalogue.onDemand)) {
    for (const type of types) {
      if (!modulesByType.has(type)) modulesByType.set(type, new Set());
      modulesByType.get(type).add(path);
    }
  }

  app.registerExtension({
    name: LOG_NAME,
    beforeRegisterNodeDef(nodeType, nodeData) {
      const type = nodeData?.name;
      if (!type) return;
      definitions.set(type, { nodeType, nodeData });
      const category = String(nodeData?.category ?? "");
      for (const [path, rule] of Object.entries(catalogue.rules)) {
        if (rule?.category && category.startsWith(rule.category)) {
          if (!modulesByType.has(type)) modulesByType.set(type, new Set());
          modulesByType.get(type).add(path);
        }
      }
      if (missingFor(type).length) waitOnClass(nodeType, type);
    },
    async beforeConfigureGraph(graphData, ...rest) {
      const from = arrivals.length;
      await ensure(missingForAll(typesInGraph(graphData)));
      // The graph hook of each extension that arrived for this graph.
      for (const extension of arrivals.slice(from)) {
        if (typeof extension.beforeConfigureGraph !== "function") continue;
        try {
          await extension.beforeConfigureGraph(graphData, ...rest);
        } catch (error) {
          console.error(`[${LOG_NAME}] ${extension.name} beforeConfigureGraph failed:`, error);
        }
      }
    },
    setup() {
      started = true;
      window.addEventListener("paste", holdPaste, true);
      waitOnCanvasPaste();
      waitOnApiPrompts();
    },
  });

  const pending = [...always];
  const worker = async () => {
    while (pending.length) {
      const path = pending.shift();
      try {
        await import(new URL(path, base).href);
      } catch (error) {
        console.error(`[${LOG_NAME}] Error loading extension ${path}:`, error);
      }
      loaded.add(path);
    }
  };
  await Promise.all(Array.from({ length: AT_ONCE }, worker));
}
