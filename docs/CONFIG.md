# Configuring WAS Node Suite

Your config file is written on first start and lives outside the pack. Updating or
reinstalling leaves it alone. `config.example.yaml` is the template.

| Order | Location | Notes |
|---|---|---|
| 1 | `$WAS_CONFIG` | A full path to a config file. A value that is not a file is reported and skipped. |
| 2 | `<user_dir>/was-node-suite/config.yaml` | The normal place. `<user_dir>` is ComfyUI's own `user/` directory. |
| 3 | `config.yaml` beside this pack's own `__init__.py` | Read where the pack is installed, in `ComfyUI/custom_nodes/was-node-suite-comfyui/`. Lost on a clean reinstall. |
| 4 | built-in defaults | Used for any key the file above does not set. `config.example.yaml` lists every key at its default. |

`config.json` is accepted in place of `config.yaml` and is never rewritten.

`was_state.db` is a SQLite file. Two ComfyUI instances pointed at one config directory share
it safely. The four `.json` files beside it are read on first start and never written to, so
they stay as a copy of the state at the moment it moved into the database.

| Variable | Effect |
|---|---|
| `WAS_CONFIG` | Full path to the config file to read, ahead of every other candidate. |
| `WAS_CONFIG_DIR` | Relocates the whole `was-node-suite` directory, config file and writable state together. |

| File or directory | Holds |
|---|---|
| `config.yaml` | This configuration. |
| `was_state.db` | Custom text tokens, node cursors, the image, text-file and output-image history, the style library and the Noodle Soup Prompts terminology. |
| `was_suite_settings.json` | Read into `was_state.db` on first start and then left alone. |
| `was_history.json` | Read into `was_state.db` on first start and then left alone. |
| `styles.json` | Imported into the style library each time the file changes. Never written to. |
| `nsp_pantry.json` | Read into `was_state.db` on first start and then left alone. Optional: the terminology ships with the pack and seeds the database without it. |
| `file_menus.json` | The files and folders the file and folder menus list, kept between starts. Each start rereads only the folders changed since; deleted, it is rebuilt from every folder at the next start. |
| `wildcards/` | Wildcard `.txt` files, unless `paths.wildcards` names another directory. |
| `cache/` | Files written by `Cache Node`, when `legacy.cache` is on. |
| `prompt_cache/` | Prompts **MiniMax H3 Conditioning** encoded with `cache_prompts` on, one `.safetensors` file each, read back while the prompt, its references and the text encoder are unchanged. Held under 16 GB, the entry read longest ago removed first. Deleting the folder costs one encode per prompt. |

Each release brings your file up to date from the template: new keys arrive at their default,
retired keys are removed, and the file as it was is kept beside it as `config.yaml.bak`. Your
values are kept. A `features` group still holding the default from the release that wrote your
file is moved to this release's default, and every move is named in the log.

| What your `features:` group holds | What the rewrite does |
|---|---|
| The default it was given | Brings it forward to this release's default, and names it in the log under `turned on` or `turned off`. Where the two defaults are the same, which is most groups most of the time, that is no change and there is nothing to log |
| Any other value | Keeps it exactly as it is, and names it in the log under `kept` |
| Nothing. The key is not in the file | The key arrives from the template at this release's default, and is named in the log under `added` |
| A value for a group the file's revision does not carry, written in by hand | Keeps it exactly as it is, and logs nothing about it. There is no default to recognise it against |

---

## `version`

| Key | Type | Default |
|---|---|---|
| `version` | int | `13` |

Written by the pack. Editing it changes which release's defaults your file is compared
against.

---

## `logging`

| Key | Type | Default | Does |
|---|---|---|---|
| `logging.level` | `debug` \| `info` \| `warning` \| `error` | `info` | Lowest level the pack's own loggers emit. `debug` adds dependency probes, model resolution, cache eviction, per-module load times and the node ids a disabled group holds back. |
| `logging.rich` | bool | `true` | Colourised output, when `rich` is installed. Falls back to a plain stream handler when it is not, or when this is `false`. |
| `logging.quotes` | bool | `false` | Accepted and has no effect: no node or loader prints a quote. |

---

## `paths`

| Key | Type | Default | Does |
|---|---|---|---|
| `paths.wildcards` | path or `null` | `null` | Directory of wildcard `.txt` files. `null` means `<user_dir>/was-node-suite/wildcards`. |
| `paths.styles` | path or `null` | `null` | A style library to import. A `.json` file or an Automatic1111 `styles.csv` is read into the library each time the file changes, and is never written to. A style the library holds that this file has never named is kept. `null` means `<user_dir>/was-node-suite/styles.json`. |
| `paths.luts` | path or `null` | `null` | Directory of `.cube` colour lookup tables, and where **Save LUT** writes. `null` means `<user_dir>/was-node-suite/luts`. ComfyUI's `models/LUT` is read after this directory, whichever it is. |
| `paths.allow_read` | list of paths or patterns | `[]` | Extra directories nodes may read from. See [Patterns](#patterns) and [Containment](#containment). |
| `paths.allow_write` | list of paths or patterns | `[]` | Extra directories nodes may write to. See [Patterns](#patterns) and [Containment](#containment). |
| `paths.menu_limit` | int | `1000` | Most files one file menu lists, `1` to `20000`. Past it, `input`, `output`, `temp` and each `allow_read` folder share the limit, each keeping its newest files, and the log names the kinds of file left out. A path wired into the menu reads a file it leaves out. |

Two folders have no key. **Image Draw Text** reads typefaces from
`<user_dir>/was-node-suite/fonts`, alongside the nine that ship with the pack, and a `.ttf` or
`.otf` dropped there joins the `font` menu the next time the node list is refreshed. On a portable Windows install that
is `ComfyUI_windows_portable\ComfyUI\user\was-node-suite\fonts`. **App Workflow** lists every
`*.app.json` under `<user_dir>/default/workflows/`, including subfolders.

`~` is expanded in every path setting. A relative path resolves against the process working
directory, which for ComfyUI is not a stable place; prefer absolute paths.

A directory added to `allow_read` is offered in every file and folder menu under its own name,
and its files carry that name in brackets: `D:/photos` appears as `photos`, holding
`sunset.png [photos]`. A directory added to `allow_write` is offered in every `root` menu the
same way. File menus hold at most 20000 files under each of these folders, those nearest the
top first, and folder menus stop at 2000 entries. A file added to or removed from one of them
shows in its menus the next time the node list is refreshed. Restart ComfyUI after changing
either list or `menu_limit`.

Every file and folder menu a node reads from also takes a path wired in as text, such as
`D:/photos` or `D:\photos\sunset.png` from a String node. It is read only when it lies inside
ComfyUI's `input/`, `output/` or `temp/` or a folder `allow_read` lists, and a file must be one
of the kinds the menu lists; anything else is refused.

### Patterns

An entry in `allow_read` or `allow_write` holding `*`, `?` or `[` is a pattern, unless it names
an existing folder as written. `*`, `?` and `[abc]` match within one folder name and `**`
matches any number of folders. A pattern starts with an absolute folder that exists, and every
folder it matches is added as if it were listed by name.

| Entry | Adds |
|---|---|
| `D:/clients/*/renders` | the `renders` folder of each folder directly under `D:/clients` |
| `D:/clients/**/renders` | every `renders` folder at any depth under `D:/clients` |
| `D:/clients/[ab]*` | each folder under `D:/clients` whose name starts with `a` or `b` |
| `D:/clients/**` | `D:/clients` itself |
| `/home/me/projects/*/assets` | the `assets` folder of each folder directly under `/home/me/projects` |

Matching follows no symlink or Windows junction, looks into at most 20000 folders per pattern,
and looks again for new folders every 10 seconds. Names match without regard to case on
Windows and with regard to it on Linux and macOS.

| Log warning | Fix |
|---|---|
| `pattern * is ignored: a pattern starts with a whole folder` | Write the absolute folder before the first wildcard: `D:/projects/*`, not `*` or `projects/*`. To allow a whole drive, list it as a folder: `D:/`. |
| `pattern ... is ignored: '..' cannot follow a wildcard` | Write the folder `..` points to before the first wildcard. |
| `pattern ... matches no directory yet` | Check the spelling of the folder before the first wildcard. A folder created later is added within 10 seconds. |
| `pattern ... stopped after looking in 20000 directories` | Write more of the path before the first wildcard, or replace `**` with `*`. |

### Containment

A node input naming a file or directory is resolved against these roots before the
filesystem is touched. A path landing outside all of them is refused and nothing is read or
written.

| | Read | Write |
|---|---|---|
| ComfyUI `input/` | yes | Image Save, Save Text File and Save Dataset only; any other write there is moved to `temp/`, below |
| ComfyUI `output/` | yes | yes |
| ComfyUI `temp/` | yes | yes |
| The pack's own directory, `<user_dir>/was-node-suite/`, or `$WAS_CONFIG_DIR` | yes, except the entries below | yes, except the entries below |
| Every file in that directory whose name begins `config.yaml`, `config.json`, `was_state.db`, `was_suite_config.json`, `was_suite_settings.json`, `was_history.json`, `file_menus.json`, `image_library`, `civitai_cache` or `prompt_cache`; the config file in use and the file `WAS_CONFIG` names, with every file beside them whose name begins with theirs | **no** | **no** |
| `viewer-extensions/` in that directory | yes | **no** |
| Anything in `paths.allow_read` | yes, and listed, previewed and read by the pack's routes for any client that reaches ComfyUI | Image Save, Save Text File and Save Dataset only |
| Anything in `paths.allow_write` | no | yes |

Subdirectories of a permitted root are permitted. A write that resolves inside `input/` is
rewritten to the same relative path under `temp/` and logged with both paths. The refused
entries are matched without regard to case or to trailing dots and spaces.

The `root` menu of Image Save, Save Text File and Save Dataset offers `output`, `temp`, `input` and every
folder `allow_write` or `allow_read` lists. Image Save writes pictures and their `.txt` captions
there under names it numbers and replaces a file only with `overwrite_mode` on. Save Text File
writes text files under names it numbers and replaces a file only at `filename_number_padding`
0. Save Dataset writes captions, or copies of pictures with their captions, under each item's
name and replaces a file only with `existing` on `replace`. None of the three deletes anything.

Both sides of a comparison are fully resolved first, which covers `..` segments and symlinks: a
symlink inside a root pointing outside it does not widen the boundary. Comparison is
case-folded on Windows. Every entry must be an existing directory or a pattern matching one.

A refusal names the path as it was given, the permitted roots as `input`, `output`, `temp`,
`ComfyUI/user/was-node-suite` and how many folders the key lists, and the key that would
permit it. Its text is the same whether anything is at the refused path or not.

---

## `text`

| Key | Type | Default | Does |
|---|---|---|---|
| `text.strip_comments` | bool | `true` | Reserved for comment stripping in multiline text. Comment handling does not consult it: `Text Multiline` always drops lines whose first non-blank character is `#`, and `Text Multiline (Code Compatible)` never does. Setting it to `false` changes nothing. |

---

## `document`

| Key | Type | Default | Does |
|---|---|---|---|
| `document.clean_html` | bool | `true` | Removes script and frame markup from the HTML a document node emits. Exactly what goes and what stays is below. |

Removes `<script>` and `<iframe>` elements with their contents, the `<object>` and `<embed>`
tags while keeping their fallback, every attribute whose name starts with `on`, and every
`javascript:` link. Nothing else is touched, and the box on the node is never rewritten.

It cleans up markup written on your own machine. It is not a hardened sanitiser for untrusted
pages.

| Removed | Kept from it |
|---|---|
| `<script>` elements | nothing, the tags and everything between them go |
| `<iframe>` elements | nothing, the tags and everything between them go |
| `<object>` and `<embed>` tags | everything between them, which is the fallback a reader is shown when the embed does not load |
| Every attribute whose name starts with `on`, such as `onclick` or `onerror` | the element and its text |
| `javascript:` in an `href`, `src`, `action`, `formaction`, `data`, `poster`, `cite`, `ping`, `background`, `longdesc`, `srcset` or `xlink:href` | the element and its text, so a scripted link becomes plain words |

The **Rich Text Editor** parses what it is given into a document and writes that document
back out, so markup is normalised on the way through. None of the rewrites below is what
`document.clean_html` does, none of them can be switched off, and they reach every document
the editor is given.

| What happens | What you get back |
|---|---|
| A top-level node the schema will not take as a body child is wrapped in a paragraph | `Hello` reads back `<p>Hello</p>`. So does an `<iframe>`, `<object>`, `<textarea>`, `<input>`, `<math>` or an element nobody has heard of, standing on its own |
| An element the schema will not allow where it stands is unwrapped, moved, or given the parent it needs | `<td>a</td>` reads back `<p>a</p>`; `<li>a</li>` reads back `<ul><li>a</li></ul>`; `<table><tr><td>x</td></tr></table>` gains a `<tbody>`; a `<body>` inside a `<div>` is unwrapped |
| Five characters are written as entities: `<`, `>` and `&` in text, and those three plus `"` and a backtick in an attribute value | `<p>AT&T</p>` reads back `<p>AT&amp;T</p>`; `<p>5 < 6</p>` reads back `<p>5 &lt; 6</p>`; `title='a"b'` reads back `title="a&quot;b"`. An apostrophe is not one of the five |
| Every other entity is decoded to the character it names, and written back as that character | `&copy; &eacute; &#169;` reads back `© é ©`; `&nbsp;` reads back as a literal non-breaking space. `&amp;amp;` survives: it decodes to `&amp;` and re-encodes to `&amp;amp;` |
| Whitespace in text collapses | A tab or a newline in text becomes a space and a run of spaces becomes one: `<p>a    b</p>` reads back `<p>a b</p>`. Whitespace between blocks is dropped rather than collapsed, and whitespace at the two ends of the document is trimmed. Whitespace inside `<pre>` is left alone |
| HTML tag and attribute names come back lowercase and every attribute value comes back double quoted | `<DIV CLASS=x>a</DIV>` reads back `<div class="x">a</div>`. SVG keeps its camel case: `<linearGradient>` stays as written |
| A void element loses its XHTML slash | `<p>a<BR/>b</p>` reads back `<p>a<br>b</p>` |
| A `style` attribute is reparsed and reserialised | `style="font-weight:700; COLOR:#ABCDEF"` reads back `style="font-weight: bold; color: #abcdef;"`; a `url()` is requoted with single quotes, whatever quotes it was written with |
| A `style` declaration is dropped if it holds `javascript:`, `vbscript:` or `data:image/svg+xml` in a `url()`, or is `behavior`, or holds `expression()` or a CSS comment; a `style` attribute left empty by that goes with it | `style="color:red;background:url('javascript:go()')"` reads back `style="color: red;"`; `style="background:url('javascript:go()')"` loses the attribute |
| An `on*` attribute on a descendant of `<svg>` is deleted | `<svg><circle onload="go()" r="4"></circle></svg>` reads back `<svg><circle r="4"></circle></svg>`; a nested `<a onclick>` and a `<div onclick>` inside `<foreignObject>` go the same way |
| A boolean attribute is rewritten as `name="name"`, and an attribute the schema gives a default for is added | `disabled=""` reads back `disabled="disabled"`, a bare `checked` reads back `checked="checked"`, and `<input name="a">` gains `type="text"` |
| A document, head or metadata element is dropped | `<!DOCTYPE html><html><head><title>t</title></head><body><p>x</p></body></html>` reads back `<p>x</p>`. A `<style>` block goes the same way wherever it sits, and so do `<link>` and `<meta>` |
| A CDATA section or an XML processing instruction is not read as markup, which is what HTML does | `<![CDATA[raw & <stuff>]]>` reads back `<![CDATA[raw & <stuff]]><p>]]&gt;</p>`; `<?xml version="1.0"?>` reads back `<!--?xml version="1.0"?-->` |
| An empty block gains a `<br>`, and a document that is nothing but one empty paragraph comes back as the empty string | `<p></p>` reads back `<p><br></p>`, `<div></div>` reads back `<div><br></div>`, and `<p>&nbsp;</p>` on its own reads back as nothing at all |
| An internal `data-mce-*` attribute is removed | `<p data-mce-style="color:red">a</p>` reads back `<p>a</p>` |

---

## `history`

| Key | Type | Default | Does |
|---|---|---|---|
| `history.display_limit` | int | `36` | How many recent entries a History node's combo lists, and how many saved files `Image Save` reports back to the frontend. The stored history is not trimmed; this is a display cap. |

---

## `video`

| Key | Type | Default | Does |
|---|---|---|---|
| `video.extra_codecs` | map of code to container extension | `{}` | Registers extra codec codes on the video writer and overrides the container extension of a code already there. For example `{libx265: .mkv}`, or `{avc1: .mp4}` to change where AVC1 is muxed. |

There is nothing to set for ffmpeg. Encoding runs in-process through `av`, which ComfyUI
already requires.

---

## `interface`

| Key | Type | Default | Does |
|---|---|---|---|
| `interface.preview_max_edge` | int | `1024` | Longest edge, in pixels, of the picture a node publishes to its own interface. `0` publishes it at the size the node received it, up to the channel's own ceiling of 8 MB a frame. Image Compare (Advanced) shows both sides at full size, up to 8192 on the longest edge, whatever this is. |

A 3840x2160 frame costs 7.9 MB and 315 ms to hold and encode, and 1.4 MB and 136 ms at 1024.

---

## `threejs`

| Key | Type | Default | Does |
|---|---|---|---|
| `threejs.allow_scripts` | bool | `false` | Lets a Three.js scene carry javascript the browser runs. `false` refuses such a scene at **Three Viewer**, **Three Path Trace Viewer**, **Three Render** and **Three Compile**. |

**Custom Update**, **Custom Object**, **Custom Material**, **Custom Geometry** and **Script
Module** put javascript into the scene they build. That code runs in the ComfyUI page, with
everything the page can reach, and a scene arrives with whatever workflow was opened. Left
`false`, a scene carrying code is refused and the node naming it says so. Every other Three.js
node is unaffected.

Set this to `true` only for workflows you wrote or have read.

---

## `viewer`

| Key | Type | Default | Does |
|---|---|---|---|
| `viewer.install_extensions` | bool | `false` | Unpacks `.zip` view extensions dropped in `<user_dir>/was-node-suite/viewer-extensions/` at startup. Also copies in view extensions cloned into `custom_nodes` as `ComfyUI_Viewer_*`. A package that needs python libraries has them named in the log; install those yourself. |
| `plugins.folders` | list of folders | `[]` | More folders to look for VST3 and CLAP plugins in, beside the standard ones [`docs/AUDIO_PLUGINS.md`](AUDIO_PLUGINS.md) lists. Read while `features.plugins` is on |
| `plugins.separate_process` | `true` or `false` | `false` | `true` runs each VST3 or CLAP plugin in a process of its own, which one that crashes or hangs ends alone. `false` runs them inside ComfyUI and starts no process |
| `viewer.allow_scripts` | bool | `false` | Lets content shown in **Content Viewer** run its own scripts, submit forms and move its frame to another address. `false` shows the content with all of that taken out, and a note above it naming this key. |

Content Viewer shows whatever a workflow wires into it, including text a loader node read from
your disk. Left `false`, that content cannot run code or send anything to another address, and
a link in it opens in a new tab only after you confirm the address. Diagrams, maths,
highlighted code, list tick boxes, the image canvas and the object inspector keep working.
View extensions you installed yourself are unaffected.

The browser learns this setting from each run of a Content Viewer node. Content restored from a
saved workflow shows with its scripts off until the node has run once since ComfyUI started.

Set this to `true` only for workflows you wrote or have read.

---

## `llm`

| Key | Type | Default | Does |
|---|---|---|---|
| `llm.endpoints` | mapping | `{}` | Servers **LLM Provider** and **LLM Embedding Model** offer as `endpoint: <name>`, each `{url, api, key_env}`: `url` an `http` or `https` address, `api` `openai` or `ollama`, `key_env` the environment variable holding its key. A server at an address other than this machine needs `features.network`. |
| `llm.mcp_servers` | mapping | `{}` | MCP servers **LLM MCP Tools** offers, by name. A program on this machine is `{command, args, env, env_from}`: `env` sets variables for it, `env_from` passes on the named variables ComfyUI started with. A server at an address is `{url, headers, bearer_env}`: `bearer_env` names the variable holding its token. An address other than this machine needs `features.network`. |
| `llm.vector_stores` | mapping | `{}` | Servers **LLM Vector Store** offers as `server: <name>`, each `{kind, url, api_key_env}`: `kind` is `qdrant` (left out), `chroma` or `postgres`, `url` an `http` or `https` address, or `postgresql://user@host:port/database`, and `api_key_env` the variable holding its key; Postgres reads its password from `password_env`. Chroma needs `features.chroma`, Postgres needs `features.vector_stores`, and a server other than this machine needs `features.network`. |

The keys each hosted model reads, the model folders and where indexes and conversations are
saved: [`docs/LLM.md`](LLM.md).

---

## `features`

| Group | Extra install | Default | Gates |
|---|---|---|---|
| `features.blip` | none | **on** | `BLIP Analyze Image`, `BLIP Model Loader` |
| `features.clipseg` | none | **on** | `CLIPSeg Masking`, `CLIPSeg Batch Masking`, `CLIPSeg Model Loader` |
| `features.sam` | none | **on** | `SAM Image Mask`, `SAM Model Loader`, `SAM Parameters`, `SAM Parameters Combine` |
| `features.midas` | none | **on** | `MiDaS Depth Approximation`, `MiDaS Model Loader` |
| `features.diffusers` | none. The two nodes load through ComfyUI's own diffusers-format loader | **on** | `Diffusers Model Loader`, `Diffusers Hub Model Down-Loader` |
| `features.network` | none | off | No nodes. Permits the model downloads a node makes when a file it needs is not already on disk, lets **Three Texture URL** load an `http` or `https` address, and lets **Civitai Lookup** in the Power LoRA Loader's LoRA window send a file's SHA-256 to civitai.com and keep the answer and up to four preview pictures in `ComfyUI/user/was-node-suite/civitai_cache` |
| `features.yunet` | none. The detector runs in torch on weights that ship with the pack | **on** | `YuNet Track Model Loader`, `Image Crop Face (YuNet)` |
| `features.document_export` | `python-docx`, `odfdo`, `xhtml2pdf`<br>`pip install -r requirements/document_export.txt` | off | No nodes. Lets `Save DOC` write `.docx`, `.odt` and `.pdf` |
| `features.pssr` | four packages, and a 22 GB checkout placed by hand<br>see [`docs/MODELS.md`](MODELS.md) | off | `Video Super Resolution (PS-SR)` |
| `features.preprocessors` | none. Every answer runs in torch on weights the pack publishes | **on** | `Power Preprocessor`, `Image Remove Background`, `Image Remove Background Model Loader`, `HDR Reconstruct` |
| `features.photoshop` | none. The PSD and TIFF layouts are written and read by the pack | **on** | `Layers Save`, `Layers Load` |
| `features.llm` | the llama-index packages and their providers<br>`pip install -r requirements/llm.txt`<br>GGUF also needs a `llama-cpp-python` build, see [`docs/LLM.md`](LLM.md) | off | Every node under **WAS Suite/LLM**: models, documents, indexes, retrieval, query and chat engines, memory, agents and evaluation |
| `features.vector_stores` | LanceDB, FAISS and the Postgres client<br>`pip install -r requirements/vector_stores.txt` | off | No nodes. Lets **LLM Vector Store** keep an index in LanceDB or FAISS on this machine, or on a Postgres server |
| `features.chroma` | Chroma, with kubernetes, OpenTelemetry, onnxruntime and gRPC<br>`pip install -r requirements/chroma.txt` | off | No nodes. Lets **LLM Vector Store** keep an index in Chroma on this machine or on a Chroma server |
| `features.triton` | Triton, which PyTorch's Linux builds already install<br>`pip install -r requirements/triton.txt` | off | `H3 Stripe Attention`, on NVIDIA GPUs. The same install runs `spark-attn` on the `triton` kernel of **H3 Sparse Attention**, with the flag on or off |
| `features.audio` | none. Runs on torch and scipy, which ComfyUI already installs | **on** | Every node under **WAS Suite/Audio** but the plugin nodes: editing, mixing, metering, effects, synthesizers and MIDI |
| `features.plugins` | none. The host is written in Python. The plugins are those installed on the machine | off | `Synth Plugin`, `Audio Plugin` and `Plugin Knob Motion`, which play VST3 and CLAP plugins. See [`docs/AUDIO_PLUGINS.md`](AUDIO_PLUGINS.md) |
| `features.threejs` | none. three.js ships with the pack, and the browser fetches it only when a scene runs | **on** | The 44 `Three` nodes |
| `features.extras` | none | **on** | The 27 WAS_Extras nodes |
| `features.viewer` | none | **on** | `Content Viewer` and `CV Canvas Compose Batch`, the two nodes shared with the ComfyUI_Viewer pack |

### Model weights

| Group | Model folder | Repository used when nothing is on disk |
|---|---|---|
| `features.blip` | `models/blip` | `Salesforce/blip-image-captioning-base` (captions), `Salesforce/blip-vqa-base` (questions) |
| `features.clipseg` | `models/clipseg` | `CIDAS/clipseg-rd64-refined` |
| `features.sam` | `models/sams`, then `models/sam` | `facebook/sam-vit-huge` / `-large` / `-base`, by `model_size` |
| `features.midas` | `models/midas` | `Intel/dpt-large` (DPT_Large), `Intel/dpt-hybrid-midas` (DPT_Hybrid), `Intel/dpt-swinv2-tiny-256` (DPT_Small) |

---

## `legacy`

| Group | Default | Gates | Superseded by |
|---|---|---|---|
| `legacy.loaders` | **on** | `Checkpoint Loader (Advanced)`, `Checkpoint Loader (Simple, Advanced)`, `Lora Loader (Advanced)`, `unCLIP Checkpoint Loader (Advanced)`, `Upscale Model Loader (Advanced)` | ComfyUI's own `Load Checkpoint`, `Load LoRA`, `unCLIP Checkpoint Loader`, `Load Upscale Model` |
| `legacy.text_type` | **on** | `String to Text`, `Text to String` | Nothing: every text socket is a plain `STRING` already |
| `legacy.core_dupes` | **on** | `Image to Latent Mask`, `Convert Masks to Images`, `Seed (Number Outputs)` | Core `ImageToMask` and `ImageColorToMask`, core `MaskToImage`, ComfyUI's own `Seed` |
| `legacy.dupes` | off | `CLIPSEG2`, listed as **CLIPSeg Tiled Masking** | `CLIPSeg Masking` |
| `legacy.sampling` | **on** | `KSampler (Seed Socket)` | ComfyUI's `KSampler` with a `Seed` node |
| `legacy.switches` | **on** | `CLIP Input Switch`, `CLIP Vision Input Switch`, `Conditioning Input Switch`, `Control Net Model Input Switch`, `Image Input Switch`, `Latent Input Switch`, `Model Input Switch`, `Number Input Switch`, `Text Input Switch`, `Upscale Model Switch`, `VAE Input Switch` | `Tensor Switch` for images, masks and latents; `Model Switch` for models, VAEs and text encoders; `Any Input Switch` for everything else |
| `legacy.cache` | off | `Cache Node`, `Load Cache` | Nothing. They write `.latent`, `.image` and `.conditioning` files into `cache/` beside `config.yaml` and read them back |
| `legacy.debug` | off | `Export API`, `Samples Passthrough (Stat System)` | ComfyUI's **Workflow > Export (API)** menu item; ComfyUI's own system stats endpoint |
| `legacy.superseded` | off | `MiDaS Mask Image` | `Image Remove Background`, `CLIPSeg Masking`, `SAM Image Mask` |

---

## `nodes`

| Key | Type | Default |
|---|---|---|
| `nodes.enable` | list of node ids | `[]` |
| `nodes.disable` | list of node ids | `[]` |

`disable` beats `enable`, and both beat the group flags. Names are node ids, which are frozen,
so an override keeps working across a renamed menu label.

### A workflow using a node that is not loaded

A workflow holding a WAS Node Suite node the server did not load opens a **Disabled WAS Node
Suite nodes** dialog, once per workflow, and writes the same text to the browser console. A muted
or bypassed node is not counted.

| Held back by | The dialog names |
|---|---|
| A `features` or `legacy` group set to false | The group to set to `true`, the nodes it holds back, and the install command where a package the group needs is not installed. With [Open Manager](https://github.com/WASasquatch/open-manager-comfyui) installed, **Confirm** opens the pack there, and its **Optional** tab installs the same group |
| `nodes.disable` | The ids to remove from it |
| A module that failed to import | The ids. The ComfyUI log carries the reason |

The change takes effect after a ComfyUI restart and a page reload. **Settings > WAS Node Suite >
Workflows** turns the dialog off and keeps the console line.
