<div align="center">

<img src="was-node-suite-v3.png" alt="WAS Node Suite v3" width="520">

# WAS Node Suite v3

**954 nodes for ComfyUI. Image, video, 3D, language models and the plumbing between them.**<br>
MIT since 2023 · over a million downloads · nothing installed, nothing fetched unless you ask

![ComfyUI](https://img.shields.io/badge/ComfyUI-Custom_Node-blue) [![Open Manager](https://img.shields.io/badge/Open_Manager-Compatible-yellow)](https://github.com/WASasquatch/open-manager-comfyui) ![License](https://img.shields.io/badge/License-MIT-green) [![Discord](https://img.shields.io/badge/Discord-Open_Nodes-5865F2?logo=discord&logoColor=white)](https://discord.gg/y7FRDaNNun) [![Donate](https://img.shields.io/badge/Donate-PayPal-blue.svg)](https://paypal.me/ThompsonJordan?country.x=US&locale.x=en_US)

**[Install](#install)** · **[What's inside](#highlights-of-what-youll-find)** · **[Hosted services](#hosted-services)** · **[Node reference](NODES.md)** · **[Features](FEATURES.md)** · **[205 example workflows](docs/WORKFLOWS.md)** · **[Models](docs/MODELS.md)** · **[Configuration](docs/CONFIG.md)** · **[Upgrading from v2](#upgrading-from-v2)**

</div>

---

<table>
<tr>
<td colspan="3"><a href="docs/PROCEDURAL.md"><img src="docs/images/readme/procedural.jpg" alt="Procedural Math Functions: a black hole, an owl in neon, crystals, dragon scales, a cave flight, a dancer with a ribbon of light and a kaleidoscope of gems, all built from blocks"></a></td>
</tr>
<tr>
<td width="33%"><a href="docs/BLOCKOUT.md"><img src="docs/images/readme/blockout.jpg" alt="Blockout Scenes: a grey-box dinner for two inset over the candlelit restaurant MiniMax H3 filmed from it"></a></td>
<td width="33%"><a href="docs/H3_COND_TIMELINE.md"><img src="docs/images/readme/prompt-timeline.jpg" alt="Prompt Timeline: a scene's prompt, its preview and the scene strip"></a></td>
<td width="33%"><a href="docs/IMAGE_EDITING.md"><img src="docs/images/readme/image-editing.jpg" alt="Image Editing: a café street changed in three edits, awning, car and flowers"></a></td>
</tr>
<tr>
<td><a href="docs/3D.md"><img src="docs/images/readme/3d-scenes.jpg" alt="3D Scenes: a generated helmet path traced on a mirrored plinth"></a></td>
<td><a href="FEATURES.md#content-viewer"><img src="docs/images/readme/content-viewer.jpg" alt="Content Viewer: a table, a flowchart and a formula rendered in a node"></a></td>
<td><a href="docs/LLM.md"><img src="docs/images/readme/language-models.jpg" alt="Language Models: a chat answering from studio notes on a local Qwen3 4B"></a></td>
</tr>
</table>

---

<div align="center">

## Highlights of What You'll Find

<table>
<tr>
<td colspan="2" valign="top">

<img src="docs/images/readme/icons/procedural-card.png" width="74" align="left">

**[Procedural Math Functions](docs/PROCEDURAL.md)**<br>
Effects, animations, 3D worlds and PBR materials built from blocks: noise, patterns, formulas, points, solids, sound. Live views, a timeline, seamless loops and tiles, shaders in and out, a language model that writes the graph, and [192 blueprints](docs/PROCEDURAL_BLUEPRINTS.md).<br>
<sub>[12 example workflows](docs/WORKFLOWS.md#procedural-math-functions) · [Watch the video](https://youtu.be/91WHuTc1yj0)</sub>

</td>
</tr>
<tr>
<td colspan="2" valign="top">

<img src="docs/images/readme/icons/audio-card.png" width="74" align="left">

**[Music, synths and VST plugins](docs/AUDIO_PLUGINS.md)**<br>
Melodies, chords and drum patterns written as text, 19 instruments, drum kits, weather and film effects made from nothing, MIDI in and out, mixing and mastering. Installed **VST3 and CLAP plugins** play on the canvas with their own knobs and presets, [once switched on](docs/AUDIO_PLUGINS.md#turning-it-on).<br>
<sub>[2 example workflows](docs/WORKFLOWS.md#music-and-sound) · [Features](FEATURES.md#music-drums-and-effects-made-from-nothing)</sub>

</td>
</tr>
<tr>
<td width="50%" valign="top">

<img src="docs/images/readme/icons/generation-card.png" width="74" align="left">

**Image generation and sampling**<br>
Tiled and affine samplers, noise shaping, shift and schedule control, model quantizing, LoRA stacks, Steppe latent upscaling.<br>
<sub>[22 example workflows](docs/WORKFLOWS.md#image-generation-and-sampling)</sub>

</td>
<td width="50%" valign="top">

<img src="docs/images/readme/icons/editing-card.png" width="74" align="left">

**Image editing**<br>
Crop-and-restore edits, edit regions, MiniMax H3 Image, Fibo 2.0, BluePixel 4K.<br>
<sub>[11 example workflows](docs/WORKFLOWS.md#image-editing)</sub>

</td>
</tr>
<tr>
<td valign="top">

<img src="docs/images/readme/icons/looks-card.png" width="74" align="left">

**Photo and film looks**<br>
Raw-style develop, film stocks, a darkroom, looks baked into LUTs.<br>
<sub>[4 example workflows](docs/WORKFLOWS.md#photo-and-film-looks)</sub>

</td>
<td valign="top">

<img src="docs/images/readme/icons/colour-card.png" width="74" align="left">

**Colour, HDR and scopes**<br>
Levels, LUTs, ACES and colour spaces, linear light, HDR video, scopes and charts.<br>
<sub>[6 example workflows](docs/WORKFLOWS.md#colour-hdr-and-scopes)</sub>

</td>
</tr>
<tr>
<td valign="top">

<img src="docs/images/readme/icons/masks-card.png" width="74" align="left">

**Masks, regions and subjects**<br>
Skin, face and subject masks, masks drawn on the picture, subjects followed through a clip.<br>
<sub>[7 example workflows](docs/WORKFLOWS.md#masks-regions-and-subjects)</sub>

</td>
<td valign="top">

<img src="docs/images/readme/icons/layers-card.png" width="74" align="left">

**Filters, layers and preprocessors**<br>
Filters and optics, layer stacks, layered PSD and TIFF, ControlNet preprocessors.<br>
<sub>[10 example workflows](docs/WORKFLOWS.md#filters-layers-and-preprocessors)</sub>

</td>
</tr>
<tr>
<td valign="top">

<img src="docs/images/readme/icons/minimax-card.png" width="74" align="left">

**MiniMax H3 video**<br>
The Prompt Timeline, long videos built a segment or a window at a time, music videos keyed to a song's beats, ad spots from a brief, upscaling, sparse attention, prompt recurrence and steering, per-reference strength, Pika H3 Flex.<br>
<sub>[46 example workflows](docs/WORKFLOWS.md#minimax-h3-video)</sub>

</td>
<td valign="top">

<img src="docs/images/readme/icons/kandinsky-card.png" width="74" align="left">

**Kandinsky 6 video**<br>
Video with sound, and video super-resolution of any length.<br>
<sub>[3 example workflows](docs/WORKFLOWS.md#kandinsky-6-video)</sub>

</td>
</tr>
<tr>
<td valign="top">

<img src="docs/images/readme/icons/video-card.png" width="74" align="left">

**Video editing and restoration**<br>
Edits, transitions and titles, restored footage, faces restored through a shot, dialogue overdubs, audio mixing and beats.<br>
<sub>[14 example workflows](docs/WORKFLOWS.md#video-editing-and-restoration)</sub>

</td>
<td valign="top">

<img src="docs/images/readme/icons/three-card.png" width="74" align="left">

**3D and Three.js**<br>
[Models built from nothing](FEATURES.md#models-built-from-nothing), hair, cloth and things that break, a mannequin that walks to motion capture and speaks a recording, scenes with path tracing, generated models, blockouts, point cloud worlds, Video Blueprint.<br>
<sub>[30 example workflows](docs/WORKFLOWS.md#3d-and-threejs)</sub>

</td>
</tr>
<tr>
<td valign="top">

<img src="docs/images/readme/icons/text-card.png" width="74" align="left">

**Prompts and text**<br>
Prompt terminology, a style library, a system prompt library, text, lists and dictionaries.<br>
<sub>[9 example workflows](docs/WORKFLOWS.md#prompts-and-text)</sub>

</td>
<td valign="top">

<img src="docs/images/readme/icons/language-card.png" width="74" align="left">

**Language models and Llama-Index**<br>
Local and hosted models, documents, indexes, retrieval, chat, memory, tools and agents.<br>
<sub>[11 example workflows](docs/WORKFLOWS.md#language-models-and-llama-index)</sub>

</td>
</tr>
<tr>
<td valign="top">

<img src="docs/images/readme/icons/files-card.png" width="74" align="left">

**Files, datasets and documents**<br>
Archives, folders, captioned training sets checked and fixed, a pose library, document export, reference pictures, clips and sounds on cards.<br>
<sub>[8 example workflows](docs/WORKFLOWS.md#files-datasets-and-documents)</sub>

</td>
<td valign="top">

<img src="docs/images/readme/icons/logic-card.png" width="74" align="left">

**Logic, loops and apps**<br>
Comparisons, switches, For and While loops, gates, numbers, apps built from a graph.<br>
<sub>[10 example workflows](docs/WORKFLOWS.md#logic-loops-and-apps)</sub>

</td>
</tr>
</table>

## **Runs natively through ComfyUI**. No wrappers. _No Diffusers._

<img src="docs/images/readme/icons/minimax.png" width="48" title="MiniMax H3 and H3 Image">&nbsp;
<img src="docs/images/readme/icons/kandinsky.png" width="48" title="Kandinsky 6 and Kandinsky 6 VSR">&nbsp;
<img src="docs/images/readme/icons/vivo.png" width="48" title="vivo BluePixel 4K"><br>
<sub>MiniMax H3 · Kandinsky 6 · vivo BluePixel 4K · Fibo 2.0 · MOSS-Image · FLUX 3 Image Klein · Qwen 4 text encoder</sub>


### See **[FEATURES.md](FEATURES.md)**, and every node with its inputs, outputs and tooltips is in **[NODES.md](NODES.md)**.

---

## Why WAS-NS

<font size="3">**One of the first packs to put hundreds of nodes into ComfyUI users' and businesses' hands, rebuilt from the ground up for a modern ComfyUI**<br>
Since 2023, over a million downloads on Comfy Registry alone, and in daily use by thousands of people.</font>


<table>
<tr>
<td width="50%" valign="top">

### 🎬 The whole pipeline in one pack
Write it with a language model, generate it, edit it, grade it, film it, upscale it, cut it to
music and save it, without leaving ComfyUI. 954 nodes, 205 example workflows ready to open.

</td>
<td width="50%" valign="top">

### 🆓 Free for anything
MIT since the first commit. Use it, change it, teach with it, build a product on it, run it in
paid services. The 176 third-party files it bundles each ship with their own licence.
[docs/THIRD_PARTY.md](docs/THIRD_PARTY.md)

</td>
</tr>
<tr>
<td valign="top">

### 🚀 New models, native
MiniMax H3, Kandinsky 6, Fibo 2.0, BluePixel 4K and MOSS-Image run on ComfyUI's own model
loading and memory management, in int8, W6A8 and W4A8 as well as full precision.

</td>
<td valign="top">

### 🪶 Lean by design
Nothing to install beyond a clone. No packages by default, nothing pulled from a git URL, and no
download unless you switch the network on. Optional groups stay off until you want them.

</td>
</tr>
<tr>
<td valign="top">

### 🛡️ Safe to host
No outbound request unless allowed, no process started, no package installed at run time. Every
file a node names is checked against an allowlist first, and API keys never ride in a workflow.
[SECURITY.md](SECURITY.md)

</td>
<td valign="top">

### 🔍 Nodes that show their work
Panels draw before and after, size changes, what a loader read and what a run measured, right on
the node. No extra preview wiring to see whether it worked.

</td>
</tr>
<tr>
<td valign="top">

### 📦 Weights hosted, links included
Example workflows name every model they load, so ComfyUI offers each missing file with its download
address. [docs/MODELS.md](docs/MODELS.md)

</td>
<td valign="top">

### 🔁 Saved workflows still open
Old settings are carried onto the new widgets as a workflow loads.
213 of the 220 v2 node ids are unchanged: [Upgrading from v2](#upgrading-from-v2)

</td>
</tr>
</table>

---

## Hosted services

The pack's language model, embedding and tool nodes reach hosted APIs with a key read from an
environment variable. A workflow never carries a key. **[docs/LLM.md](docs/LLM.md)** lists each
variable and address.

| Kind | Services |
|---|---|
| Language models | OpenAI · Anthropic · Google Gemini · Groq · DeepSeek · xAI · Mistral · OpenRouter · Together AI · Fireworks AI · Perplexity · Cerebras · NVIDIA |
| Embeddings | OpenAI · Google Gemini |
| Agent web search | Tavily · Brave Search · Monid |
| Servers on your machine | Ollama · LM Studio · vLLM · llama.cpp server, plus any OpenAI-compatible endpoint in `config.yaml` |
| 3D generators | Models from ComfyUI's Tripo, Hunyuan3D, Meshy and Rodin nodes go straight into a Three.js scene with **Three Load Model** |

The same nodes also run fully local: GGUF files, Hugging Face folders, and the Qwen3 or Gemma
already loaded inside a core **Load CLIP**.

---

## Install

> [!WARNING]
> Install v3 by cloning or through [Open Manager](https://github.com/WASasquatch/open-manager-comfyui). ComfyUI Manager can silently replace it with an outdated copy.

</div>

```sh
cd ComfyUI/custom_nodes
git clone https://github.com/WASasquatch/was-node-suite-comfyui.git
```

<div align="center">

Requires **ComfyUI 0.14.0+** and **Python 3.10+**. That is the whole basic default install.

Five optional groups need packages and start off: `llm`, `vector_stores`, `chroma`, `triton` and
`document_export`. Install their requirements file, then turn the group on in `config.yaml`:
**[docs/CONFIG.md](docs/CONFIG.md#features)**. Open Manager installs them from the pack's
**Optional** tab.

---

## Upgrading from v2

213 of the 220 v2 node ids are unchanged, and a workflow saved before v3 is carried across as it
loads. Four retired nodes come back through ComfyUI's replace button, and five removed ones open
as red boxes. What changed, node by node: **[docs/UPGRADING.md](docs/UPGRADING.md)**.

---

<div align="center">

**[Security](SECURITY.md)** · **[Third-party code](docs/THIRD_PARTY.md)** · **[Contributing](docs/CONTRIBUTING.md)** · **[Discord](https://discord.gg/y7FRDaNNun)** · **[Donate](https://paypal.me/ThompsonJordan?country.x=US&locale.x=en_US)**

<a href="https://github.com/WASasquatch/was-node-suite-comfyui/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=WASasquatch/was-node-suite-comfyui" />
</a>

<sub>MiniMax, Kandinsky and vivo names and logos belong to their owners and mark the models the pack runs; no endorsement is implied.</sub>

</div>

</div>