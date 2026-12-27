# Third-party code in the pack

The suite is MIT, see [`LICENSE`](../LICENSE). Everything bundled with it keeps its own licence
text in the folder it ships in, and nothing here is fetched from the internet while ComfyUI
runs.

| Component | Licence and copyright | What it is here for | Licence text |
|---|---|---|---|
| [HugeRTE](https://hugerte.org/) 1.0.12 | MIT, Ephox Corporation DBA Tiny Technologies, Inc., and the HugeRTE contributors | The editor **Rich Text Editor** draws on the node, in [`web/vendor/hugerte/`](../web/vendor/hugerte/) | [`license.txt`](../web/vendor/hugerte/license.txt) |
| ⤷ [DOMPurify](https://github.com/cure53/DOMPurify) 3.4.11, compiled into two HugeRTE files | MPL-2.0 **or** Apache-2.0, Dr.-Ing. Mario Heiderich, Cure53 and other contributors | The sanitiser HugeRTE's `xss_sanitization` runs | [`LICENSE-MPL-2.0.txt`](../web/vendor/hugerte/LICENSE-MPL-2.0.txt), [`LICENSE-APACHE-2.0.txt`](../web/vendor/hugerte/LICENSE-APACHE-2.0.txt) |
| [three.js](https://threejs.org/) r185 | MIT, three.js authors | The renderer, scene graph and loaders the Three.js nodes draw with, in [`web/vendor/three/`](../web/vendor/three/). The nodes are off until `features.threejs` is on | [`LICENSE`](../web/vendor/three/LICENSE), [`NOTICE.md`](../web/vendor/three/NOTICE.md) |
| ⤷ [meshoptimizer](https://github.com/zeux/meshoptimizer) 1.1 decoder | MIT, Arseny Kapoulkine | Reads models compressed with `EXT_meshopt_compression`, such as a Tripo model saved with `compress` on. Taken with three.js | [`meshopt_decoder.LICENSE.md`](../web/vendor/three/libs/meshopt_decoder.LICENSE.md) |
| ⤷ [Draco](https://github.com/google/draco) glTF decoder | Apache-2.0, Google | Reads models compressed with `KHR_draco_mesh_compression`, as WebAssembly in [`web/vendor/three/libs/draco/`](../web/vendor/three/libs/draco/). Taken with three.js | [`LICENSE`](../web/vendor/three/libs/draco/LICENSE) |
| [three-gpu-pathtracer](https://github.com/gkjohnson/three-gpu-pathtracer) 0.0.24 | MIT, Garrett Johnson | The tracer **Three Path Trace Render** renders with, in [`web/vendor/pathtracer/`](../web/vendor/pathtracer/). Loaded only when a frame is traced | [`LICENSE.pathtracer`](../web/vendor/pathtracer/LICENSE.pathtracer), [`NOTICE.md`](../web/vendor/pathtracer/NOTICE.md) |
| ⤷ [three-mesh-bvh](https://github.com/gkjohnson/three-mesh-bvh) 0.9.14 | MIT, Garrett Johnson | The hierarchy the tracer traces against, taken with it | [`LICENSE.mesh-bvh`](../web/vendor/pathtracer/LICENSE.mesh-bvh) |
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT, Shiqi Yu | The face detector **Image Crop Face (YuNet)** uses, as weights converted to safetensors in [`modules/data/models/`](../modules/data/models/) | [`models/LICENSE`](../modules/data/models/LICENSE) |
| [Marigold IID](https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1) | Open RAIL++-M, PRS ETH Zürich | The two token empty prompt embedding the intrinsic maps on **Power Preprocessor** condition on, read out of the checkpoints' own text encoder into [`modules/data/models/`](../modules/data/models/). The checkpoints themselves are downloaded, not bundled | [`models/LICENSE`](../modules/data/models/LICENSE) |
| [MakeHuman](https://github.com/makehumancommunity/makehuman) and [MPFB2](https://github.com/makehumancommunity/mpfb2) assets | CC0 1.0, public domain, the MakeHuman project | The base mesh, adult body shapes, facial shapes, joint places and skin weights **Character Mannequin** builds a figure from, packed into [`modules/data/figure/`](../modules/data/figure/). None of either project's program code is used | [`figure/LICENSE`](../modules/data/figure/LICENSE) |
| [wav2vec 2.0 for phonemes](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) | Apache-2.0, Meta AI | The list of sounds the model **Character Lip Sync** hears with can answer, in [`modules/data/speech/sounds.txt`](../modules/data/speech/sounds.txt). The weights are downloaded, not bundled, and run through ComfyUI's own network | |
| [GRID audio-visual speech corpus](https://zenodo.org/records/3625687) | CC BY 4.0, Martin Cooke, Jon Barker, Stuart Cunningham and Xu Shao | How far, how fast and how long lips move for each kind of sound in **Character Lip Sync**, measured on 12 of its speakers and on public domain addresses. No recording or picture is bundled | |
| [CMU Graphics Lab Motion Capture Database](http://mocap.cs.cmu.edu), as BVH by [Bruce Hahne](https://github.com/una-dinosauria/cmu-mocap) | Free for research and commercial use, no restrictions, Carnegie Mellon University | One walk, clip 07_01, which an example graph plays, in [`docs/workflows/`](workflows/cmu_07_01_walk.bvh). The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217 | |
| [EMA-VFI](https://github.com/MCG-NJU/EMA-VFI) | Apache-2.0, Zhang, Zhu, Wang, Chen, Wu and Wang | The network **EMA-VFI Frame Interpolation** runs, vendored in [`modules/vendor/ema_vfi/`](../modules/vendor/ema_vfi/). No weights are bundled | [`LICENSE`](../modules/vendor/ema_vfi/LICENSE), [`NOTICE.md`](../modules/vendor/ema_vfi/NOTICE.md) |
| [Beat This!](https://github.com/CPJKU/beat_this) | MIT, Institute of Computational Perception, JKU Linz | The beat and downbeat tracker **Audio Beat Map** runs, vendored in [`modules/vendor/beat_this/`](../modules/vendor/beat_this/). No weights are bundled | [`LICENSE`](../modules/vendor/beat_this/LICENSE), [`NOTICE.md`](../modules/vendor/beat_this/NOTICE.md) |
| [SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT) | BSD-3-Clause, Princeton Vision & Learning Lab | The optical flow network **Video Motion Model Loader** builds, vendored in [`modules/vendor/sea_raft/`](../modules/vendor/sea_raft/). No weights are bundled | [`LICENSE`](../modules/vendor/sea_raft/LICENSE), [`NOTICE.md`](../modules/vendor/sea_raft/NOTICE.md) |
| [FlowSeek](https://github.com/mattpoggi/flowseek) | Apache-2.0, Poggi and Tosi | The depth-aware optical flow network the same loader builds, vendored in [`modules/vendor/flowseek/`](../modules/vendor/flowseek/), with the Depth Anything V2 and DINOv2 parts it runs (Apache-2.0). No weights are bundled | [`LICENSE`](../modules/vendor/flowseek/LICENSE), [`NOTICE.md`](../modules/vendor/flowseek/NOTICE.md) |
| [MiniMax H3 latent upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) | MIT, LBH-123-AI | The network **H3 Upscale Video** enlarges the latent with, vendored in [`modules/vendor/h3_latent_upscaler/`](../modules/vendor/h3_latent_upscaler/). No weights are bundled | [`LICENSE`](../modules/vendor/h3_latent_upscaler/LICENSE), [`NOTICE.md`](../modules/vendor/h3_latent_upscaler/NOTICE.md) |
| [Steppe](https://github.com/TensorForger/ComfyUI-Steppe) 1.2.0 | MIT, TensorForger | The Steppe latent upscalers and the MiniMax H3 Image to FLUX.2 latent translator behind **Load Steppe Upscaler**, **Steppe Upscale Latent**, **Load Steppe Translator**, **Steppe Translate Latent**, **Steppe Measure HFF** and **H3 Steppe VAE**, vendored in [`modules/vendor/steppe/`](../modules/vendor/steppe/). No weights are bundled: the upscalers, from [Steppe-Wan2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1) and [Steppe-Flux.2](https://huggingface.co/TensorForger/Steppe-Flux.2), are MIT, and the translators, from [Steppe-H3-to-Flux.2](https://huggingface.co/TensorForger/Steppe-H3-to-Flux.2), are under the MiniMax-H3-Image Community License | [`LICENSE`](../modules/vendor/steppe/LICENSE), [`NOTICE.md`](../modules/vendor/steppe/NOTICE.md) |
| ⤷ [Wan 2.1 VAE](https://github.com/Wan-Video/Wan2.1) latent statistics | Apache-2.0, Wan Team, Alibaba Group | The per-channel latent mean and standard deviation the Wan 2.1 upscalers normalise with, taken with Steppe in `latent_spaces.py` | [`NOTICE.md`](../modules/vendor/steppe/NOTICE.md) |
| [DopeRef](https://huggingface.co/CCP6/DopeRef) | MiniMax H3 Community License, Dopamine (CCP6) | The fl2va and Ref2VA hybrid recipe **H3 Ref2VA Patch** applies: Ref2VA's prompt refiner and prompt projection, Ref2VA's AdaLN on blocks 25 to 49 rebased onto fl2va's time table, and a sparse half-strength blend of Ref2VA's largest attention changes on blocks 35 to 49. The patch file is downloaded from [WAS/was-node-suite-weights](https://huggingface.co/WAS/was-node-suite-weights/tree/main/models/minimax_h3), not bundled | [`NOTICE.md`](https://huggingface.co/WAS/was-node-suite-weights/blob/main/models/minimax_h3/NOTICE.md) |
| [Kandinsky 6](https://github.com/kandinskylab/kandinsky-6) | MIT, Kandinsky Lab | The video and audio transformer and the PiFlow policy the Kandinsky 6 nodes run, vendored in [`modules/vendor/kandinsky6/`](../modules/vendor/kandinsky6/). No weights are bundled | [`LICENSE`](../modules/vendor/kandinsky6/LICENSE), [`NOTICE.md`](../modules/vendor/kandinsky6/NOTICE.md) |
| ⤷ [MMAudio](https://github.com/hkchengrex/MMAudio) | MIT, Sony Research Inc. | The audio autoencoder **Kandinsky 6 Audio VAE Loader** builds, taken with Kandinsky 6 | [`LICENSE.mmaudio`](../modules/vendor/kandinsky6/licenses/LICENSE.mmaudio) |
| ⤷ [BigVGAN](https://github.com/NVIDIA/BigVGAN) | MIT, NVIDIA Corporation, with the MIT, Apache-2.0 and BSD-3-Clause notices of the projects it carries | The vocoder that loader builds, taken with Kandinsky 6 | [`LICENSE.bigvgan`](../modules/vendor/kandinsky6/licenses/LICENSE.bigvgan), `LICENSE.bigvgan_1` to `_8` beside it |
| [transformers](https://github.com/huggingface/transformers), EmbeddingGemma 2 | Apache-2.0, The Hugging Face team | The EmbeddingGemma 2 text and vision towers and picture preprocessing **Image Library Search** runs, ported in [`modules/vendor/embedding_gemma2/`](../modules/vendor/embedding_gemma2/). No weights are bundled | [`LICENSE`](../modules/vendor/embedding_gemma2/LICENSE), [`NOTICE.md`](../modules/vendor/embedding_gemma2/NOTICE.md) |
| [Shot Reader v2](https://huggingface.co/voyager-so/shot-reader-v2) | Apache-2.0, Voyager | The prompt, schema note and frame-geometry line **Video Blueprint** asks Shot Reader v2 with, vendored in [`modules/vendor/shot_reader/`](../modules/vendor/shot_reader/). No weights are bundled | [`LICENSE`](../modules/vendor/shot_reader/LICENSE), [`NOTICE.md`](../modules/vendor/shot_reader/NOTICE.md) |
| [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) | MIT, Baidu | The SAM and CLIP image encoder **Image to SVG** reads a picture with, vendored in [`modules/vendor/unlimited_svg/`](../modules/vendor/unlimited_svg/). The decoder is the pack's own. No weights are bundled | [`LICENSE`](../modules/vendor/unlimited_svg/LICENSE), [`NOTICE.md`](../modules/vendor/unlimited_svg/NOTICE.md) |
| [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | Apache-2.0, Alibaba Cloud | The text encoder's final norm weight, 3,584 numbers, which the Kandinsky 6 model applies to its prompts, in [`modules/data/models/`](../modules/data/models/) | [`models/LICENSE`](../modules/data/models/LICENSE) |
| [Prism.js](https://prismjs.com/) | MIT, Lea Verou | Syntax highlighting in the **Content Viewer** | [`code_scripts/LICENSE`](../web/viewer/views/code_scripts/LICENSE) |
| [KaTeX](https://katex.org/) 0.16.9 | MIT, Khan Academy and other contributors | Maths in the viewer's Markdown view | [`markdown_scripts/LICENSE`](../web/viewer/views/markdown_scripts/LICENSE) |
| [Mermaid](https://mermaid.js.org/) 10.9.5 | MIT, Knut Sveidqvist and contributors | Diagrams in the viewer's Markdown view | [`markdown_scripts/LICENSE`](../web/viewer/views/markdown_scripts/LICENSE) |
| ⤷ [DOMPurify](https://github.com/cure53/DOMPurify) 3.2.4, bundled into `mermaid.min.txt` | MPL-2.0 **or** Apache-2.0, Dr.-Ing. Mario Heiderich, Cure53 and other contributors | Mermaid's own sanitising of the SVG it builds | [`LICENSE-MPL-2.0.txt`](../web/viewer/views/markdown_scripts/LICENSE-MPL-2.0.txt), [`LICENSE-APACHE-2.0.txt`](../web/viewer/views/markdown_scripts/LICENSE-APACHE-2.0.txt) |
| [ZenTrainer](https://github.com/Nynxz/ZenTrainer) | MIT, Nynxz | The picture flags, near-duplicate pairs, health scores and caption phrase counts **Dataset Health** and **Caption Statistics** measure, ported into [`modules/dataset/health.py`](../modules/dataset/health.py) and [`modules/prompt/caption_stats.py`](../modules/prompt/caption_stats.py), and the score radar and phrase bars their panels draw | [`LICENSE.zentrainer`](../modules/dataset/LICENSE.zentrainer) |
| [meshoptimizer](https://github.com/zeux/meshoptimizer) decoders | MIT, Arseny Kapoulkine | The vertex, index and filter decoders of `EXT_meshopt_compression` that **3D Model Load** and the other 3D nodes read compressed glTF and VRM files with, ported into [`modules/model3d/gltf.py`](../modules/model3d/gltf.py) | [`LICENSE.meshoptimizer`](../modules/model3d/LICENSE.meshoptimizer) |
| [MikkTSpace](https://github.com/mmikk/MikkTSpace) | zlib, Morten S. Mikkelsen | The tangent frames **Mesh Bake Textures** bakes normal maps in, ported into [`modules/mesh/tangents.py`](../modules/mesh/tangents.py), which says so in its first line | [`LICENSE.mikktspace`](../modules/mesh/LICENSE.mikktspace) |
| [three-vrm](https://github.com/pixiv/three-vrm) | MIT, pixiv Inc. | The VRM 0.x to VRM 1.0 conversions **3D Model Load** applies to a VRM 0.x avatar, its MToon shading factors among them, ported into [`modules/model3d/vrm.py`](../modules/model3d/vrm.py) | [`LICENSE.three-vrm`](../modules/model3d/LICENSE.three-vrm) |
| [KaTeX fonts](https://katex.org/) | SIL Open Font License 1.1, Design Science, Inc. and Khan Academy | The six `.woff2` faces KaTeX sets maths in, in [`web/viewer/fonts/`](../web/viewer/fonts/) | [`fonts/LICENSE`](../web/viewer/fonts/LICENSE) |
| [DejaVu](https://github.com/dejavu-fonts/dejavu-fonts) 2.37 | Bitstream Vera and Arev, Bitstream Inc. and Tavmjong Bah, with the DejaVu changes in the public domain | Four faces **Image Draw Text** renders with, in [`modules/data/fonts/dejavu/`](../modules/data/fonts/dejavu/) | [`dejavu/LICENSE`](../modules/data/fonts/dejavu/LICENSE), [`AUTHORS`](../modules/data/fonts/dejavu/AUTHORS) |
| [Liberation](https://github.com/liberationfonts/liberation-fonts) 2.1.5 | SIL Open Font License 1.1, Red Hat, Inc., with digitized data copyright Google Corporation | Four faces metric-compatible with Arial, Times New Roman and Courier New, in [`modules/data/fonts/liberation/`](../modules/data/fonts/liberation/) | [`liberation/LICENSE`](../modules/data/fonts/liberation/LICENSE), [`AUTHORS`](../modules/data/fonts/liberation/AUTHORS) |
| [Aileron](https://www.dotcolon.net/font/aileron) 1.102 | CC0 1.0, public domain, Sora Sagano (dot colon) | The first font **Text Encode Fibo 2** draws a caption's text with where Pillow's built-in font lacks a character, as Fibo 2.0's training did, in [`modules/data/fibo2/`](../modules/data/fibo2/) | [`LICENSE-Aileron.txt`](../modules/data/fibo2/LICENSE-Aileron.txt) |
| [DejaVu Sans](https://github.com/dejavu-fonts/dejavu-fonts), Bria's copy | Bitstream Vera and Arev, Bitstream Inc. and Tavmjong Bah, with the DejaVu changes in the public domain | The second font it draws with, the file Bria publishes beside Fibo 2.0, in [`modules/data/fibo2/`](../modules/data/fibo2/) | [`LICENSE-DejaVu.txt`](../modules/data/fibo2/LICENSE-DejaVu.txt) |
| [ACES Output Transforms](https://github.com/aces-aswf/aces-output) 2.0 | Apache-2.0, Contributors to the ACES Project | The ACES 2.0 Output Transform **Image ACES Output** renders with, ported from the Academy's reference into [`modules/image/aces_output.py`](../modules/image/aces_output.py) | [`LICENSE.aces`](../modules/image/LICENSE.aces) |
| [OpenColorIO](https://github.com/AcademySoftwareFoundation/OpenColorIO) 2.6.0 | BSD-3-Clause, Contributors to the OpenColorIO Project | Its ACES 2.0 building blocks, which the same port follows where they match the reference | [`LICENSE.opencolorio`](../modules/image/LICENSE.opencolorio) |
| [LiteCa](https://github.com/samynhn/LiteCa) | Apache-2.0, Mian-Heng Shan | The forecasters, the gate factorisation, the correction fit, the step schedules and the five host schedules **LiteCa Feature Cache** runs, ported into [`modules/model/liteca/`](../modules/model/liteca/) | [`LICENSE.liteca`](../modules/model/liteca/LICENSE.liteca), [`NOTICE.md`](../modules/model/liteca/NOTICE.md) |

Fourteen of the components are MIT in their own code, and two of those compile in a copy of
DOMPurify, which is dual licensed `MPL-2.0 OR Apache-2.0`. Of the rest, seven are Apache-2.0, two
are BSD-3-Clause, one is zlib, two are under the SIL Open Font License, two are Bitstream Vera with Arev, two
are public domain under CC0, one is Open RAIL++-M, and one is the MiniMax H3 Community License.
All of those permit redistribution. MPL-2.0 is the only copyleft licence here and its conditions
are file level, reaching the two files DOMPurify is compiled into and nothing beside them;
complying with Apache-2.0 instead satisfies the same component. Open RAIL++-M covers 8 KB of
precomputed numbers rather than any model, and is the only licence here carrying use
restrictions. The two font licences ask that the licence and copyright travel with the files,
which is what the `LICENSE` and `AUTHORS` beside each family are, and the OFL reserves the
Liberation names against modified copies. These are unmodified.

Counting every file rather than every component, the pack carries 187 third-party files, 29.2 MB
of the repository: browser libraries, fonts, the eight face cascades, three sets of weights, seven
networks, one prompt and one human figure. ZenTrainer, the meshoptimizer decoders, MikkTSpace and the three-vrm conversions
are not among them: they are ported into the pack's own modules, and their licences ship beside
them.

## Ideas from other projects

These nodes follow methods other people published. No code is taken from them, so no licence
travels with the pack.

| Idea | From | Where it is here |
|---|---|---|
| A window's first frame held at the start of every later window, its "keystone" | [roycho87](https://github.com/roycho87), [Geiru Context Suite](https://github.com/roycho87/geiru_context_suite) | `anchor_frame`, `anchor_frame_step` and `anchor_latent` on **MiniMax H3 Context Windows** and **MiniMax H3 Context Window Prompts**, `anchor_frame` on **H3 Structure Context Windows**, and **H3 Anchor Frame** in extend loops |
| Video rows regrouped per head into 64-row tiles by a landmark tree over their keys in the queries' second-moment metric, each query tile reading its top tiles exactly and every other tile through one anchor-weighted summary key carrying its log-mass, in one softmax: Spark-Attn | Tang, Fu et al., [arXiv 2611.24256](https://arxiv.org/abs/2611.24256), [Spark-H3](https://github.com/zechengtang/Spark-H3) | `spark-attn` on the `triton` kernel of **H3 Sparse Attention** |
| Edit prompts that name each reference picture `<Picture N>` and each thing in it `<Subject N>`, state the target and what each Subject keeps, then the changed detail | [MiniMax-H3-Image](https://github.com/MiniMax-AI/MiniMax-H3-Image), its `h3-image-prompt-writing` skill | The built-in **MiniMax H3 Image Edit Prompt Writer** skill in the system prompt library |
| Attention shifted toward that frame in the lighting blocks `31-33, 36-44, 47`, its Keystone Attention | [roycho87](https://github.com/roycho87), [Geiru Context Suite](https://github.com/roycho87/geiru_context_suite) | `anchor_attention`, `anchor_attention_blocks` and `anchor_attention_from` on **MiniMax H3 Context Windows** and **MiniMax H3 Context Window Prompts**, and `anchor_attention` on **H3 Anchor Frame** |
| The first window's last single frame held after the end of every later window from a set step, its capstone | [roycho87](https://github.com/roycho87), [Geiru Context Suite](https://github.com/roycho87/geiru_context_suite) | `back_anchor` and `back_anchor_step` on **MiniMax H3 Context Windows** and **MiniMax H3 Context Window Prompts** |
| The early steps sampled one window after another, each held to the frames of the one before, and the last steps over the whole clip together: hybrid windows after Rolling Diffusion | [JalenBrunson](https://github.com/Jalen-Brunson), [ComfyUI-HybridWindows](https://github.com/Jalen-Brunson/ComfyUI-HybridWindows); Rolling Diffusion ([Ruhe et al., 2024](https://arxiv.org/abs/2402.09470)) | `chain_until` on **MiniMax H3 Context Windows** and **MiniMax H3 Context Window Prompts** |
| Part of each step's noise put back on the held frames, fading to none at the join, linear, eased or a four-latent taper scaled by the next noise level over the current one: context noise | ethanfel, as carried in [roycho87](https://github.com/roycho87), [Geiru Context Suite](https://github.com/roycho87/geiru_context_suite) | `carry_noise` and `carry_spread` on **MiniMax H3 Context Windows** and **MiniMax H3 Context Window Prompts** |
| The sound sampled first over a 64 pixel picture, then held while the picture is sampled | [roycho87](https://github.com/roycho87), [Geiru Context Suite](https://github.com/roycho87/geiru_context_suite) | `sound_first` on **MiniMax H3 Context Windows** and **MiniMax H3 Context Window Prompts** |
| A long clip made one window a run, each window approved, made again, rewound to or replaced before a blended finish: Window Director | [roycho87](https://github.com/roycho87), [Geiru Context Suite](https://github.com/roycho87/geiru_context_suite) | **MiniMax H3 Window Director** |
| A high-resolution pass whose early steps take their broad shapes from the upscaled low-resolution result, easing off as the noise falls | DiffuseHigh's structure guidance ([Kim et al., 2024](https://arxiv.org/abs/2406.18459)), DemoFusion's skip residual ([Du et al., 2024](https://arxiv.org/abs/2311.16973)) | **Refine Hold** |
| A source clip held in the top strip of a taller canvas under a zero noise mask, so H3 redraws the bottom copying its motion, timing and camera, chained piece by piece: side-by-side latent pinning | [LucianoCirino](https://github.com/LucianoCirino), [H3 side by side chain](https://github.com/LucianoCirino/h3-side-by-side-chain) | **H3 Pin Video**, and the `crop_*` and `frame_limit` inputs of **H3 Decode Video** that keep only the redrawn part |
| Several prompts played in turn inside one clip, each heard only around its own frames through a penalty on its text tokens in attention, under a global prompt: Prompt Relay | [GordonChen19](https://github.com/GordonChen19), [Prompt-Relay](https://github.com/GordonChen19/Prompt-Relay), CVPR Workshops 2026 | **MiniMax H3 Prompt Relay**, and beat prompts on **MiniMax H3 Conditioning** |
| A direction in the prompt space made from prompt pairs that differ in one quality, added at a strength like a slider, and its file format: Dials | [aimatlow](https://github.com/matlowai), [ComfyUI-MAINodes](https://github.com/matlowai/ComfyUI-MAINodes), [H3-Dials](https://huggingface.co/MATLOWAI/H3-Dials) | **H3 Make Dial**, **H3 Make Dial from Pictures**, **H3 Combine Dials**, **H3 Load Dial** and **H3 Apply Dial** |
| A drawn timing curve played as a synthetic sound and held in MiniMax H3's audio for part of sampling, so the picture moves on its events | [Nekodificador](https://github.com/Nekodificador), [NKD Basic Tools](https://github.com/Nekodificador/ComfyUI-NKD-Basic-Tools) | **Beat Guide Audio** and **H3 Audio Guide** |

## Verifying a copy

`web/vendor/MANIFEST.json` records a SHA-256 for every file under `web/vendor/`, with the npm
package and version each directory was taken from. Fetch that package and compare digests to
confirm a copy is unmodified.

## Where DOMPurify sits

DOMPurify is not a file of its own. It is compiled into three files, each carrying DOMPurify's own
`@license` line, and each copy runs from that comment to the end of the sanitiser it introduces:

| File | Whole file | The DOMPurify copy in it | Share |
|---|---|---|---|
| `web/vendor/hugerte/hugerte.min.mjs` | 472,604 bytes | 58,147 bytes, at offsets 184,972 to 243,119 | 12.3% |
| `web/vendor/hugerte/themes/silver/theme.min.mjs` | 448,049 bytes | 58,144 bytes, at offsets 103,327 to 161,471 | 13.0% |
| `web/viewer/views/markdown_scripts/mermaid.min.txt` | 3,338,725 bytes | 22,720 bytes, at offsets 106,243 to 128,963 | 0.7% |

That is 116,291 bytes of MPL-2.0 or Apache-2.0 in the HugeRTE pair, 8.6 per cent of the
1,353,824 bytes of HugeRTE the pack ships. Everything else in `web/vendor/hugerte/` is MIT.
Upstream declares the choice as `(MPL-2.0 OR Apache-2.0)`, so satisfying either is enough. Both
texts ship in both directories with their SHA-256 beside them.

## The rest of the bundles

**`mermaid.min.txt` is Mermaid's whole dependency tree** in one file: js-yaml 4.1.0, cytoscape.js
with its cose-bilkent layout, a second copy of KaTeX at 0.16.11, and four small helpers. All MIT,
each with its notice intact and listed in
[the licence file beside it](../web/viewer/views/markdown_scripts/LICENSE). The KaTeX version in
the table above is the standalone copy the viewer loads.

**HugeRTE is a fork of TinyMCE**, taken while TinyMCE 6 was MIT and kept MIT after TinyMCE 7
moved to GPLv2 or commercial. A Tiny Technologies copyright appears in an MIT file. The pack
keeps 19 of the 217 published files, bytes unchanged;
[`web/vendor/hugerte/README.md`](../web/vendor/hugerte/README.md) lists what was taken. Prism.js
states no version in the files that ship.

**The eight Haar and LBP cascades** in
[`modules/data/cascades/`](../modules/data/cascades/) that **Image Crop Face** reads:
six are OpenCV's own under the Intel Open Source Computer Vision Library licence,
`haarcascade_upperbody.xml` is copyright Hannes Kruppa and Bernt Schiele of ETH Zurich under the
same BSD-style terms, and `lbpcascade_animeface.xml` is MIT, copyright nagadomi. Each carries its
full licence text inside the `.xml`.

**The YuNet face model** ships with the pack in [`modules/data/models/`](../modules/data/models/),
as safetensors converted from the ONNX release, with the MIT text beside it in
[`LICENSE`](../modules/data/models/LICENSE). Nothing is downloaded to use it.

**The Marigold empty prompt embedding** ships beside it as
`marigold_empty_prompt.safetensors`, 8,280 bytes holding one 1 x 2 x 1024 single precision
tensor. It is what the Marigold checkpoints' own CLIP text encoder answers for the empty
prompt, identical in both repositories, so the intrinsic maps need neither that 649 MB
encoder nor its tokeniser. Open RAIL++-M, which the
Marigold repositories release their weights under, claims no rights in output generated with
the model, and its use restrictions reach any use of that output.

The software licences here place no conditions on what you make with the suite. Documents,
captions and images you produce are yours. Open RAIL++-M is the exception noted above: it claims
no rights in output, and its use restrictions still reach any use of that output, so they reach
the intrinsic maps **Power Preprocessor** answers with.
