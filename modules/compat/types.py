"""Custom socket type declarations.

Links are validated on the ``io_type`` string, not class identity. A custom type carries no
``default`` and renders no widget.
"""

from __future__ import annotations

from comfy_api.latest import io

__all__ = [
    "AUDIO_TRACKS",
    "BEATS",
    "BEAT_KEYS",
    "BLIP_MODEL",
    "BUS",
    "CAMERA_VIEWS",
    "CLIPSEG_MODEL",
    "CONDITIONING_SEQ",
    "CROP_DATA",
    "DIAL",
    "DA3_GEOMETRY",
    "DATASET",
    "DICT",
    "DOC",
    "EDIT_CROP",
    "EDIT_JOBS",
    "EMA_VFI_MODEL",
    "FIELD",
    "FILE_3D",
    "FILE_3D_FBX",
    "FILE_3D_GLB",
    "FILE_3D_GLTF",
    "FILE_3D_OBJ",
    "FILE_3D_PLY",
    "FILE_3D_STL",
    "H3_ASSETS",
    "H3_DEROPE",
    "H3_PROMPTS",
    "H3_REF_MODS",
    "IMAGE_BOUNDS",
    "LIST",
    "LLM",
    "LLM_AGENTS",
    "LLM_CHAT_ENGINE",
    "LLM_DOCUMENTS",
    "LLM_EMBEDDING",
    "LLM_INDEX",
    "LLM_MEMORY",
    "LLM_MEMORY_BLOCKS",
    "LLM_MESSAGES",
    "LLM_POSTPROCESSORS",
    "LLM_QUERY_ENGINE",
    "LLM_RETRIEVER",
    "LLM_SOURCES",
    "LLM_TABLES",
    "LLM_VECTOR_STORE",
    "LLM_TOOLS",
    "LOAD3D_CAMERA",
    "LORA_STACK",
    "LUT",
    "MIDAS_MODEL",
    "MODEL_3D",
    "MOGE_GEOMETRY",
    "MOTION",
    "MOTION_MODEL",
    "VIDEO_TRACK",
    "NOTES",
    "NUMBER",
    "PLUGIN_MOTIONS",
    "POINTS",
    "PROCEDURAL_CAMERA",
    "PROCEDURAL_LOOP",
    "REMBG_MODEL",
    "SAM_MODEL",
    "SAM_PARAMETERS",
    "SEED",
    "SHAPES",
    "SPLAT",
    "STEPPE_TRANSLATOR",
    "STEPPE_UPSCALER",
    "THREE_APP",
    "THREE_CAMERA",
    "THREE_EFFECT",
    "THREE_ENVIRONMENT",
    "THREE_GEOMETRY",
    "THREE_MATERIAL",
    "THREE_MODULE",
    "THREE_OBJECT",
    "THREE_SCENE",
    "THREE_TRACK",
    "THREE_TEXTURE",
    "TIMELINE",
    "UNLIMITED_SVG_MODEL",
    "WAS_COLOUR_PROFILE",
    "WAS_LOOP",
    "WAS_LORA_MERGE_OPTIONS",
    "WAS_VIDEO_METADATA",
    "YUNET_MODEL",
    "ZIP",
]

# ``io.Custom(name)`` returns a new class on each call, so two declarations of one name are
# distinct classes that still connect. One declaration per name keeps a single spelling per
# ``io_type`` and one module to resolve a socket type against.

#: An opened zip archive travelling from `Zip Open` to whatever reads out of it: the entries
#: it holds, their kinds and their sizes, and where the file is. Carries a
#: `modules.archive.container.Archive`, which holds the index rather than the bytes, so an
#: archive on a wire costs no memory and no open file handle, and a node handed something
#: that is not an archive can say so instead of failing inside a zip reader.
ZIP = io.Custom("ZIP")

#: `BLIP Model Loader` -> `BLIP Analyze Image`.
BLIP_MODEL = io.Custom("BLIP_MODEL")

#: One wire carrying `(model, clip, vae, positive, negative)` in and out of `Bus Node`.
BUS = io.Custom("BUS")

#: `CLIPSeg Model Loader` -> `CLIPSeg Masking`, `CLIPSEG2`.
CLIPSEG_MODEL = io.Custom("CLIPSEG_MODEL")

#: `(frame index, [tensor, dict])` pairs, from `WASCLIPTextEncodeList` to `WASKSamplerSeq`. A
#: schedule of conditionings rather than one conditioning, so it is kept off the
#: CONDITIONING wire that carries the single form.
CONDITIONING_SEQ = io.Custom("CONDITIONING_SEQ")

#: `(size, (left, top, right, bottom))`, from the four crop nodes to the three paste nodes.
CROP_DATA = io.Custom("CROP_DATA")

#: `Image Edit Crop` -> `Image Edit Restore`. One crop's window, size and regions, as an
#: :class:`modules.image.edit_crop.EditCrop`, one per crop of a picture.
EDIT_CROP = io.Custom("WAS_EDIT_CROP")

#: `Image Edit Regions` -> `Image Edit Crop`. The changes picked for one picture, each with its
#: mask and prompt, as a :class:`modules.image.edit_regions.EditJobs`.
EDIT_JOBS = io.Custom("WAS_EDIT_JOBS")

#: `MiniMax H3 Conditioning` -> `H3 Extend Window`. One encoded conditioning and one frame
#: count per extension pass, in pass order.
H3_PROMPTS = io.Custom("WAS_H3_PROMPTS")

#: `MiniMax H3 Asset` -> the next `MiniMax H3 Asset` and `MiniMax H3 Conditioning`. The
#: pictures, clips and sounds of a chain, each with the segment it belongs to and the part it
#: plays there, as a tuple of `modules.latent.h3_assets.Asset` in chain order.
H3_ASSETS = io.Custom("WAS_H3_ASSETS")

#: A RefMod Stack's `mods` output -> `MiniMax H3 RefMod`. A list of `(RefMod, strength)` pairs.
H3_REF_MODS = io.Custom("H3_REF_MODS")

#: `H3 RAMP Reference` -> the next `H3 RAMP Reference`, `H3 RAMP Experiment` and `H3 Apply RAMP`.
#: One anchor dict per reference, in chain order.
H3_RAMP = io.Custom("RAMP_REFERENCES")

#: `Audio Mixer Track` -> the next `Audio Mixer Track` and `Audio Mixer`. The clips of a mix,
#: each with its fader, pan, mute, solo and start, as a tuple of `modules.audio.mixer.Track` in
#: chain order.
AUDIO_TRACKS = io.Custom("WAS_AUDIO_TRACKS")

#: `Synth Notes`, `Synth Drum Pattern`, `Synth Notes from Beats` and `MIDI Load` -> the synthesizers and
#: `MIDI Save`. Notes with their times, pitches and strengths, as a `modules.audio.synth.notes.Score`.
NOTES = io.Custom("WAS_NOTES")

#: `Plugin Knob Motion` -> the next `Plugin Knob Motion`, `Synth Plugin` and `Audio Plugin`. Knobs that
#: move by themselves, as a tuple of ``(knob name, seconds, values)``.
PLUGIN_MOTIONS = io.Custom("WAS_PLUGIN_MOTIONS")

#: `Audio Beat Map` output. A track's beats, downbeats, meter, tempo map, drum hits, sections and
#: per-frame curves, as a `modules.media.beats.Beats`.
BEATS = io.Custom("WAS_BEATS")

#: `Beat Keys` -> the next `Beat Keys`, `MiniMax H3 Beat Guide Frames` and `MiniMax H3 Prompt
#: Relay`. The moments picked from a beat map, their frames and strengths and a per-frame
#: envelope, as a `modules.media.beat_keys.Keys`.
BEAT_KEYS = io.Custom("WAS_BEAT_KEYS")

#: `H3 Make Dial` and `H3 Load Dial` -> `H3 Apply Dial`. One steering direction for MiniMax H3 as
#: ``{"vec", "target", "mode", "meta"}``: the vector, the module it is added after, the seam
#: (``post`` or ``pre``) and the file's metadata.
DIAL = io.Custom("DIAL")

#: `H3 De-RoPE Stretch` -> `H3 De-RoPE Recover`. The hold per source frame and the fitted
#: audio, as a `modules.latent.h3_derope.Plan`.
H3_DEROPE = io.Custom("WAS_H3_DEROPE")

#: `Video Motion` -> the nodes that move, blur, split or steady a clip along its motion.
#: Carries a `modules.image.motion.Motion`: the flow between every pair of neighbouring
#: frames and the luminance it was measured from, at a reduced size.
MOTION = io.Custom("WAS_MOTION")

#: `Video Motion Model Loader` -> `Video Motion`. Carries a
#: `modules.model.flow_networks.FlowNetwork`: a SEA-RAFT or FlowSeek network and the refinement
#: passes it runs.
MOTION_MODEL = io.Custom("WAS_MOTION_MODEL")

#: `Video Track Crop` -> `Video Track Paste`. Carries a `modules.media.track_crop.Track`: the
#: window's centre and height on every frame, the frame size and the crop size.
VIDEO_TRACK = io.Custom("WAS_VIDEO_TRACK")

#: `EMA-VFI Video Model Loader` -> `EMA-VFI Frame Interpolation`, `Video Retime`. Carries a
#: `modules.model.Backend` holding the interpolation network and the checkpoint it was
#: built from.
EMA_VFI_MODEL = io.Custom("EMA_VFI_MODEL")

#: Pictures and their captions, from `Load Dataset` to every dataset node. Carries a
#: `modules.dataset.dataset.Dataset`, an immutable value: a node that changes it answers a new
#: one, so one dataset may feed any number of nodes.
DATASET = io.Custom("WAS_DATASET")

#: A whole 3D model between the mesh, character and 3D model nodes: parts with their materials,
#: a skeleton and skin, springs, animations and metadata. Carries a
#: `modules.model3d.scene.Model3D`.
MODEL_3D = io.Custom("WAS_MODEL_3D")

#: The cameras `Mesh Render Views` rendered a model from, in picture order, for `Mesh Project Views`
#: to project edited pictures back through. Carries a `modules.mesh.views.Views`.
CAMERA_VIEWS = io.Custom("WAS_CAMERA_VIEWS")

#: Core's 3D model file sockets, by the names core gives them: any format, then one per format.
FILE_3D = io.Custom("FILE_3D")
FILE_3D_GLB = io.Custom("FILE_3D_GLB")
FILE_3D_GLTF = io.Custom("FILE_3D_GLTF")
FILE_3D_FBX = io.Custom("FILE_3D_FBX")
FILE_3D_OBJ = io.Custom("FILE_3D_OBJ")
FILE_3D_STL = io.Custom("FILE_3D_STL")
FILE_3D_PLY = io.Custom("FILE_3D_PLY")

#: Core's gaussian splat batch, which the point cloud nodes read and write as round, opaque
#: splats. Carries core's ``SPLAT`` geometry object.
SPLAT = io.Custom("SPLAT")

#: `Load Steppe Upscaler` -> `Steppe Upscale Latent`. Carries a
#: `modules.model.steppe_models.LoadedUpscaler`, the network and its model patcher. The type
#: string is the one ComfyUI-Steppe's loader writes.
STEPPE_UPSCALER = io.Custom("STEPPE_UPSCALER")

#: `Load Steppe Translator` -> `Steppe Translate Latent` and `H3 Steppe VAE`. Carries a
#: `modules.model.steppe_models.LoadedTranslator`, the network and its model patcher. The type
#: string is the one ComfyUI-Steppe's loader writes.
STEPPE_TRANSLATOR = io.Custom("STEPPE_TRANSLATOR")

#: `Image to SVG Model Loader` -> `Image to SVG`. Carries a
#: `modules.model.unlimited_svg.LoadedSVGModel`: the network, its model patcher and its tokenizer.
UNLIMITED_SVG_MODEL = io.Custom("UNLIMITED_SVG_MODEL")

#: Core's camera socket: one ``camera_info`` dictionary or a list of them, one per frame.
LOAD3D_CAMERA = io.Custom("LOAD3D_CAMERA")

#: Core's `MoGe Inference` geometry: points, depth, intrinsics and a mask per picture.
MOGE_GEOMETRY = io.Custom("MOGE_GEOMETRY")

#: Core's `DA3 Inference` geometry: depth per picture, with intrinsics and poses in multi-view mode.
DA3_GEOMETRY = io.Custom("DA3_GEOMETRY")

#: The dictionary passed between the dictionary nodes. Wire-compatible with core's
#: `io.Dict`, which emits the same io_type; declared here so all custom sockets resolve
#: from one module.
DICT = io.Custom("DICT")

#: A whole document travelling between the document nodes: the markup, the metadata and any
#: file embedded in it. Carries a `modules.document.container.Document`, which holds the
#: container bytes alongside the parts read out of them, rather than the bytes on their own,
#: so a node handed something that is not a document can say so instead of failing inside a
#: zip reader.
DOC = io.Custom("DOC")

#: A list of `(rmin, rmax, cmin, cmax)` rows, one per image in the batch.
IMAGE_BOUNDS = io.Custom("IMAGE_BOUNDS")

#: A plain python list: palettes out of `Image Color Palette`, lines out of `Text List`.
#: Wire-compatible with core's `io.Array`, which emits the same io_type and carries the same
#: plain list; declared here so all custom sockets resolve from one module.
LIST = io.Custom("ARRAY")

#: A language model, from the LLM model nodes to every node that writes, ranks or reasons with
#: text. Carries a `modules.llm.wires.LanguageModel`: the llama-index LLM, where it runs and
#: what it can do.
LLM = io.Custom("WAS_LLM")

#: An embedding model, from `LLM Embedding Model` to the indexes, the semantic splitter and the
#: vector memory. Carries a `modules.llm.wires.EmbeddingModel`.
LLM_EMBEDDING = io.Custom("WAS_LLM_EMBEDDING")

#: A conversation, from `LLM Message` to the next `LLM Message`, `LLM Chat` and the agents. A
#: `modules.llm.wires.Messages` holding llama-index `ChatMessage` objects in order.
LLM_MESSAGES = io.Custom("WAS_LLM_MESSAGES")

#: Whole documents or the chunks split from them, from the LLM document loaders to the
#: splitters and the indexes. A `modules.llm.wires.Documents`.
LLM_DOCUMENTS = io.Custom("WAS_LLM_DOCUMENTS")

#: A built index, from the LLM index nodes to the retrievers, query engines and `LLM Save
#: Index`. A `modules.llm.wires.Index`.
LLM_INDEX = io.Custom("WAS_LLM_INDEX")

#: A retriever, from the LLM retriever nodes to `LLM Retrieve`, the query and chat engines and
#: the retriever tool. A `modules.llm.wires.Retriever`.
LLM_RETRIEVER = io.Custom("WAS_LLM_RETRIEVER")

#: Steps run over retrieved chunks before an answer is written, filters and rerankers in chain
#: order. A tuple of `modules.llm.wires.Postprocessor`.
LLM_POSTPROCESSORS = io.Custom("WAS_LLM_POSTPROCESSORS")

#: A query engine, from the LLM query engine nodes to `LLM Query` and `LLM Query Engine Tool`.
#: A `modules.llm.wires.QueryEngine`.
LLM_QUERY_ENGINE = io.Custom("WAS_LLM_QUERY_ENGINE")

#: How `LLM Chat Session` builds a chat engine around its memory. A
#: `modules.llm.wires.ChatEngine`.
LLM_CHAT_ENGINE = io.Custom("WAS_LLM_CHAT_ENGINE")

#: Where a conversation is kept between runs and how much of it reaches the model. A
#: `modules.llm.memory.MemorySpec`.
LLM_MEMORY = io.Custom("WAS_LLM_MEMORY")

#: Long-term memory blocks in chain order, from `LLM Memory Block` to `LLM Memory`. A tuple of
#: `modules.llm.memory.BlockSpec`.
LLM_MEMORY_BLOCKS = io.Custom("WAS_LLM_MEMORY_BLOCKS")

#: Tools an agent may call, in chain order. A tuple of llama-index tools.
LLM_TOOLS = io.Custom("WAS_LLM_TOOLS")

#: Agents in chain order, from `LLM Agent` to the next `LLM Agent` and `LLM Run Agent`. A tuple of
#: `modules.llm.wires.AgentSpec`.
LLM_AGENTS = io.Custom("WAS_LLM_AGENTS")

#: The chunks a retrieval or a query answered from, with their scores, for the evaluators and
#: `LLM Sources to Text`. A `modules.llm.wires.Sources`.
LLM_SOURCES = io.Custom("WAS_LLM_SOURCES")

#: Tables in one in-memory database, from `LLM Load Table` to the next `LLM Load Table`, `LLM
#: SQL Query Engine` and `LLM Table to Documents`. A `modules.llm.tables.Tables`.
LLM_TABLES = io.Custom("WAS_LLM_TABLES")

#: A collection in a vector store, from `LLM Vector Store` to `LLM Vector Index` and `LLM Vector
#: Store Index`. A `modules.llm.vector_stores.VectorStore`.
LLM_VECTOR_STORE = io.Custom("WAS_LLM_VECTOR_STORE")

#: A colour lookup table, from `WASNSLoadLUT` and `WASNSCombineLUT` to `WASNSApplyLUT` and
#: `WASNSSaveLUT`. Carries a `modules.image.lut.LUT`, not a bare array.
LUT = io.Custom("LUT")

#: `MiDaS Model Loader` -> `MiDaS Depth Approximation`.
MIDAS_MODEL = io.Custom("MIDAS_MODEL")

#: A numeric value of runtime-determined type, int or float. 39 sockets across 25 nodes.
#:
#: Intentionally not type-restrictive: `Number Operation` emits the same value on its
#: NUMBER, INT and FLOAT outputs, and every NUMBER input accepts both int-valued and
#: float-valued sources. Replacing it with `io.Int`/`io.Float` would disconnect existing
#: mixed-type graphs.
NUMBER = io.Custom("NUMBER")

#: `Image Remove Background Model Loader` -> `Image Remove Background`. Carries the built
#: cutout network rather than a model name.
REMBG_MODEL = io.Custom("REMBG_MODEL")

#: `SAM Model Loader` -> `SAM Image Mask`.
SAM_MODEL = io.Custom("SAM_MODEL")

#: The points/labels dict `SAM Parameters` builds and `SAM Parameters Combine` merges.
SAM_PARAMETERS = io.Custom("SAM_PARAMETERS")

#: `Seed` / `Number to Seed` -> `KSampler (WAS)`. `{"seed": n}`, not a bare int.
SEED = io.Custom("SEED")

#: A Three.js resource or scene-graph entry, as a descriptor `modules.threejs.spec` built.
#: Every one of these carries a plain dict, never a Three.js object: the browser resolves a
#: descriptor into the real thing and the server never holds one.

#: `Three Texture From Image` / `Three Texture URL` -> a material's map sockets.
THREE_TEXTURE = io.Custom("THREE_TEXTURE")

#: A geometry node -> `Three Mesh`. Shape only, carrying no material and no transform.
THREE_GEOMETRY = io.Custom("THREE_GEOMETRY")

#: A material node -> `Three Mesh`. Surface only, reusable across meshes.
THREE_MATERIAL = io.Custom("THREE_MATERIAL")

#: A mesh, light, group or helper -> a parent, or `Three Scene`. One occurrence per place it
#: is wired, since a Three.js object holds one parent at a time.
THREE_OBJECT = io.Custom("THREE_OBJECT")

#: A camera node -> `Three App`. The view the scene is rendered from.
THREE_CAMERA = io.Custom("THREE_CAMERA")

#: `Three Environment` -> `Three Scene`. The light every physical material reflects, and
#: optionally what is drawn behind the scene.
THREE_ENVIRONMENT = io.Custom("THREE_ENVIRONMENT")

#: An effect node -> the next effect, or `Three App`. A chain of passes the finished frame is
#: put through before it is shown.
THREE_EFFECT = io.Custom("THREE_EFFECT")

#: `Three Track` -> a camera. How one object follows or aims at another, resolved against the
#: object already in the scene rather than building a second copy of it.
THREE_TRACK = io.Custom("THREE_TRACK")

#: `Three Scene` -> `Three App`. The root of the scene graph, with its background and fog.
THREE_SCENE = io.Custom("THREE_SCENE")

#: `Three Script Module` -> the typed import nodes. Named exports from one body of
#: JavaScript, evaluated once per viewer load.
THREE_MODULE = io.Custom("THREE_MODULE")

#: `Three App` -> `Three Viewer`. A scene, a camera and the renderer settings together.
THREE_APP = io.Custom("THREE_APP")

#: `Image Load` -> `Image Save` / `Image Preview`. Carries a
#: `modules.image.colour_profile.Carried`, the profile a file was tagged with and the name it
#: gives itself. The pixels on the IMAGE wire beside it are always sRGB, so this says what the
#: file was, not what the numbers are.
WAS_COLOUR_PROFILE = io.Custom("WAS_COLOUR_PROFILE")

#: The `iterator` socket: `For Loop Open`/`While Loop Open` -> their matching `Close`, wired
#: straight across and never through the loop body. Holds a small dict identifying the Open node,
#: where the loop is up to, and what it has collected; nothing a body node ever needs to read.
WAS_LOOP = io.Custom("WAS_LOOP")

#: `WASNSPowerLoraMergerOptions` -> `WASNSPowerLoraMerger`. The advanced merge settings, as a
#: plain dictionary. Kept off the DICT wire so the merger's options socket accepts only a
#: set of merge settings and says so in the Add Node menu's link filter.
WAS_LORA_MERGE_OPTIONS = io.Custom("WAS_LORA_MERGE_OPTIONS")

#: `Power LoRA Loader` / `Power LoRA Merger` -> `Power LoRA Merger`'s `stack_data`. A list of
#: ``(lora_name, model_strength, clip_strength)`` tuples, each name relative to the LoRA folder,
#: the type other packs' LoRA stack nodes read and write.
LORA_STACK = io.Custom("LORA_STACK")

#: `Load Video` / `Load Video (Upload)` -> `Video Metadata`. What one read measured, as a plain
#: dictionary: the rate, the frame count, the size and the duration of both the answer and the
#: file behind it. Kept off the DICT wire so the reader's socket accepts only a video's figures.
WAS_VIDEO_METADATA = io.Custom("WAS_VIDEO_METADATA")

#: `YuNet Track Model Loader` -> `Image Crop Face (YuNet)`, `Video Track Crop`, `Video Track Paste`. Carries a
#: `modules.model.yunet.Detector`, which holds the torch network and the input size
#: it was built for, rather than a bare session.
YUNET_MODEL = io.Custom("YUNET_MODEL")

#: Every procedural node. A value, direction or colour at every position and moment, as a
#: `modules.procedural.core.Field`.
FIELD = io.Custom("WAS_FIELD")

#: `Procedural Scatter Points` and `Procedural Points on Shapes` -> the nodes that move and draw
#: them, as a `modules.procedural.core.Points`.
POINTS = io.Custom("WAS_POINTS")

#: `Procedural Shape`, `Procedural Text` and `Procedural Contours` -> the nodes that draw and
#: measure them, as a `modules.procedural.core.Shapes`.
SHAPES = io.Custom("WAS_SHAPES")

#: `Procedural Loop Start` -> `Procedural Loop End`, as a `modules.procedural.core.Slot`.
PROCEDURAL_LOOP = io.Custom("WAS_PROCEDURAL_LOOP")

#: `Procedural Camera` -> the nodes that look through it, as a `modules.procedural.space.Camera`.
PROCEDURAL_CAMERA = io.Custom("WAS_PROCEDURAL_CAMERA")

#: `Procedural Timeline` -> `Procedural Director` and `Procedural Cue`, as a
#: `modules.procedural.timeline.Timeline`.
TIMELINE = io.Custom("WAS_TIMELINE")
