# Features

What the pack does. Every entry names the nodes and what the area is for.
[`NODES.md`](NODES.md) carries every input, output and tooltip.

| | |
|---|---|
| Nodes | **814** across **78** categories |
| Deprecated | **28**, each naming its replacement |
| Gated | Nine `legacy` groups and several feature groups in `config.yaml`. A workflow opened with one of their nodes turned off names the setting that loads it and any package it lacks, with the install command or a way into Open Manager: [`docs/CONFIG.md`](docs/CONFIG.md) |
| Panels | 386 nodes draw their own readout, picture or editor on the canvas |
| Graphs | Every runnable example by area, with a preview and a download link: [`docs/WORKFLOWS.md`](docs/WORKFLOWS.md). Each is also linked from its area below |

---

## Nodes that show their work

217 nodes draw a panel on themselves rather than answering only through a socket: both sides of
a picture, a histogram, a waveform, what a loader read off disk, a colour ramp, a colour wheel,
a 3D view, a text editor, a contact sheet that picks a look on click.

For seeing whether a node did what was wanted without wiring a preview to find out.

---

## Procedural Math Functions

61 blocks that build pictures, animations, 3D scenes and textures out of maths, with no model. **Procedural Noise**,
**Pattern**, **Position** and **Formula** make values; **Color Ramp**, **Mix**, **Warp**, **Blur** and **Streaks** shape
them; **Scatter Points**, **Shape**, **Text** and **Path** place marks and lines; **Solid**, **Camera**, **3D View** and
**Volume** fly through what they make. Most settings take a wire, so a photo, a mask, a depth map, a beat or a song's
pitches can drive them. Live views show each block's answer while its settings are turned, before anything is queued, and
**Procedural Render** hands the result to any other node as a picture, a clip and a mask, at any size.

- **Materials.** **Procedural Material** turns a height into colour, normal, roughness, metal, occlusion and packed maps
  that tile, and **Procedural Relight** holds a lamp over a material, a photo or a video.
- **Sound.** **Procedural Beat** and **Loudness** read a song's **Audio Beat Map**, and **Spectrum** the pitches of the
  sound itself.
- **Time.** **Procedural Timeline** holds looks and curves on lanes that snap to bars and cuts, and **Procedural Director**
  plays them.
- **Memory.** **Procedural Loop Start**, **Loop End** and **Fluid** carry a frame into the next, for trails, growth, swarms
  and ink.
- **Loops and tiles.** One setting makes a clip loop or a texture tile without a seam.
- **Text to graph.** **Procedural Script** holds a graph as a few lines of text, one button lays them out as nodes, and the
  built-in Procedural Director skill has a language model write them.
- **Shaders.** **Procedural GLSL** runs a shader as one more block, and **Procedural Export** saves a look as a shader or as a
  web page that plays in a browser.
- **Blueprints.** 192 finished looks, each one node that opens into its blocks: titles, transitions, print looks, music
  visuals, materials, keys and worlds.

For motion graphics, music videos, overlays, stream backgrounds, game textures and effects laid over generated or filmed
footage.

Every idea with pictures: [`docs/PROCEDURAL.md`](docs/PROCEDURAL.md). [The video](https://youtu.be/91WHuTc1yj0). Every blueprint:
[`docs/PROCEDURAL_BLUEPRINTS.md`](docs/PROCEDURAL_BLUEPRINTS.md). [`NODES.md`](NODES.md) under **WAS
Suite/Procedural**. Graphs: [`procedural-flight.json`](docs/workflows/procedural-flight.json),
[`procedural-3d-blocks.json`](docs/workflows/procedural-3d-blocks.json),
[`procedural-materials.json`](docs/workflows/procedural-materials.json),
[`procedural-timeline.json`](docs/workflows/procedural-timeline.json),
[`procedural-loops-and-tiles.json`](docs/workflows/procedural-loops-and-tiles.json),
[`procedural-music.json`](docs/workflows/procedural-music.json),
[`procedural-script.json`](docs/workflows/procedural-script.json),
[`procedural-director.json`](docs/workflows/procedural-director.json),
[`procedural-shaders.json`](docs/workflows/procedural-shaders.json),
[`procedural-space-bumper.json`](docs/workflows/procedural-space-bumper.json),
[`procedural-night-swim.json`](docs/workflows/procedural-night-swim.json),
[`procedural-was-productions.json`](docs/workflows/procedural-was-productions.json).

---

## Masking and regions

43 nodes. **CLIPSeg Masking** and **SAM Image Mask** make a mask from a prompt or from points,
and **Image Skin Mask** and **Image Simple Skin Mask** from the people in a picture.
**Mask Crop Region**, **Mask Dominant Region**, **Mask Minority Region** and **Mask Arbitrary
Region** isolate part of one. **Mask Grow**, **Mask Feather**, **Mask Dilate Region**, **Mask
Erode Region**, **Mask Smooth Region**, **Mask Fill Holes** and **Mask Guided Filter** shape it.
**Masks Add**, **Masks Subtract**, **Masks Combine Regions** and **Mask Invert** combine them,
and **Mask Statistics** measures one.

For building a mask inside the graph rather than painting one by hand.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Masking**. Graphs:
[`mask-bounds.json`](docs/workflows/mask-bounds.json),
[`mask-rect-area.json`](docs/workflows/mask-rect-area.json).

---

## Skin masks

**Image Skin Mask** and **Image Simple Skin Mask** mask the bare skin of every person in a
picture and leave out clothes, hair, background, eyes, brows and the inside of the mouth, with
an edge that follows the picture. Image Skin Mask reads each body part with Meta's Sapiens2
network and holds bare torsos, highlights and tattoos on one or two people close up. Image
Simple Skin Mask reads a small clothing model, is the lighter of the two, and holds small
figures in a crowd or a wide shot. In both, each person's own skin colour settles
what the network takes for clothing. Both keep all skin, the face alone or the body alone, and
draw the picture with its skin tinted.

For retouching, grading or inpainting skin without touching what is around it.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Masking**. Graph:
[`image-skin-mask.json`](docs/workflows/image-skin-mask.json). The models, and the terms the
Sapiens2 weights come with: [`docs/MODELS.md`](docs/MODELS.md#skin-masks).

---

## Masks drawn on the picture

**Image Graduated Mask**, **Image Radial Mask** and **Image Color Range Mask** make the
masks a photo editor's local adjustments use: a graduated filter dragged across the frame, an
ellipse dragged round a subject, and a range of hue, saturation and lightness picked from the
picture, following the colour through a video. Each draws its handles on the node over the
picture, and each mask can be inverted and combined with one already made. Image Develop, Image
Color Mixer and Image Color Grading take one on their `mask` input.

For darkening a sky, lifting a face or cooling one colour without painting a mask by hand.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Masking**. Graph:
[`local-adjustments.json`](docs/workflows/local-adjustments.json).

---

## A subject followed through a clip

**Image Track Subject** finds a person or an object by clicked points, a named subject or a
wired mask on any frame, and follows it forward and backward through a clip with SAM 3, its
matte snapped to the picture's edges. Its panel shows the frames with their mattes and the
candidates found. **Image Spotlight** develops the subject and its surroundings apart through
that matte, such as the subject in colour and the rest in black and white.

For grading, isolating or removing one subject in a still or a moving shot.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Masking** and **WAS Suite/Image/Develop**. Graphs:
[`subject-spotlight.json`](docs/workflows/subject-spotlight.json),
[`subject-spotlight-video.json`](docs/workflows/subject-spotlight-video.json).

---

## A layer stack on the wire

22 nodes. **Layers from Image Batch** and **Layer Edit** build a stack, **Layer Order**,
**Layer Align**, **Layer Fit** and **Layers Arrange** place it, **Layer Glow**, **Layer
Shadow**, **Layer Bevel**, **Layer Stroke** and **Layer Overlay** style it, and **Layers
Merge** flattens it. **Layers Canvas** draws the stack on the node.

For composition that would otherwise mean a round trip through an image editor.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Layers**. Graph:
[`layers.json`](docs/workflows/layers.json).

---

## A layered PSD or TIFF, written and read

2 nodes. **Layers Save** writes a stack as a `.psd` or a layered `.tif`, and **Layers Load**
reads one back in. Each layer keeps its name, its place on the canvas, its opacity, its blend
mode and whether it was hidden, at 8 bit, 16 bit or 32 bit float. Both layouts are written
here, so nothing is installed for them.

For handing a composite to Photoshop, Affinity Photo, GIMP or Krita and taking the result
back, and for delivering an editable file instead of a flat picture.

The group starts on. Set `features.photoshop` to false in `config.yaml` to leave both nodes
out.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Layers**. Graph:
[`layers-psd.json`](docs/workflows/layers-psd.json).

---

## A region as a value

17 nodes. **Image Bounds**, **Mask to Bounds** and **Bounding Boxes to Bounds** produce a
bounds value. **Bounded Image Crop**, **Bounded Image Blend** and their masked variants act on
one, **Inset Image Bounds** and **Bounding Boxes Filter** adjust it, **Draw Image Bounds**
shows it, and **Bounds to Mask**, **Bounds to Numbers** and **Bounds to Crop Data** convert it.

For measuring a region once, then cropping to it, working on it and pasting the result back.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Bound**. Graph:
[`mask-bounds.json`](docs/workflows/mask-bounds.json).

---

## Filters, optics and processing

52 nodes. **Image Style Filter** carries 37 looks. **Image Bloom Filter**, **Image Chromatic
Aberration**, **Image Lens Distortion**, **Image Vignette**, **Image fDOF Filter**, **Image Film
Grain** and **Image Monitor Effects Filter** are optical. **Image SSAO (Ambient Occlusion)**
shades from a height map in 8, 16 or 32 bit and **Image SSDO (Direct Occlusion)** from depth.
**Vivid Sharpen**, **Image Lucy Sharpen**, **Image High Pass Filter**, **Image Median Filter**
and **Image Guided Filter** work on detail. **Image Morphology** erodes, dilates, opens and
closes with a square kernel, matching core Apply Morphology on any kernel size or batch length.
**Image Quantize** reduces each frame to a palette of its own, matching core Quantize Image with
the frames of a batch worked on at once. **Image Filter Adjustments**, **Image Bloom Filter** and
**Vivid Sharpen** process a whole batch together on the GPU, the filters that work frame by frame
use several CPU cores at once, and every one of them shows a progress bar on long batches.
**Image Lens Blur** defocuses a picture by its depth map the way a fast lens does, small lights
opening into the aperture's shape, with the point kept sharp clicked on the node.

**Image Crop Face (YuNet)**, **Image Paste Face**, **Image Crop Region**, **Image Paste Crop**,
**Image Seamless Texture**, **Image Tiled**, **Image Draw Text**, **Image Pixelate**, **Image
Select Color**, **Image Remove Color** and **Create Grid Image** cover the processing side.

For grading and finishing a render inside the graph.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Filter** and **WAS Suite/Image/Process**. Graphs:
[`image-style-filter.json`](docs/workflows/image-style-filter.json),
[`lens-blur.json`](docs/workflows/lens-blur.json),
[`ssao-height-map.json`](docs/workflows/ssao-height-map.json),
[`image-morphology-and-resize.json`](docs/workflows/image-morphology-and-resize.json).

---

## One node that measures a picture

4 nodes. **Power Preprocessor** answers 24 questions about an image: depth, height, surface
direction, body and animal pose, what every pixel is, edges, drawn lines, straight runs, the
paint and the light it was lit by, and the frame with its noise or its darkness taken out.
Picking the question redraws the node so only what that question reads is on it. **HDR
Reconstruct**, **Image Remove Background** and its model loader sit beside it.

Five answers need no model and most fetch a checkpoint on first use. **Marigold v2** and
**Comfy Tatami** are the exceptions: pick one from the model menu and the node wires a Load
Diffusion Model on their transformer, finds that map's adapter, decoder and prompt embedding by
name in ComfyUI's own model folders, and names any file still to download in ComfyUI's missing
models list. One transformer serves every map of both, in a single step. Marigold v2 is the
sharpest reading of a photograph's depth, normals and albedo. Comfy Tatami turns a flat texture
into its PBR maps: base colour, normals, height, roughness and ambient occlusion. See
[`docs/MODELS.md`](docs/MODELS.md).

`seamless` reads a texture that tiles with its borders wrapped round, so its depth, normal,
height, occlusion and material maps tile too.

For feeding a ControlNet, building a material from one texture picture, and for relighting,
defocus, parallax, masking and stylising.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Preprocess**. Graph:
[`preprocessors.json`](docs/workflows/preprocessors.json),
[`marigold-v2.json`](docs/workflows/marigold-v2.json).

---

## Pictures redrawn as SVG

**Image to SVG** redraws a picture as editable SVG markup with Unlimited-SVG, loaded by **Image to
SVG Model Loader**, and draws the markup back to a picture shown beside the source on the node. A
batch gives one SVG per frame. **Save SVG** writes the markup to `.svg` files, and **Load SVG**
reads an `.svg` back as markup and as a picture at any size.

For logos, icons, diagrams, charts and illustrations that have to scale, or be edited in a vector
editor.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Vector**, **WAS Suite/Loaders** and **WAS
Suite/IO**. Files: [`docs/MODELS.md`](docs/MODELS.md#unlimited-svg).

---

## Geometry and transforms

14 nodes. **Image Resize**, **Image Rotate (Advanced)**, **Image Perspective**, **Image Flip**,
**Image Transpose**, **Image Padding** and **Image Displacement Warp** move pixels. **Scale
Image to Total Pixels (Advanced)** brings a picture to an area in megapixels with its shape kept,
only ever down or only ever up if asked, hands on the width, height, megapixels and pixel ratio it
came to, and draws the source frame against the scaled one with a corner dragged to set the area.
**Image
Tile Extract (Grid)**, **Image Tile Extract (Quadrants)**, **Image Tile Shuffle** and **Image
Stitch (Advanced)** split an image and put it back. **Tiled Image Upscale (With Model)** runs an
upscale model over overlapping tiles and cross-fades them, to any magnification rather than the
model's own, and its `precision` runs the model in half precision where the model declares that
safe.

For tiled work and for fitting an image to a target without leaving the canvas.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Transform** and **WAS Suite/Image/Upscaling**. Graph:
[`scale-to-total-pixels.json`](docs/workflows/scale-to-total-pixels.json).

---

## SPAN-F and faster SPAN upscales

**Upscale Model Loader** loads every image upscale model Load Upscale Model reads, and SPAN-F as
well: the lighter SPAN entered in the NTIRE 2025 efficient super-resolution challenge, with about
a third of SPAN's parameters. A SPAN model it loads runs with its weights
folded once, and **Tiled Image Upscale (With Model)** and **Video Temporal Upscale** fold SPAN from
either loader for the length of a run, with the same output. The model it hands on works in
**Upscale Image (using Model)** too, and its panel shows the architecture, scale, parameters and
file size.

For quick, faithful enlargements of long clips that are finished in post afterwards.

[`NODES.md`](NODES.md) under **WAS Suite/Loaders**. Weights:
[`docs/MODELS.md`](docs/MODELS.md#span-f-upscale-models). Graph:
[`spanf-video-upscale.json`](docs/workflows/spanf-video-upscale.json).

---

## Colour, levels and LUTs

18 nodes. **Image Levels Adjustment**, **Image Curves**, **Image Auto Levels**, **Image Color
Balance**, **Image White Balance**, **Image Shadows and Highlights** and **Image Rotate Hue**
grade. **Image Color Match** matches one image to another, its `tonal` method keeping black
and white points and colouring shadows, midtones and highlights each to the reference's own,
which also pulls a sampler's colour drift back to its source. **Image Temporal Equalize**
matches across a batch. **Load LUT**, **Apply LUT**, **LUT Blender**, **LUT from Reference**
and **Save LUT (.cube)** carry a look as a file. **Image Delight** takes the lighting out of a
full-size picture, dividing out the shading an albedo estimate of it reveals and keeping the
picture's own fine detail.

For matching shots to each other, for moving a grade between graphs as a `.cube`, and for flat,
unlit colour to paint a 3D model's texture with.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Adjustment** and **WAS Suite/Image/LUT**. Graph:
[`image-optics-and-grade.json`](docs/workflows/image-optics-and-grade.json).

---

## A photo developed like a raw file

**Image Develop** carries a raw editor's basic panel: exposure, white balance, contrast,
highlights, shadows, whites, blacks, texture, clarity, dehaze, vibrance and saturation, on
sliders drawn as gradients. **Image Color Mixer** sets the hue, saturation and lightness of
eight colour bands, or mixes them into black and white. **Image Color Grading** tints shadows,
midtones, highlights and the whole picture on four colour wheels drawn on the node. **Image
Natural Finish** takes the generated look off a render: crushed blacks and hard highlights
eased, neon colour calmed and over-sharpened texture softened.

**Image Portrait Retouch** evens blotchy redness and patchy tone inside a skin mask and heals
small red spots, keeping pores and fine lines. It leaves wrinkles, deep shadows, dense acne and
face shape alone, and on video its healed spots flicker, so it is for stills.

For finishing a render or a photo the way a photographer would, inside the graph.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Develop**. Graphs:
[`photo-develop.json`](docs/workflows/photo-develop.json),
[`portrait-retouch.json`](docs/workflows/portrait-retouch.json).

---

## Film stocks and the darkroom

**Image Film Stock** develops a picture as one of 70 colour negative, slide, cinema, instant,
black and white, lab process and camera simulation stocks, each with its tone curve, colour,
halation and grain. **Image Darkroom Print** prints it in black and white through a lens filter,
a paper grade and a toner. **Image Halation**, **Image Diffusion Filter**, **Image Light Leak**
and **Image Film Damage** add the red glow round highlights, a softening filter, a leak of light,
and dust, hairs, scratches and uneven density.

Sixteen ready looks, from Kodachrome Classic and Teal and Orange to Dramatic Black and White,
are in the Node Library under Subgraph Blueprints › Comfy Blueprints › WAS Suite › Image › Looks, each with an
`amount` and two controls of its own.

For a film look built from the parts a lab would use rather than a single filter.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Film**. Graphs:
[`film-lab.json`](docs/workflows/film-lab.json),
[`photo-looks.json`](docs/workflows/photo-looks.json).

---

## A look baked into a LUT

**LUT Lattice** makes a Hald picture holding every colour a LUT samples. Run it through any chain
of colour nodes, and **LUT from Lattice** reads the result back as a 3D LUT for Save LUT (.cube).
It refuses a chain that changes pixels by their neighbours, such as grain, blur or a vignette,
which no LUT can hold. Load LUT, Apply LUT and Save LUT read and write the `.cube` layout every
editor uses.

For taking a grade made in ComfyUI into DaVinci Resolve, Premiere, a camera monitor or another
graph.

[`NODES.md`](NODES.md) under **WAS Suite/Image/LUT**. Graph:
[`bake-look-to-lut.json`](docs/workflows/bake-look-to-lut.json).

---

## Colour spaces, ACES and HDR video

**Image Color Space** converts between sRGB, Display P3, Rec.709, Rec.2020, ACES2065-1, ACEScg,
ACEScct, the common camera logs, PQ and HLG. **Image ACES Output** renders scene light for a
screen with the ACES 2.0 output transforms, SDR and HDR, matching OpenColorIO. Save Video
(Advanced) tags what it writes as sRGB, Rec.709, Display P3, HDR10 with its mastering metadata
or HLG, and dithers on request.

For footage from a log camera, for an ACES pipeline, and for HDR video a television plays as HDR.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Color Management** and **WAS Suite/IO**. Graph:
[`color-management.json`](docs/workflows/color-management.json). The ACES and OpenColorIO terms:
[`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md).

---

## Scopes along a whole clip

**Video Scopes** measures a video or a batch of frames frame by frame and plays its luma waveform,
RGB parade, vectorscope and histogram on the node in step with the clip, over a timeline of
exposure, clipped highlights, crushed shadows and saturation, and the sound's spectrogram. Clicking
the timeline jumps to that frame. For checking exposure, colour and clipping through a whole shot
rather than one frame of it. Wired to a save, it draws the same dashboard as a video with the
clip's sound; its `report` gives the whole clip's figures and the worst frames.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Analyze**. Graph:
[`video-scopes.json`](docs/workflows/video-scopes.json).

---

## HDR and linear light

9 nodes. **Linear Light** and **Images to Linear** move an image out of picture codes.
**HDR Reconstruct** recovers range above white, **Image Dequantise** smooths banding, **Image
Tone Map** brings it back down, and **EXR Load**, **EXR Save** and **DNG Save** read and write
formats that hold it. **HDR VAE Decode** decodes without clipping.

**Image SSAO (Ambient Occlusion)** works in the same light: it shades without clipping
and its `precision` widget writes 8, 16 or 32 bit for EXR Save.

For work where values above white have to survive the filter chain.

[`NODES.md`](NODES.md) under **WAS Suite/Image/HDR**. Graphs:
[`hdr.json`](docs/workflows/hdr.json),
[`ssao-height-map.json`](docs/workflows/ssao-height-map.json).

---

## Instruments

**Image Histogram Chart**, **Image Waveform**, **Image Statistics**, **Image Color Palette** and
**Image Compare (Advanced)** measure a picture. **Image Vectorscope** plots its colours on a
vectorscope with the skin tone line and colour bar targets, and **Image False Color** paints its
exposure in ARRI's false colour bands. **Latent Statistics** and **Latent Power
Spectrum** measure a latent. **Compare Video** plays two renders under a divider that drags.

For deciding whether a change improved anything, from a number rather than an impression.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Analyze**, **WAS Suite/Latent** and
**WAS Suite/Animation**. Graph:
[`analysis-readouts.json`](docs/workflows/analysis-readouts.json).

---

## Logic and flow

48 nodes. **For Loop Open** and **For Loop Close**, **While Loop Open** and **While Loop
Close** iterate, and **Collect to List** gathers the results. **Condition Chain**, **Boolean
Reduce**, **Compare**, **Logic Comparison AND**, **Logic Comparison OR**,
**Logic Comparison XOR** and **Logic NOT** decide.
**Tensor Switch**, **Tensor Index Switch**, **Model Switch**, **Any Input Switch** and **Any
Switch (First Connected)** route, evaluating only the branch they pick. **Execution Gate**
stops a branch running at all. **Pause** holds a run for a look. **Combo Primitive** copies the
dropdown it is connected to and sets it from one place, **Combo Selector** names a model file,
sampler or scheduler, and **Text to Combo** chooses by name, each on a wire any dropdown takes.

For graphs that vary per iteration, or that skip work a condition rules out.

[`NODES.md`](NODES.md) under **WAS Suite/Logic** and its groups. Graph:
[`loops-for-loop.json`](docs/workflows/loops-for-loop.json).

---

## Numbers

29 nodes. **Number Expression** evaluates a formula, **Number Operation** and **Number
Easing** shape a value, **Number Counter** and **Number Range** step one per run, and
**Number List Statistics** summarises many. **Number List to Text** writes a list of numbers,
sigmas included, as one comma-separated line to type into a widget. **Number Sequence** builds a list from a start and
end or from typed values, shaped by a curve, repeated as a sawtooth, a wave or a staircase, and
drawn on the node with its points dragged into place. **Number List Plot** draws up to four
lists on the node. **Image Size to Number**, **Latent Size to
Number** and **Image Aspect Ratio** read a size, and Image Aspect Ratio hands the closest entry
of any aspect ratio dropdown it is wired to, so a new frame keeps a picture's shape.
**Image Size Stats** reads every size figure of a picture or a clip at once: width, height,
frame count, channels, longest and shortest side, megapixels, aspect ratio, orientation, alpha and
duration at a frame rate, each on its own socket and listed on the node.
**Resolution Selector (Advanced)** picks one
from a shape and an area in megapixels, counted as ComfyUI counts them or as a round million, or
from one edge in pixels, with every shape listed portrait and landscape and set by dragging the
corner of the frame it draws.
**Curve to Numbers** turns a drawn curve into values.
**Duration to Frames** turns seconds, or the length of a sound or clip, into a frame count at a
frame rate, snapped to the 4n + 1 or 8n + 1 counts video models take, and **Frames to Duration**
turns a frame count or an image batch into seconds, milliseconds, a clock time and a timecode,
so a video, its sound and its edits run the same length
([workflow](docs/workflows/duration-frames.json)).

For driving a setting from something the graph worked out rather than a typed constant.

[`NODES.md`](NODES.md) under **WAS Suite/Number** and **WAS Suite/Number/Operations**.

---

## Text, lists and dictionaries

69 nodes. **Text Multiline**, **Text Multiline (Code Compatible)** and **Rich Text Editor**
author text. **Text List**, **Text Split to List**, **Text List Slice**, **Text List Get** and
**Text List to Numbers** work on lists; **Text List Get** also reads a STRING list such as
**Multiline Text Lists**' lines, one entry per For Loop pass. **Text List Filter** keeps or drops
entries that match, and **Text List Sort** orders, dedupes and shuffles them, each keeping a list
of names in step.
**Text Dictionary New**, **Text Dictionary Get**, **Text Dictionary Keys**, **Text Dictionary
Items** and **Text Dictionary Update** work on key and value pairs. **Prompt Parse**, **Prompt
Tag Cleanup**, **Text Parse A1111 Embeddings**, **Text Add Tokens** and **Text Parse Tokens**
handle prompt syntax; Prompt Tag Cleanup also removes tags by name with `*` wildcards, renames
tags keeping their weight, and holds the first tags in front. **Text Replace Words** swaps words
and phrases across a whole batch from plain rules such as `a woman, woman -> [trigger]`, adds a
phrase to every text lacking it and reports what changed. **Text Cleanup** tidies case, spacing,
punctuation and endings, leaving `[tokens]` as written. **Text Extract** pulls regular
expression matches or one group out as a list. **Text Load Line From File**,
**Text Random Line** and **Load Text File** read from disk. **Fast Generate Text** writes text
with the language model in a loaded CLIP, as core Generate Text does, on ComfyUI's graph captured
decode, takes a system prompt, hands a reasoning model's thinking out on its own socket, and shows
on the node how long loading, reading the prompt and writing each took.

For prompt sets, per-run variation, and carrying structured values between nodes as text.

[`NODES.md`](NODES.md) under **WAS Suite/Text** and its groups. Graphs:
[`prompt-lists.json`](docs/workflows/prompt-lists.json),
[`fast-generate-text.json`](docs/workflows/fast-generate-text.json).

---

## Prompt terminology and a style library

`__animals__` in a prompt is replaced with a random word from the Noodle Soup Prompts pantry:
17,518 words across 82 terminologies, which ship with the pack and are read into the database on
first start. Terminologies and saved prompt pairs can be added, browsed, and moved between
machines as JSON or an AUTOMATIC1111 `styles.csv`. Both live in `was_state.db` beside
`config.yaml`.

For prompt variation without editing the prompt, and for carrying a style set across installs.

[`NODES.md`](NODES.md) under **WAS Suite/Text/Terminology** and **WAS Suite/Text/Styles**.
Graphs: [`noodle-soup-pick.json`](docs/workflows/noodle-soup-pick.json),
[`prompt-library.json`](docs/workflows/prompt-library.json).

---

## A system prompt library

System prompts and skill files are `.txt` and `.md` files in
`ComfyUI/user/was-node-suite/system_prompts`, in folders of any depth, each carrying its name,
model family and description as front matter. **Load System Prompt** draws the library on the node,
searched and filtered by folder and model family, with the chosen prompt's text, and hands that
text to a model's `system_prompt` input. **Save System Prompt** files a prompt into it.

A folder holding `SKILL.md` is a skill, and **Import** on the node adds one, or a folder of
prompts, from a folder on disk; **Import ZIP** adds the same from a zip, a skill's pictures and
videos with it. A zip holding a program, a link, a path out of its folder, a zip bomb or a picture
or video that is not what its name says is refused whole. The skill's `SKILL.md` is the system
prompt, and its other text files, such as `references/layout.md`, leave Load System Prompt on its
`documents` output for an LLM index, so a local model looks up what the skill references while it
answers.

The library ships with built-in prompt enhancers under **Built-in**, read-only, one folder per
model family: FLUX.1 to FLUX 3 Klein, Krea 2, LTX-Video and LTX-2, MAGI-2, MiniMax H3 and H3 Image, Wan, HunyuanVideo,
Kandinsky 6, Qwen-Image, Z-Image, ERNIE Image, MOSS-Image, Fibo and the tag-based SDXL models, and the Procedural Director
skill, which writes Procedural Scripts. Each
turns a short idea, a picture or an edit request into the prompt that model reads, and where the
model's makers publish an enhancer prompt, it is theirs, unchanged or with its changes listed.
Any prompt or skill opens in an editor on the node's library: **Edit a copy** on a built-in saves
an edited copy of your own, **Edit** and **Duplicate** change or copy your own, and **New** writes
one from scratch, for building on the built-ins without retyping them.

For keeping the instructions that steer Qwen, Gemma and other language models in one place,
picking one per node instead of pasting it, running skills written for Claude Code and Codex on
a local model, and expanding a few words into the prompt a particular image or video model
expects.

[`NODES.md`](NODES.md) under **WAS Suite/Text/System Prompts**. Files, front matter, skills and
the built-in prompts: [`docs/SYSTEM_PROMPTS.md`](docs/SYSTEM_PROMPTS.md). Graphs:
[`system-prompt-library.json`](docs/workflows/system-prompt-library.json),
[`llm-skill-prompt-enhancer.json`](docs/workflows/llm-skill-prompt-enhancer.json),
[`built-in-prompt-enhancers.json`](docs/workflows/built-in-prompt-enhancers.json).

---

## MOSS-Image captions and layouts written by a model

**MOSS-Image Compile Prompt** turns the caption or box layout a language model drafts, as the
MOSS-Image prompt enhancer skill has it write them, into the prompt MOSS-Image reads. A layout's
boxes are placed on the size being generated, and its summary tags, canvas and box tags are kept.
The panel lists the caption and every box.

The whole chain is ready made as **MOSS Prompt-Enhancement Skill**, in the Node Library under
Subgraph Blueprints › Comfy Blueprints › WAS Suite › Text › Prompt Enhancers: an idea and a size in, a MOSS-Image
prompt out, written by Qwen3 32B with the built-in skill. It needs `features.llm` on in
`config.yaml`.

For prompt enhancement that places subjects and lettering where the model is told to, on the
model already loaded for the generation.

[`NODES.md`](NODES.md) under **WAS Suite/Text**. Graph:
[`llm-skill-prompt-enhancer.json`](docs/workflows/llm-skill-prompt-enhancer.json).

---

## Qwen3 32B and other language models as a CLIP

**Language Model Loader** loads a language model from `ComfyUI/models/text_encoders` as a CLIP
that writes text, for core Generate Text, **Fast Generate Text** and **LLM From CLIP**. It reads
Qwen3 14B and 32B as one safetensors file in Hugging Face key names, in bfloat16 or quantized in
ComfyUI's own formats, and loads every other language model as ComfyUI reads it. Qwen2.5-VL 7B,
the Qwen-Image encoder, writes text and reads pictures with the output layer its file carries, and
Gemma 3 12B, the LTX-2 encoder, reads pictures too. Its panel shows
the model, its size, its layers and how its weights are stored. A prompt encoder with no output
layer, such as MiniMax H3's Qwen3-VL 32B, is refused by name.

For prompt writing, chat and retrieval on a larger model than the text encoders image models
ship with.

[`NODES.md`](NODES.md) under **WAS Suite/Loaders**. Files:
[`docs/MODELS.md`](docs/MODELS.md#language-models). Graph:
[`language-model-loader.json`](docs/workflows/language-model-loader.json).

---

## A small text encoder in place of a large one

**Text Encoder Bridge** runs a small text encoder where a model expects a large one. A bridge file
maps the small encoder's output into the large encoder's space, and the CLIP the node hands on
tokenizes as the large one, so it goes into the model's own encode nodes unchanged. **Text Encoder
Bridge Calibrate** makes a bridge inside ComfyUI from both encoders reading 600 shipped prompts,
with prompts of one's own read first, and its panel shows how closely the bridge matches prompts it
was not fitted on. A source sharing the target's tokenizer, such as Qwen3-VL-8B for MiniMax H3,
carries reference pictures as well as text.

For MiniMax H3 on a graphics card its 32B encoder does not fit, and for any model whose encoder is
the slow part of a run.

**Load Packed Text Encoder** loads one file holding a small encoder and the bridge or Plato's Key
that makes it answer as a large one, adapters included, so MiniMax H3 gets its encoder from a single
pick. The same file is a plain text encoder everywhere else: Load CLIP and text generation take it,
and **Qwen4 Text Encoder Loader** takes a Qwen 4 one.
**Save Packed Text Encoder** packs a pair into one file, and Text Encoder Bridge reads Plato's Key
files made by other packs. A one-file encoder for MiniMax H3 on smaller cards.

**Qwen4 Text Encoder Loader** loads Qwen4-35B-A3B text encoders, and a packed Qwen 4 with the pack's
own key conditions MiniMax H3 from one file. See
[NODES.md](NODES.md) and [`platos-key-text-encoder.json`](docs/workflows/platos-key-text-encoder.json).

[`NODES.md`](NODES.md) under **WAS Suite/Conditioning**. Files:
[`docs/MODELS.md`](docs/MODELS.md#text-encoder-bridges). Graph:
[`text-encoder-bridge.json`](docs/workflows/text-encoder-bridge.json).

---

## MiniMax H3 reads the prompt again: TE Recur and DiT Recur

**H3 TE Recur** runs a range of MiniMax H3's text encoder blocks several times, as damped steps,
before the rest of the encoder. It fills in what a prompt implies but does not spell out, such as the
bearskin hat on a palace guard, and keeps the shot's framing. Blocks come from presets or typed ranges
and single blocks, and the unrecurred prompt can be blended back in by a set share. Its steer pushes
the prompt toward one set of words and away from another on chosen passes, with the words never added
to the prompt: at an amount of 12 to 16 over three loops it carries a look such as black and white film
noir, along with the setting the words imply, such as the period of the cars and clothes.

**H3 DiT Recur** does the same inside the video model. Its text refiner runs several times once per
render, and the prompt's rows in chosen blocks reread the scene several times on the early steps, while
the picture's rows pass once. Blocks come from early, middle and late presets or typed ranges.

For MiniMax H3 prompts that leave details to the model, and for a look the prompt itself does not hold.

[`NODES.md`](NODES.md) under **WAS Suite/Conditioning** and **WAS Suite/Sampling**. Graph:
[`h3-te-recur.json`](docs/workflows/h3-te-recur.json).

---

## Llama-Index in ComfyUI

The nodes under **WAS Suite/LLM** are llama-index on the canvas: each part of a llama-index
pipeline, from the model to the agent, is a node, wired and queued like any other and run on the
models a graph wires in:

- **Models.** **LLM Loader** lists every local language model in one menu, text_encoders files and
  GGUF models together, so one graph takes either: a GGUF runs on llama.cpp with the mmproj
  beside it for pictures, any other file on ComfyUI's loader
  ([`llm-loader.json`](docs/workflows/llm-loader.json)). **LLM From CLIP** uses the language model inside a core **Load CLIP** or a
  **Language Model Loader**, such as Qwen3 or Gemma, with pictures. **LLM GGUF Loader** runs a GGUF file, the models LM Studio has downloaded included, and **LLM Transformers
  Loader** a Hugging Face model folder. **LLM OpenAI**, **LLM Anthropic**, **LLM Google Gemini**
  and **LLM Provider** reach hosted models and local servers such as Ollama and LM Studio, with
  keys read from the environment. **LLM Embedding Model** embeds text, and **LLM Unload** frees
  the models between steps.
- **Writing.** **LLM Complete** answers a prompt, the text a CLIP Text Encode can take. **LLM
  Chat** and **LLM Message** hold a conversation with pictures and sound. **LLM Structured
  Output** fills a schema as JSON. **LLM Prompt Template**, **LLM Token Count** and **LLM
  Messages to Text** handle the text around them.
- **Documents.** **LLM Load Documents**, **LLM Load Document**, **LLM Load Web Page**, **LLM
  Documents From DOC** and **LLM Text to Document** read text in, from notes and code to PDFs,
  Word documents, e-books and slide decks. **LLM To Documents** turns whatever a graph holds into
  documents: text, a list of text, pictures, frames spread across a video, a DOC, a conversation,
  found sources or table rows. **LLM Split Documents** cuts documents into chunks eight ways,
  **LLM Extract Metadata** labels the chunks with titles, summaries, questions, keywords and the
  names they mention, and **LLM Documents to Text** joins them for a prompt.
- **Pictures.** **LLM Load Images** reads a folder of renders with the prompt saved in each file,
  and **LLM Images to Documents** takes frames from the graph, either one described by a vision
  model on request. **LLM Image Embedding Model** and **LLM Image Index** make them searchable by
  words or by another picture, and **LLM Sources to Images** hands the pictures found back as an
  image batch.
- **Tables.** **LLM Load Table** reads CSV, Excel, JSON and SQLite files into tables that are
  only ever read, **LLM SQL Query Engine** answers questions about them by writing SQL, and **LLM
  Table to Documents** turns rows into documents for an index. **LLM SQL Retriever** finds the
  rows that answer a question, for a retriever tool or a recursive retriever.
- **Indexes and retrieval.** Vector, summary, tree, keyword, knowledge graph, document summary
  and image indexes, saved and loaded by name, and brought up to date with **LLM Index Insert**,
  which skips unchanged documents and replaces changed ones. **LLM Vector Store** keeps a vector
  index in a Qdrant, Chroma, LanceDB or FAISS collection on this machine, or on a Qdrant, Chroma
  or Postgres server, reopened with **LLM Vector Store Index**. **LLM Index Retriever**, **LLM
  BM25 Retriever**, **LLM Fusion Retriever**, **LLM Auto-Merging Retriever**, **LLM Router
  Retriever** and **LLM Auto Retriever**, which writes its own metadata filters, find chunks.
  **LLM Transform Retriever** rewrites the question first, as a made-up answer or a simpler
  question, and **LLM Index Node** with **LLM Recursive Retriever** searches short summaries
  first, then the retriever each one points to. **LLM Postprocessor** and **LLM Rerank** filter
  and reorder what is found before **LLM Retrieve** or **LLM Sources to Text** hands it on.
- **Answers and chat.** **LLM Query Engine** answers from retrieved chunks under a system
  prompt, such as a skill from Load System Prompt whose files are the indexed documents, with
  citations, showing a vision model the pictures found, and
  **LLM Query Transform**, **LLM Sub-Question Query Engine**, **LLM Router Query Engine** and
  **LLM Retry Query Engine** reshape, route or retry each question for **LLM Query**. **LLM Chat Engine** and **LLM Chat Session**
  hold a chat over them on a chat panel that saves each conversation under a name, with a menu
  to start, open, rename and delete them. **LLM Memory** adds static, facts and vector blocks,
  **LLM Memory History** reads a conversation back and **LLM Clear Memory** deletes one.
- **Agents.** **LLM Tool**, **LLM Query Engine Tool** and **LLM Retriever Tool** give **LLM
  Agent** a calculator, dates, Wikipedia, web pages, web search, a document and the indexes,
  **LLM MCP Tools** adds the tools of any MCP server named in config.yaml, and
  **LLM Run Agent** runs one agent or a team that hands work to each other, with every tool call
  in its trace.
- **Evaluation.** **LLM Evaluate** scores an answer eight ways, one of them against a second answer, **LLM Generate Questions** writes
  test questions from documents, and **LLM Evaluate Retriever** measures a retriever on them.

For prompt enhancement on the model already loaded for a generation, questions answered from a
folder of notes or a spreadsheet, finding past renders by what they show, and agents that look
things up before they answer.

The group is `features.llm`, off until its requirements are installed. [`NODES.md`](NODES.md)
under **WAS Suite/LLM**. Keys, folders and servers: [`docs/LLM.md`](docs/LLM.md). Graphs:
[`llm-chat-with-notes.json`](docs/workflows/llm-chat-with-notes.json),
[`llm-research-agent.json`](docs/workflows/llm-research-agent.json),
[`llm-picture-search.json`](docs/workflows/llm-picture-search.json),
[`llm-table-questions.json`](docs/workflows/llm-table-questions.json),
[`llm-vector-store.json`](docs/workflows/llm-vector-store.json),
[`llm-retrievers.json`](docs/workflows/llm-retrievers.json),
[`llm-to-documents.json`](docs/workflows/llm-to-documents.json),
[`llm-skill-prompt-enhancer.json`](docs/workflows/llm-skill-prompt-enhancer.json).

---

## Files, folders and archives

40 nodes. **Load Image Batch** and **Load Image Sequence** answer a paired `image_list` and
`filename_list`. Wired into **Image Save**'s `filenames`, the second saves every result under
the name it came in with, and text wired into `captions` is written beside each image under
the same name, `cat.png` with `cat.txt`, a captioned training set in one node. Both take one
value per image from a list output or a `LIST`, or one value for the whole batch. **Load Text
Batch** reads a folder of text files, or the file beside each name Load Image Batch hands on,
and **Save Text File** writes each text back under its wired name. Load Image Batch and Load
Text Batch answer the picked folder as `training/tus/`, which in a save node's
`filename_prefix` writes into the same folder under another root. **Image Save** and **Save
Text File** also save into ComfyUI's `input` folder and every folder `paths.allow_read` or
`paths.allow_write` lists, so a dataset is edited where its loaders read it.
**Image Load**, **Load Image Batch** and **Load Image
Sequence** read a 16-bit PNG at full precision, and a file marked linear with no curve applied.
**Image Save** encodes the files of a batch in parallel. Its `interface gallery` draws the
saved pictures in the node's panel with each caption shown over its picture on hover, a way to
read a captioned dataset back as it is written, including one saved outside ComfyUI's folders.
**Fast Save Animated WEBP** writes a batch as one animated WebP with its frames encoded in
parallel, lossless frames pixel for pixel. **Directory Listing** and **Path Exists** reach the
filesystem. Every file and folder menu a loader reads from also takes a path wired in as text,
such as `E:\images` from a String node, inside the folders the menu lists; **Image Load**,
**Load Video** and **Load Video Upload** take it on their `path` socket and keep their upload
button.

**Open ZIP**, **ZIP Add**, **Save ZIP**, **Zip Extract**, **ZIP Manage** and the three
`Load ... from ZIP` nodes put an archive on the wire. **Load Document**, **Save DOC**, **Text
to DOC**, **Convert DOC to HTML**, **Convert DOC to Plaintext** and **View DOC Metadata** do
the same for documents in six formats.

For batch work where output has to be matched back to input, and for graphs that read or write
an archive or a document directly.

[`NODES.md`](NODES.md) under **WAS Suite/IO**, **WAS Suite/Archive** and
**WAS Suite/Document**. Graphs:
[`folder-round-trip.json`](docs/workflows/folder-round-trip.json),
[`image-save-captions.json`](docs/workflows/image-save-captions.json),
[`zip-archives.json`](docs/workflows/zip-archives.json),
[`document-export.json`](docs/workflows/document-export.json).

---

## Reference pictures, clips and sounds on one node

**Load References** holds a grid of cards, one per picture, clip or sound, each added with
the + card, the picker or a file dropped on the node. Every card opens its own output: `image_1` to
`image_16`, `video_1` to `video_8` and `audio_1` to `audio_8`, revealed as cards are added. One
size rule covers every picture and clip frame: a megapixel cap, an aspect ratio or each file's
own, and fit and pad, fill and crop, stretch, or crop or pad. Clips are also read at one frame
rate when one is set. A clip or sound is trimmed on its card by dragging either edge of its
filmstrip or waveform, and the kept part is dragged to move it. Resting the pointer on a clip or
sound card plays its kept part on a loop, a clip muted in a small window above the card and a
sound aloud, and a trim plays the new part as soon as it is let go. Files uploaded from the picker
are added as cards at once and shown first in the picker, selected. In the picker, a clip or sound
plays while the pointer rests on it, and the Size slider makes the tiles larger or smaller.

For gathering the pictures, clips and sounds a reference-driven model takes, in one place and at
one size. Example: [`load-references.json`](docs/workflows/load-references.json).

[`NODES.md`](NODES.md) under **WAS Suite/IO**.

---

## A captioned training set, checked and fixed

8 nodes. **Load Dataset** reads a folder of pictures and the caption beside each one once, as a
dataset every dataset node shares; a node that changes it hands on a new dataset and leaves the
one it was given as it was, so one dataset feeds any number of nodes. **Dataset to Lists** opens
it into picture, caption and name lists for any image or text node, and **Dataset Update** puts
edited captions or pictures back by position or by name. **Dataset Filter** splits it by name, by
caption presence or by caption words, **Dataset Merge** joins two, and **Save Dataset** writes
the captions back beside their pictures or exports pictures and captions to another folder,
untouched pictures copied byte for byte.

**Dataset Health** scores a folder or a dataset on caption coverage, caption consistency,
picture quality, near-duplicates, aspect balance and, on request, faces, and draws a radar, the
figures behind each score and every flagged picture with its reasons. **Caption Statistics**
measures caption lengths, repeats and how many captions name the trigger, and lists the phrases
most captions share. Both measure and chart as [ZenTrainer](https://github.com/Nynxz/ZenTrainer)
by Nynxz does.

For preparing a LoRA training set: finding what is wrong, fixing captions such as swapping
`woman` for `[trigger]` across the whole set, and saving the result where the trainer reads it.

[`NODES.md`](NODES.md) under **WAS Suite/Dataset**. Graph:
[`caption-datasets.json`](docs/workflows/caption-datasets.json).

---

## A pose library searched by prompt

**Image Library Search** finds the pictures in a library folder that best match a description or a
whole generation prompt, and hands on the closest one for a depth or line preprocessor and a
ControlNet, with the best matches as a list of pictures at their own sizes. Each picture's caption
is the record a JSON manifest such as a pose set's `poses.json` holds, a `.txt` file beside it, the
prompt ComfyUI or AUTOMATIC1111 saved in it, or its file name. One model, EmbeddingGemma 2, reads
both the captions and the pictures themselves, so a photo named only by its file is still found by
what it shows; a 133 MB text model and SigLIP are lighter choices.

The panel draws the folder tree with each folder's picture count and index state, ticked to choose
what is searched, a bar for the camera view, filter words, the number of matches and one angle per
pose, and the matches themselves, which follow the prompt as it is typed. A click pins a match. With
**Pause** on, the run holds with the matches on the panel until one is clicked and **Continue** is
pressed. View words in the prompt, such as `side view` or `from below`, choose the angle of the
matched pose.

Every folder keeps its own index in `ComfyUI/user/was-node-suite/image_library`, made again only
for the pictures and captions that change. A folder of several pose sets in `ComfyUI/input/poses`,
or `output` read recursively, searches as one library, each set embedded once.

For finding the reference pose a prompt describes without browsing a gallery, choosing it by eye
before a generation carries on, and searching a folder of finished renders by the prompts that made
them.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Library**. Folders, pose sets, manifests and models:
[`docs/IMAGE_LIBRARY.md`](docs/IMAGE_LIBRARY.md). Graph:
[`image-library-pose-search.json`](docs/workflows/image-library-pose-search.json).

---

## Animation and video

43 nodes for clips, with the loaders and savers beside them. **Load Video (Advanced)**, **Video Dump Frames** and **Video Frame Sample
(Advanced)** read a clip. **Create Video from Path**, **Write to Video**, **Write to GIF** and
**Save Video (Advanced)** write one. **EMA-VFI Frame Interpolation** adds frames, **Video Super
Resolution (PS-SR)** enlarges them, **Camera Motion Trajectory from Images** measures the move,
and **Create Morph Image** blends between stills. **Audio Beat Map** maps a song's beats, bar
lines, drum hits and sections.

For getting frames in and out of a graph, for finishing a clip after sampling, and for timing
one to music.

[`NODES.md`](NODES.md) under **WAS Suite/Animation** and **WAS Suite/IO**.

---

## A video keyed to a song

**Audio Beat Map** maps a song with the Beat This! beat tracker: its beats and bar lines, meter, tempo
and tempo changes, kick, snare and hi-hat hits, note starts, and the sections it moves through, its
drops and builds marked, every hit placed on the beat division it lands on. **Beat Keys** picks the
moments a video lands on from that map: bar lines, beats or their divisions from 1/2 to 1/8, a drum,
section starts or drops, narrowed by a one-bar pattern such as `x...x...`, by section, by strength and
by density, with an envelope that rises into each key and falls after it in one of five curves.
**MiniMax H3 Prompt Relay** plays several prompts in turn inside one MiniMax H3 clip, each heard only
around its own frames under a global prompt, switched on beat keys, so a single take changes look or
action on the bar with no cut. Each prompt fades softly past its span as published, switches on the
frame, or is struck on its key, held and released back to the global prompt with a set attack, hold,
release and curve. **MiniMax H3 Beat Guide Frames** pins a picture on each beat key, its strength,
reach and mask set through H3 Apply RAMP. On MiniMax H3 Conditioning, `keys` takes beat keys: an asset
set to `beat keyframes` pins its pictures on the keys inside its scene, and a scene's beat prompts,
written in a `<beats>` block closing its prompt, take turns on the keys inside that scene. The Prompt
Timeline edits each scene's beat prompts, draws the keys and when each beat prompt plays, and snaps
scene ends and keyframes to the keys.

**Beat Curve** turns a song's loudness, drums, bass, mid and treble, its builds and drops, or a curve
drawn on the node into a strength over the clip, shaped by gain, offset, threshold, attack, release and
invert, and multiplied by another curve through `modulate`. **Beat Masks** draws a mask for every frame
that pulses with the song: noise, cells, rings, a spiral, a tunnel, a lattice, stripes or a
kaleidoscope, lit, grown or swelled by keys or a curve. **Beat Guide Audio** turns keys or a curve into
a guide track: a punch or clap on every key, or a whoosh or tone that swells with the curve. **H3 Audio
Guide** holds that track in a MiniMax H3 window's sound for the first share of the steps, then lets the
model make its own, so the action lands on the guide. **MiniMax H3 Mask Mix Guider** samples one clip
under two prompts at once, the scene everywhere and an effect wherever a mask is white.

For music videos and anything else cut, lit, posed or struck to a soundtrack.

Concepts, settings and what shows on screen: [`docs/H3_BEATMAPS.md`](docs/H3_BEATMAPS.md).
[`NODES.md`](NODES.md) under **WAS Suite/Animation**, **WAS Suite/Sampling** and **WAS
Suite/Latent/Video**. Graphs: [`was-beat-map.json`](docs/workflows/was-beat-map.json),
[`was-beat-music-video.json`](docs/workflows/was-beat-music-video.json),
[`was-beat-prompts.json`](docs/workflows/was-beat-prompts.json),
[`was-beat-audio-guide.json`](docs/workflows/was-beat-audio-guide.json).

---

## H3 Dials

**H3 Make Dial** turns prompt pairs that differ in one quality, such as still against running or plain
light against neon, into a dial: a direction in MiniMax H3's prompt space that works like a strength
slider. **H3 Make Dial from Pictures** makes one from two groups of pictures instead, such as daylight
shots against night shots or one art style against another. **H3 Combine Dials** mixes two dials into a
new file, each at its own weight, and can take the second dial's direction out of the first. **H3 Load
Dial** reads dial files from `ComfyUI/models/dials` or a `dials` folder inside `ComfyUI/models/loras`,
the H3-Dials library among them. **H3 Apply Dial** puts a dial on a model at a strength: steady, shaped
over the steps by an envelope or a drawn curve, painted per transformer block, or driven over the clip
by Beat Keys, an Audio Beat Map curve or Beat Curve, and only inside a mask such as Beat Masks. Chained
dials add up or lay one over another, and driven dials on one drive share one extra model call. The
Dials idea and file format are aimatlow's.

For steering motion, light, look and style without a LoRA, and for effects that land on the beat.

Beat-driven dials: [`docs/H3_BEATMAPS.md`](docs/H3_BEATMAPS.md#a-look-on-the-beat-h3-dials). [`NODES.md`](NODES.md)
under **WAS Suite/Sampling**. Graph: [`was-h3-dials.json`](docs/workflows/was-h3-dials.json).

---

## Edits, transitions and titles

**Video Join** joins clips with cuts, dissolves, dips and wipes, their sound crossfaded under
each join. **Video Look Transition** eases one grade into another over a stretch of a clip, such
as day into night. **Video Subtitles** burns in an SRT or WebVTT file or typed cues, wrapped to
two balanced lines with an outline, shadow or box. **Video Timecode** stamps timecode or a frame
number, drop frame included. **Video Lower Third** introduces a speaker in one of six styles, at the top or bottom
of the frame, sliding, rising or fading in.

For cutting and titling a clip without leaving ComfyUI.

[`NODES.md`](NODES.md) under **WAS Suite/Animation**. Graphs:
[`edit-and-titles.json`](docs/workflows/edit-and-titles.json),
[`lower-third-styles.json`](docs/workflows/lower-third-styles.json).

---

## Music, drums and effects made from nothing

**Synth Notes** reads melodies and chord progressions written as text, **Synth Drum Pattern** a line of steps for each drum,
**MIDI Load** a file from any music program, and **Synth Notes from Beats** follows the kicks, beats or chosen moments of a real
song. They share one wire, so any of them plays anything: **Synth Instrument** has 19 instruments, **Synth Voice** builds a sound
from waves, a filter and envelopes, **Synth Drums** has six kits, and **Synth Noise** makes weather, backgrounds, risers, whooshes
and impacts. **MIDI Save** writes the notes for another program. No samples and no model.

For scores, stings and sound effects that carry nobody else's licence.

[`NODES.md`](NODES.md) under **WAS Suite/Audio/Synth**.

---

## VST3 and CLAP plugins on the canvas

**Synth Plugin** plays notes on an instrument plugin installed on the machine, and **Audio Plugin** puts a clip through an effect,
each with the plugin's knobs laid out on the node as dials, menus and switches, and its presets listed. **Plugin Knob Motion** moves a knob in time with the music,
from a dubstep wobble that changes speed on every beat to a filter that opens on each note. Plugins run inside
ComfyUI, or each in a process of its own where `plugins.separate_process` is set. Nothing is installed for it.

**Off until `features.plugins: true` is set in `config.yaml`.** [`docs/AUDIO_PLUGINS.md`](docs/AUDIO_PLUGINS.md) has the folders,
the formats and what a plugin is allowed.

[`NODES.md`](NODES.md) under **WAS Suite/Audio/Plugin**.

---

## Dialogue replaced in a video

**Audio Overdub** swaps a new take of a line into a video's soundtrack. The node shows the picture
above the original sound's waveform, with the take as a clip beneath it that is dragged into place
against the mouth, trimmed by its edges and stretched by its corners with its pitch kept. The
original falls away under the take, and the node answers the video with its new soundtrack. One
node per line, chained.

For ADR and dubbing without leaving ComfyUI.

[`NODES.md`](NODES.md) under **WAS Suite/Audio**. Graph:
[`audio-overdub.json`](docs/workflows/audio-overdub.json).

---

## Restored footage

**Video Denoise** averages each frame with its neighbours along their motion, keeping detail that
moves. **Video Remove Dust** repairs specks and blotches that last one frame from the frames
either side. **Video Remove Object** fills a masked person or object with the background other
frames show, carried along their motion. What no frame shows comes out as its own mask, to fill
on one frame and wire back. It suits locked-off shots and pans; parallax, changing light and
motion behind the object degrade it.

For old, grainy or dusty footage, and for taking a passer-by out of a shot.

[`NODES.md`](NODES.md) under **WAS Suite/Animation**. Graphs:
[`restore-footage.json`](docs/workflows/restore-footage.json),
[`remove-object.json`](docs/workflows/remove-object.json).

---

## Faces restored through a whole shot

**Image Track Subject** with `follow` on `every find` follows every face, or every person, in
one pass, each on its own matte, and hands them on as a list, so everything downstream runs once
per subject. **Video Track Crop** cuts each subject out of every frame at one fixed size, its
window locked to the subject's own pixels and sized from its whole extent; with a YuNet face
model it locks to the eyes, nose and mouth and turns with the head. It also hands on the frame
that shows the subject in most detail, at that frame's own resolution. **Video Track Paste** lays
every subject's crops back into one clip, or an upscaled copy of it, each restored face moved,
sized and turned onto the original's landmarks and its colour and light matched. Frames where a
subject already held more detail than its crop keep their own.

For faces that are only smudges for most of a walk-up shot, restored by MiniMax H3 one face at a
time with each one's clearest frame as the identity reference.

[`NODES.md`](NODES.md) under **WAS Suite/Animation** and **WAS Suite/Image/Masking**. Graphs:
[`h3-video-face-restore.json`](docs/workflows/h3-video-face-restore.json),
[`h3-video-faces-restore.json`](docs/workflows/h3-video-faces-restore.json).

---

## A video built one segment at a time

**MiniMax H3 Conditioning** writes every segment of a MiniMax H3 video on one node. Each row is
one segment with its own prompt, length, transition, overlap, source, header and footer choice,
model, hold, sound and seed, and a new row appears as the last one is filled. `prompt_header`
and `prompt_footer` wrap the rows; a section a row writes itself, as `overall_soundscape:`,
replaces theirs for that row, and `header_footer_N` takes either, both or neither. A tag written
`<Subject 1: He-Man>` gives `<Subject 1>` a name the prompts can use in its place
([named tags](docs/H3_COND_TIMELINE.md#named-tags)). `t2va` takes
no pictures, `i2va` opens on a first frame, `fl2va` closes on a last one, `fl2va_batched` runs
every segment between a neighbouring pair out of one batch, and `ref2va` builds every segment on
shared references: up to 9 pictures, 3 clips each with its own soundtrack, and 3 sounds, named
`<Picture 1>`, `<Video 1>` and `<Audio 1>` in the prompts, at the size `ref_image_size` sets and
never under the short edge `ref_min_edge` sets, a smaller picture enlarged before it is encoded.
`aspect_ratio` and `megapixels` pick the canvas, a `width` or `height` above `0` sets that side,
and `loop` closes the last scene on the video's first frame. With `model_fl2va` and
`model_ref2va` both wired, each row's `model_N` picks the one that samples it: `auto` is ref2va
where the segment references anything and fl2va otherwise. Every prompt is encoded before
sampling starts. With `cache_prompts` on, the default, each encoded prompt is kept in
`<user_dir>/was-node-suite/prompt_cache/` and read back while its text, references and text
encoder are unchanged, so editing one row encodes only that row, and a run whose rows are all
kept never loads the text encoder.

**MiniMax H3 Asset** gives a segment its own picture, clip or sound: the frame it opens or closes
on, a keyframe pinned at any frame of it, or a reference its prompt names as `<Picture N>`,
`<Video N>` or `<Audio N>`, from ComfyUI's folders, any `paths.allow_read` folder or a wired
input. `(the video being made)` takes one frame of the video itself, for a later segment to
reference. Asset nodes chain, each into the next one's `assets`, and the last goes into `assets`
on the conditioning node.

**MiniMax H3 RefMod** adds RefMods to that chain: a character, place or voice encoded once and
kept in `models/refmods`, which a prompt names as `<Picture N>`, `<Video N>` or `<Audio N>` with
nothing encoded again. It reads the RefMods other RefMod packs save and takes a RefMod Stack's
bundle, and **MiniMax H3 Save RefMod** encodes pictures, a clip and a voice into one. A prompt
loads one by itself with `<ref:alice>`, `<ref:cast/alice=image,audio:0.6>` or the like, no node
needed ([RefMods](docs/H3_COND_TIMELINE.md#refmods)). For keeping a cast the same across scenes
and videos without wiring their pictures and sounds again.

**H3 Extend Window** opens each segment for a sampler and **H3 Extend Append** joins the result
onto the clip so far, dropping what was carried so no frame is written twice. The transition into
a segment is one of `carry` (the same shot goes on, picture and sound held), `refresh` (carried
with fresh noise, as much as `renewal` sets), `handoff` (a cut that opens on the last frame),
`reference (video)` (a cut that keeps the cast by referencing the last frames),
`reference (sample)` (a cut referencing stills from the whole clip), `cut` (a new scene, nothing
carried), `carry (audio only)` (a cut whose sound runs on, in whole 17 frame clips),
`carry (audio) + reference (video)` (a cut that keeps both) and `carry + reference (sample)` (the
same shot goes on and references stills from the scene it continues, so its set holds whatever
the prompt describes). A bridged cut that references the
scene before opens its prompt on a shot of that scene and cuts to its own shots where the bridge
ends. `sound_N` sets each segment's sound apart from its picture: `auto` as the transition does,
`carry` across any cut, `fresh` under a carried shot. `strength_N` loosens how firmly a segment
holds its pinned frames and references, and `seed_N` gives a segment a seed of its own. A cut
trims the 5 frames the model renders past its last whole clip. `drift_control` takes back the
contrast and detail carried frames gain, and `audio_release` opens a held soundtrack back up
where it meets new frames. With a `taeh3` decoder in `models/vae_approx`, `live_preview` draws
each segment as it samples.

**H3 Pin Video** holds a source video in one area of every window the loop samples, such as the
original clip in the top strip of a side-by-side canvas, so H3 redraws the rest of the frame
copying its motion, timing and camera, pass after pass, for a video-to-video restyle or character
swap of any length in one queued run.

**H3 Anchor Frame** holds the clip's first frame at the start of every later window and draws
attention toward it, so a long chain of pieces keeps the opening's cast, look and light.

**H3 Decode Video** decodes the finished clip one scene at a time into a frame cache on disk, each
scene that opens on a cut on its own, and **Save Video** writes it straight from the cache. Its
`crop_*` inputs keep one area of each frame, such as the redrawn half of a side-by-side canvas,
and `frame_limit` stops at a source clip's length.
**Video Cache** keeps any long frame batch on disk the same way, and **Load Video Cache** opens a
cache again after a restart. **H3 Save Clip** writes a finished clip with every scene boundary,
and **H3 Load Clip** reads it back whole or as it stood after any scene, so a later scene renders
again without the ones before it. **H3 Repair Window** and **H3 Repair Splice** redraw a stretch
of a finished clip, picture, sound or both, and write it back with everything else untouched.
**H3 Soundtrack** lays one long track, a music bed or a recorded dialogue, under the whole video
so it runs on unbroken across carries and cuts. **H3 Control** drives each segment with its own
stretch of one control video through the H3 Fun ControlNet-Union patch, whose weights the pack
does not ship. **MiniMax H3 Clip Select** takes one clip of a run with its own empty latent, for a
loop that samples every clip from fresh.

**H3 Low VRAM** samples long clips in less memory with the same result, **H3 Tiles** runs every
model call in overlapping tiles across the frame and windows along the clip, and **H3 Tiled
Sampler** refines a long or upscaled clip that way with KSampler's settings. All three keep a
joined clip's scene cuts.

For growing a video past the length one sampling pass covers, scene by scene, and for going back
to any part of it.

[`NODES.md`](NODES.md) under **WAS Suite/Latent/Video**, **WAS Suite/Sampling**,
**WAS Suite/IO** and **WAS Suite/Logic/Loop**. Graphs:
[`minimax-h3-prompt-timeline.json`](docs/workflows/minimax-h3-prompt-timeline.json),
[`minimax-h3-extend-loop.json`](docs/workflows/minimax-h3-extend-loop.json),
[`minimax-h3-ref2va-extend-loop.json`](docs/workflows/minimax-h3-ref2va-extend-loop.json),
[`minimax-h3-refmods.json`](docs/workflows/minimax-h3-refmods.json) with its cast saved as
RefMods,
[`minimax-h3-flf-pair-loop.json`](docs/workflows/minimax-h3-flf-pair-loop.json),
[`minimax-h3-scene-loop.json`](docs/workflows/minimax-h3-scene-loop.json),
[`minimax-h3-extend-loop-audio-carry.json`](docs/workflows/minimax-h3-extend-loop-audio-carry.json),
[`minimax-h3-extend-loop-derope.json`](docs/workflows/minimax-h3-extend-loop-derope.json)
with each segment de-roped before it joins.

---

## The Prompt Timeline

**The Prompt Timeline** is the editor window MiniMax H3 Conditioning opens from its **Open Prompt
Timeline** button: the run's scenes along a time ruler with tracks for pinned frames and
references, a media bin of every picture, clip and sound the pack may read, the assets already
attached for placing again, and every RefMod, the
chosen scene's settings, and a monitor that plays each segment as it samples and the finished video
once the run saves it. Dragging sets a scene's length, its overlap, its order, a keyframe's frame
and which scene a reference or RefMod belongs to, and each reference shows the tag its scene's
prompt names it by, a `<ref:...>` token's included. **Reference frame** makes the frame under the
playhead a picture reference in any scene. Every edit writes the node's rows and a chain of
MiniMax H3 Asset and MiniMax H3 RefMod nodes, so
the graph runs the same with the window closed, and one undo takes back one gesture. With **Beat
Keys** wired into `keys`, a Beats lane shows the song under the ruler: its sections and loudness, then
a row each for bars, beats, kick, snare, hi-hat and the beat keys, every pip named on hover. Dropped
files and dragged keyframes snap to the beat keys and scene edges, Shift placing them on the exact
frame, and an asset set to `beat keyframes` shows on every key inside its scene. Each scene's
prompt, the header and the footer switch between text and the Conditioning Stem Builder: stems from
the library, saved blocks with their own reference pictures, and each stem's strength, boost and
named or drawn curve. Each reference's RAMP strength and each pinned frame's guide strength, with a
mask, are set on its card, with no RAMP nodes. The **Show the Open Prompt Timeline button** setting, under WAS Node
Suite, hides the button.

With a language model wired into `vlm_clip`, the window writes too. **Write scenes** turns a
description of the video into every scene's prompt, a shared header and footer, and a transition
between each pair of scenes, casting each scene from the reference pictures in the asset chain.
**Rewrite** rewrites one scene's prompt to directions, or writes it from them where it is empty.
**Plan transitions** reads the scenes as they stand and picks each cut and carry. The **LLM
settings** tab holds the system prompt every one of them is written under, typed or picked from the
system prompt library, and how the model draws its words. Each job is a queued prompt of its own, so it waits behind any run, and the model is
never loaded by a render. **MiniMax H3 Scene Writer**, **MiniMax H3 Prompt Rewrite** and **MiniMax
H3 Plan Transitions** are the nodes those jobs run, and work on a graph of their own as well.

For laying out a whole video by eye, and for drafting it from a few sentences.

[`docs/H3_COND_TIMELINE.md`](docs/H3_COND_TIMELINE.md) for the window, tab by tab.
[`NODES.md`](NODES.md) under **WAS Suite/Latent/Video**. Graph:
[`minimax-h3-prompt-timeline.json`](docs/workflows/minimax-h3-prompt-timeline.json).

---

## Long MiniMax H3 video in one pass

**MiniMax H3 Context Window Prompts** samples a whole long clip in one pass with no loop, in
overlapping context windows, and gives each window the Prompt Timeline scene playing under it. Each
window continues from the finished frames of the one before. `anchor_frame` shows every window the
scene's first frame and `voice_anchor` lets it hear the scene's first window, so people, places and
voices stay the same across the minute. `anchor_attention` makes that first frame outweigh the
carried frames, so the last window keeps the light and look of the first, and `clip_in_ram` keeps the windows waiting their turn in system RAM. The chart on the node, and the
marks on the Prompt Timeline, show where every window falls. `context_windows` on MiniMax H3
Conditioning snaps every row to a whole number of windows of the size it sets, so every row starts
on a join and changing a length never leaves a part window; this node then samples in those
windows.

**MiniMax H3 Conditioning Upscale** resizes the first frame a conditioning carries to a latent that
was upscaled after it was encoded, so a second pass samples the bigger latent with the same prompts.

**MiniMax H3 Context Windows** samples any H3 latent too long for one pass, such as an upscaled clip
on its second pass, in the same chained windows, each continuing from the finished frames of the one
before. Frames its noise mask holds stay as they are, and its chart shows the windows over the spans
being sampled.

Both nodes hold the clip together the same ways. `anchor_frame` holds the first frame, or the first
frame of `anchor_latent`, at the start of every window, and `back_anchor` holds the first window's
last frame after its end, each from the step `anchor_frame_step` or `back_anchor_step` names. `carry_noise`
gives the frames a window keeps part of the noise, `freenoise` repeats the first window's noise,
`sound_first` makes the sound before the picture, and `resume` picks a stopped run back up from its last
finished window. A setting with nothing to act on is greyed out on the node.

**MiniMax H3 Window Director** takes the place of the custom sampler and makes the clip one window a
run, kept as a take in `output/was_window_director/<take>/`. Its panel shows every window: approve the
one waiting, make it again, go back to an earlier one, replace one between its neighbours, let Direct
approve them all, then blend or join the take. The model, prompt and settings can change between
windows, so a base model can set up the first window and another model make the rest.

For a long take built and checked a window at a time.

For a minute or more of one continuous scene, such as a dialogue, without stitching clips.

[`docs/H3_COND_TIMELINE.md`](docs/H3_COND_TIMELINE.md#rows-for-context-windows) for row lengths and
prompts that fit the windows. [`NODES.md`](NODES.md) under **WAS Suite/Latent/Video**. Graphs:
[`minimax-h3-context-window-prompts.json`](docs/workflows/minimax-h3-context-window-prompts.json), a
dialogue from text alone;
[`minimax-h3-haunted-hall.json`](docs/workflows/minimax-h3-haunted-hall.json), a long take that opens
on [`haunted-hall-first-frame.jpg`](docs/workflows/haunted-hall-first-frame.jpg) and keeps it as every
window's reference;
[`minimax-h3-window-director.json`](docs/workflows/minimax-h3-window-director.json), a canal take made one
window a run on the Window Director.

---

## MiniMax H3 attention made sparse

**H3 Sparse Attention** runs MiniMax H3's attention block-sparse with Sol-Attn, Spark-Attn, SLA or VSA,
layer by layer, while the layers H3's video suffers most for stay dense on the model's own
attention backend. Presets set which layers stay dense, and a written plan gives any layer a
setting of its own. Sparse layers compute in INT8 and soften fine detail, except Spark-Attn on its
`triton` kernel, which keeps the model's precision and needs Triton
(`pip install -r requirements/triton.txt`).

For faster, lighter H3 sampling where the speed is worth some softness.

[`NODES.md`](NODES.md) under **WAS Suite/Sampling**. Graph:
[`minimax-h3-sparse-attention.json`](docs/workflows/minimax-h3-sparse-attention.json).

**H3 Stripe Attention** runs StripeAttn: each video token reads its own horizontal stripe in every
frame, the whole frames beside it and a few regions picked by the sound, the prompt and the picture,
in full precision. The first fifth of the steps run dense. It needs `features.triton` and an NVIDIA
GPU.

For faster MiniMax H3 sampling on PyTorch attention with nothing quantised. On Comfy Kitchen
attention it is no faster than dense.

[`NODES.md`](NODES.md) under **WAS Suite/Sampling**. Graph:
[`minimax-h3-stripe-attention.json`](docs/workflows/minimax-h3-stripe-attention.json).

## A strength for each MiniMax H3 reference

**H3 RAMP Reference** and **H3 Apply RAMP** set how much attention MiniMax H3 gives each reference
picture, video or sound, by its tag: `0` leaves it out, `1` samples exactly as without the nodes,
and above `1` it outweighs the scene. The strength can move over sampling, apply to part of the
clip or the frame, and reach the prompt's words and the generated video separately. It holds under
H3 Reference Token Prune, context windows, the tiled samplers, H3 Sparse Attention, H3 Stripe
Attention and LiteCa Feature Cache. Wired to the prompt, H3 Apply
RAMP lists what each tag finds. **H3 RAMP Experiment** tries settings still being tested on one
reference of the chain, and at its defaults changes nothing.

For turning one reference down or up without resizing, compositing or dropping it.

Usage, settings and recipes: [`docs/H3_RAMP.md`](docs/H3_RAMP.md). [`NODES.md`](NODES.md) under
**WAS Suite/Sampling**. Graphs: [`minimax-h3-ramp.json`](docs/workflows/minimax-h3-ramp.json),
[`minimax-h3-ramp-mask.json`](docs/workflows/minimax-h3-ramp-mask.json).

---

## Conditioning stems

A conditioning stem is one encoded section of a MiniMax H3 prompt kept as a file: a character
with its reference pictures, a scene, a look or a soundscape. **Save Conditioning Stem** writes
one into `ComfyUI/models/conditioning_stems`, and **Conditioning Stem Builder** puts stems and
typed text together as blocks on the node, in order. Only the typed text is encoded on a run.
`<stem:minimax-h3-video/sound/Rain and jazz>` in a MiniMax H3 prompt places a stem, and
`<save:minimax-h3-video/sound/Rain and jazz>text</save>` encodes its text once and keeps it as one. **Load
Conditioning Stem** and **Conditioning Stem Join** build a prompt stem by stem. A stem holds no
prompt text unless its author wires it in. `<stem:motion/High speed:8:2:rise>` places a stem in a
MiniMax H3 prompt at an attention weight and a boost that follow a named or drawn curve over the clip,
or the beat keys wired in, so a block of motion or style counts for more than its share of the words, when it
is wanted.

For reusing a character, look or sound across prompts without encoding it again, and for sharing
one without its prompt.

<img src="docs/images/conditioning-stem-builder-node.jpg" alt="Conditioning Stem Builder with a character, a look, a place, an acting style, typed text and a blend of two scores" width="420">

**Open builder** shows the library by folder beside the prompt's blocks. A stem is dragged in,
reordered, set to a strength, or blended with a second stem.

<img src="docs/images/conditioning-stem-builder-window.jpg" alt="The builder window: the stem library by folder, and the prompt as coloured blocks" width="800">

The window's **Templates** tab keeps a whole prompt, every block in order, under a name of its own
in `ComfyUI/user/default/was-node-suite/stem_templates`. **Load** puts a template in place of the
prompt and **Add** places its blocks after the prompt's own. A stem or a template dragged into the
prompt lands where it is dropped, and a template dropped on the strip that appears over the prompt
replaces it whole.

<img src="docs/images/conditioning-stem-templates.jpg" alt="The Templates tab with a saved prompt, loaded back as its blocks" width="800">

Stems work with any text encoder that conditions on its hidden states. The library keeps each
model's stems under its own folder, such as `minimax-h3-video` and `moss-image`, and a stem works
only with the encoder it was saved from. A ready-made MiniMax H3 library of 366 stems and 12
characters covers film, animation and art looks, colour grades, lighting, camera moves, world
physics, acting styles, places, ambience, recording styles and music, at
[huggingface.co/WAS/conditioning-stems](https://huggingface.co/WAS/conditioning-stems). Its places
describe layout and objects only, so any look stem placed beside one sets how it is drawn.

<img src="docs/images/conditioning-stem-looks.jpg" alt="One harbour shot under six look stems: film noir, VHS camcorder, claymation, anime, ukiyo-e print and watercolour" width="800">

The same shot, seed and place stem under six look stems.

<img src="docs/images/conditioning-stems-moss.jpg" alt="MOSS-Image portraits: a look typed in full, the look and a lighting stem as tags, and two other tags" width="800">

One MOSS-Image portrait with a look typed, as a look stem with a lighting stem, and with both
tags changed.

**H3 Reference Token Prune** drops the parts of a reference video or picture that repeat, such as
a still background or the plain backdrop of a character sheet, so each step is faster and lighter. The rest of each reference is worked out
on the first step and reused on the steps after, held in system memory. With the prompt wired in,
the node draws each reference's first frame and the frames 25% and 75% in, with every dropped
patch darkened and every kept one tinted by why it was kept.

[`NODES.md`](NODES.md) under **WAS Suite/Conditioning/Stems** and **WAS Suite/Sampling**. The
library, tags, builder window and templates: [`docs/CONDITIONING_STEMS.md`](docs/CONDITIONING_STEMS.md).
Graph: [`conditioning-stems.json`](docs/workflows/conditioning-stems.json). The library:
[`conditioning-stem-library.json`](docs/workflows/conditioning-stem-library.json). Using it:
[`conditioning-stem-prompts.json`](docs/workflows/conditioning-stem-prompts.json). MOSS-Image:
[`moss-image-conditioning-stems.json`](docs/workflows/moss-image-conditioning-stems.json).

---

## Pika H3 Flex

**Pika H3 Flex LoRA** turns a MiniMax H3 fl2va or ref2va model into Pika H3 Flex: the matching
Pika adapter in bypass or merge mode, the release's video and audio shifts and its fp32 AdaLN.
**Pika H3 Flex Sampling** gives the release's six-step sigmas and core's re-noise sampler from a
knot list, which also writes a refining pass or a ladder that climbs back. **Pika H3 Flex
Canvas** gives the trained 480p and 768p sizes at eleven aspects and the frame count for 5 to
15 seconds. **H3 Hires Latent** encodes upscaled frames beside a clip's own sound for a second
pass at the larger size. The PikaTD files hold the Pika H3 Flex adapter at strength 0.5 inside
the four-step PTD files, so **H3 PTD Patch** alone makes Pika H3 Flex video, with no Pika node.

For Pika H3 Flex video with sound in six model calls, or in four with a PikaTD file, from text,
frames or references.

[`NODES.md`](NODES.md) under **WAS Suite/Sampling** and **WAS Suite/Latent/Video**. Files:
[`docs/MODELS.md`](docs/MODELS.md#minimax-h3). Graphs:
[`minimax-h3-pika-flex.json`](docs/workflows/minimax-h3-pika-flex.json),
[`minimax-h3-pikatd.json`](docs/workflows/minimax-h3-pikatd.json).

## Ad spots from a brief

**MiniMax H3 Ad Spot Prompt** turns a planned shot, timed beats with a spoken line, into the
prompt MiniMax H3 films, with the line timed to its words and captions to match. **Video Brand
Card** lays a logo, a tagline and a call to action over a clip's opening or ending, or adds them
as a card before or after it. The Ad Spot workflow joins them with MiniMax H3 Image drawing the
logo, product and actor, and a built-in writer planning the shot.

For a vertical 8 second advert with sound from a few lines of text.

[`NODES.md`](NODES.md) under **WAS Suite/Text** and **WAS Suite/Animation**. Guide:
[`docs/AD_SPOT.md`](docs/AD_SPOT.md). Graph:
[`minimax-h3-ad-spot.json`](docs/workflows/minimax-h3-ad-spot.json).

## MiniMax H3 in four to eight steps

**H3 PTD Patch** gives MiniMax H3 a Parametric Trajectory Distillation file's per-step adapters
and output heads. The file is picked in **Load PTD Patch**, and a stock sampler
on euler, scheduler `simple` and cfg 1 then finishes a clip with sound in the steps the file was
trained for, which the node hands to the scheduler. It reads the Ref2VA release on a ref2va
transformer and the fl2va release on an fl2va one, in bf16 or int8, on pruned and quantized
transformers, with other LoRAs still applied. Its panel shows the release, the steps, the
trained sigmas and what it checked about the transformer. A sampler given sigmas other than the
file's steps, such as the other release's, stops before its first step and names the right ones.
The adapters stay in system memory and reach the GPU one block at a time, tens of megabytes on
top of what the plain transformer needs. A PTD file can also carry a LoRA, held once and applied
at every step beside the step adapters, so a distilled style or adapter ships as one file. An
fl2va file can carry a second LoRA for the sound alone, blended with the step adapters at the
share the file sets or **sound_mix** gives.
**H3 PTD Sigmas** reads those steps back off any model made from the patch, so an extend loop
that switches between fl2va and Ref2VA samples every segment on its own file's steps.

For finished H3 clips at a fraction of the usual steps.

[`NODES.md`](NODES.md) under **WAS Suite/Sampling**. Files:
[`docs/MODELS.md`](docs/MODELS.md#minimax-h3). Graph:
[`minimax-h3-ptd.json`](docs/workflows/minimax-h3-ptd.json).

## A MiniMax H3 draft redrawn at a larger size

**H3 Save Draft State** keeps a few-step draft's starting noise, each step's clean estimate and its
finished latent in one file under `ComfyUI/output/h3_draft_states`. **H3 Load Draft State** hands
them to a full-schedule run of the same prompt: at the draft's own size, `hold_steps` 2 reproduces
the shot with the final model's quality.

**H3 Draft Guide** redraws the draft at a larger size with the same aspect ratio, sampled from pure
noise with no upscale model and `hold_steps` at 0. The draft at its own size sets a sharp look over
the first steps, then its enlarged frames place everything where the draft has it. With
`even_sharpness` on, each placement step calls the model twice, so pinned frames are as sharp as
the rest. **Spectrum Forecast**, **LiteCa Feature Cache** and **Block Residual Cache** work with it,
before or after it on the model.
**H3 Tiled Custom Sampler [WIP]** on `auto` runs it in overlapping time windows that each hold the
whole frame, for clips too long for the card in one piece.

**H3 Clip Guides** follows a clip that has no saved state, at the clip's own size: an older render, a
clip from another model or footage, made again with a new seed, model or LoRA. It pins one frame in
every 17, and the motion between them is the model's own. **Video Ends** gives the clip's first and
last frames for MiniMax H3 Image to Video.

For choosing a shot from quick drafts, then finishing that same shot at full size.

[`NODES.md`](NODES.md) under **WAS Suite/Sampling** and **WAS Suite/Conditioning**. Graphs, run in
order: [`minimax-h3-draft-state.json`](docs/workflows/minimax-h3-draft-state.json),
[`minimax-h3-draft-to-final-2x.json`](docs/workflows/minimax-h3-draft-to-final-2x.json). A clip
followed: [`minimax-h3-clip-guides.json`](docs/workflows/minimax-h3-clip-guides.json).

## The tokens a MiniMax H3 run takes

**H3 Token Counter** sits before the sampler, passes the model, prompts and latent through, and
counts the sequence MiniMax H3 or H3 Image attends over before the run samples: the text,
keyframes, references, sound and video tokens, the longer of the positive and negative prompts,
and the memory one copy of that sequence takes. Its panel then follows the run pass by pass: the
tokens in use at each step, as a patch such as **H3 Reference Token Prune** changes them, and the
most memory a pass allocated.

For sizing an H3 run to a graphics card before it samples, and seeing what a patch saved.

[`NODES.md`](NODES.md) under **WAS Suite/Sampling**. Graph:
[`h3-token-counter.json`](docs/workflows/h3-token-counter.json).

---

## MiniMax H3 Image at 16 megapixels

**H3 Image Sampler** samples MiniMax H3 Image's six steps in Sampler Custom. By default the first
three steps run on a latent a quarter of the size, which then grows to full size, and the step
into the final one takes fresh noise, so skin, hair and fabric come out clean at 4 to 16
megapixels. An edit with reference pictures runs every step at full size. `standard` mode keeps every step at full size with the composition of the model's own
sampler, and `renoise_steps` 0 there is that sampler exactly. The graph runs it at 16 megapixels
on a 24 GB card with **H3 Low VRAM** and **Free Memory**.

**H3 Image Blank Guidance** reads the prompt beside a blank picture, which makes text to image
more photographic: clean skin with real pores in place of speckled crust, crisper lashes, fur and
stone. `blank` mode does it on every step at no extra cost, and `subtraction` pushes the first
steps past the change the picture makes for still more detail. Strength sets how far, and both
modes change the composition.

**H3 Image VisRow Conditioning** takes the place of MiniMax H3 Image Conditioning and gives the
same photographic skin, fur and stone as a blank picture without spending `Picture 1` on it, so
its nine reference sockets stay free for an edit. `strength` 1 matches a blank picture, 2 is
crisper still, and 0 is the core node exactly. Reference pictures count toward `strength`, so an
edit with one reference at `strength` 1 is the core node exactly too.

The system prompt library's built-in **MiniMax H3 Image Prompt Enhancer** skill turns a few words
into the long, literal caption H3 Image follows best, and picks the aspect ratio to render at. Its
**MiniMax H3 Image Edit Prompt Writer** skill writes the edit prompt for reference pictures, with
notes on what each picture shows looked up from its documents.

**H3 Steppe VAE** is the H3 Image VAE decoding through Steppe's H3 to FLUX.2 latent translator and
a FLUX.2 VAE: small faces, lettering and fabric come out finer, the H3 decode's colour is kept, and
large pictures decode in tiles. It goes wherever an H3 Image VAE decodes.

**H3 Image Upscale** upscales photographs and photoreal renders with H3 Image's last two steps, which
redraw skin, grain, lettering and fabric at the new size. It enlarges in 2x passes, splits renders past 80
megapixels into tiles, and decodes through Steppe and
FLUX.2 when a FLUX.2 VAE is wired. Skipping 14 or 22 blocks and Sol sparse attention make it faster on H3's
own renders and blotch grainy photographs. Flat art and anime come out blocky. **H3 Skip Blocks** is the
block skip as a model patch for hand-built graphs.

For finished H3 Image pictures at the sizes the model is released for, and for enlarging photographs with
new detail rather than blur.

[`NODES.md`](NODES.md) under **WAS Suite/Sampling** and **WAS Suite/Loaders**. Graphs:
[`minimax-h3-image-sampler.json`](docs/workflows/minimax-h3-image-sampler.json),
[`h3-image-blank-guidance.json`](docs/workflows/h3-image-blank-guidance.json),
[`h3-image-upscale.json`](docs/workflows/h3-image-upscale.json).

---

## Kandinsky 6 video with sound

Kandinsky 6 runs on ComfyUI's own samplers and decoders: **Kandinsky 6 Model Loader** loads the transformer,
**DualCLIPLoader** with type `kandinsky5` and **CLIP Text Encode** read the prompt, **KSampler**
samples the picture and the sound together, and **VAE Decode (Tiled)** and **VAE Decode Audio**
turn them into frames and a soundtrack. **Empty Kandinsky 6 Latent** starts a clip, **Kandinsky 6 Image To
Video** starts one on a picture, **Kandinsky 6 Audio VAE Loader** loads the sound's decoder, and
**Kandinsky 6 Text Encode** takes what is seen and what is heard in separate boxes. Pro and Lite,
distilled and not, as released or as the int8 ConvRot and W6A8 checkpoints the pack publishes.

For text-to-video and image-to-video with a soundtrack generated alongside the picture.

[`NODES.md`](NODES.md) under **WAS Suite/Latent/Video** and **WAS Suite/Loaders**. Weights and
settings: [`docs/MODELS.md`](docs/MODELS.md#kandinsky-6). Graphs:
[`kandinsky6-lite-distill.json`](docs/workflows/kandinsky6-lite-distill.json),
[`kandinsky6-pro-distill.json`](docs/workflows/kandinsky6-pro-distill.json).

---

## Video enlarged with Kandinsky 6

**Kandinsky 6 Upscale Video** enlarges a clip two, 2.25 or four times with Kandinsky 6 video
super-resolution, redrawing fine detail in two steps per tile while the motion stays as it was.
**Kandinsky 6 Upscale Model Loader** loads the upscaler and **Kandinsky 6 Upscale VAE Loader** its
K-VAE. Any clip works, filmed or generated, at any size and any length: it is cut into the tiles
and five-second windows the model was trained on and blended back without seams. A VIDEO goes in and
comes out with its sound, written to disk as it is finished, so a long clip never has to fit in
memory. The upscaler comes as the int8 ConvRot, W6A8 and W4A8 files the pack publishes.

For finishing a generated or filmed clip at 1080p and above, with texture a resize cannot add.

[`NODES.md`](NODES.md) under **WAS Suite/Sampling** and **WAS Suite/Loaders**. Weights and
settings: [`docs/MODELS.md`](docs/MODELS.md#video-super-resolution). Graph:
[`kandinsky6-video-upscale.json`](docs/workflows/kandinsky6-video-upscale.json).

---

## Fibo 2.0 images and edits

Bria's Fibo 2.0 runs in ComfyUI: **Load Diffusion Model** loads Dev or Edit Turbo, **Load CLIP**
loads Qwen3-VL 4B, and **Text Encode Fibo 2** turns a structured JSON caption into the prompt and
negative, with up to five images to edit and a mask to repaint one. Captions that ask for text are
shown to the model as pictures of that text, as in training. **Fibo 2 Scheduler** gives the
released sampling schedule for the image size, and **Generate Fibo 2 Prompt** writes the caption
from a short idea, from pictures, or by revising an earlier caption, on the same Qwen3-VL. The
weights are Comfy-Org's, and Comfy-Org's Load CLIP type `fibo2` and its Fibo 2.0 model work with
these nodes too.

For photographs and designs that follow a long description closely, legible lettering, and edits
that change one thing and keep the rest.

[`NODES.md`](NODES.md) under **WAS Suite/Conditioning**, **WAS Suite/Sampling** and **WAS
Suite/Text**. Weights and settings: [`docs/MODELS.md`](docs/MODELS.md#fibo-20). Graph:
[`fibo2-generate-edit.json`](docs/workflows/fibo2-generate-edit.json).

---

## BluePixel 4K image edits

vivo's BluePixel-Turbo edits a picture at its full 4K size from one English instruction, in four
steps. **BluePixel Model Loader** loads the transformer, **BluePixel VAE Loader** loads the DC-AE
autoencoder it works on, **Text Encode BluePixel** turns the instruction and the picture into the
prompt, the negative and an empty latent at the edit's size, and **BluePixel Scheduler** gives
the released schedule. ComfyUI's own Load CLIP, CFG Guider, SamplerCustomAdvanced and VAE Decode
do the rest. The transformer comes in bfloat16 and as the int8 ConvRot, W6A8 and W4A8 checkpoints
the pack publishes.

For recolouring, retexturing or replacing one thing in a large photograph, such as a garment or a
hat, without scaling the picture down to edit it.

[`NODES.md`](NODES.md) under **WAS Suite/Loaders**, **WAS Suite/Conditioning** and **WAS
Suite/Sampling**. Weights and settings: [`docs/MODELS.md`](docs/MODELS.md#bluepixel). Graph:
[`bluepixel-edit.json`](docs/workflows/bluepixel-edit.json).

---

## Precise edits in a large picture

**Image Edit Crop** cuts the areas to edit out of a picture: every region of a mask, or each box
where no mask marks anything. Regions near each other share one crop and are edited together,
and regions far apart get crops of their own. `max_resolution` is the longest side a crop is
handed to the edit model at, such as 1024 for older edit models, 1536 for Qwen-Image-Edit 2511 and
MOSS-Image, or 2048 for MiniMax H3 Image. **Image Edit Restore** pastes each edited crop back through its own
region, feathered and with the edit model's colour drift removed, and leaves every other pixel of
the picture as it was. Both draw the picture before and after on the node. **Image Edit Regions**
finds the things in a picture with SAM 3.1 and picks what to change on the node: click a thing,
then edit, recolour, replace or remove it, and each picked edit goes to Image Edit Crop with its
own mask and prompt.

The incremental graph finds each area with ComfyUI's **WeVisOne-VL Detect** from a few words,
edits it with MiniMax H3 Image, and runs one stage per edit on its own demo picture: the car
repainted, the awning recoloured, the coffee cups turned to glasses of tea, the dog turned to a
cat, the cap to a beret and the yellow outfit to a maroon sweater. The loop graph makes the same
edits with a single stage inside a **For Loop**: three **Multiline Text Lists** hold what to find,
the change, and what to find once it is made, one line per edit, and **Text List Get** hands each
pass its line. An edit is added by adding a line to each list.

<img src="docs/images/wevisone-incremental-editing.jpg" alt="The demo picture before and after its six edits" width="800">

For changing several things in a large photograph, small or large, each at the edit model's own
resolution, with the rest of the picture untouched.

[`NODES.md`](NODES.md) under **WAS Suite/Image/Edit**. Graphs:
[`wevisone-incremental-editing.json`](docs/workflows/wevisone-incremental-editing.json) and
[`wevisone-incremental-editing-loop.json`](docs/workflows/wevisone-incremental-editing-loop.json),
which read [`wevisone-busy-street.jpg`](docs/workflows/wevisone-busy-street.jpg) from ComfyUI's
`input` folder,
[`minimax-h3-image-precise-edit.json`](docs/workflows/minimax-h3-image-precise-edit.json),
[`qwen-image-edit-precise-edit.json`](docs/workflows/qwen-image-edit-precise-edit.json), an edit
made with Qwen-Image-Edit 2511,
[`moss-image-precise-edit.json`](docs/workflows/moss-image-precise-edit.json), the same edit made
with MOSS-Image and its edit LoRA, and
[`image-edit-regions.json`](docs/workflows/image-edit-regions.json). Each graph carries the
download link of every model it loads. Guide, models and troubleshooting:
[`docs/IMAGE_EDITING.md`](docs/IMAGE_EDITING.md).

---

## Fast motion held for a refining pass

**H3 De-RoPE Stretch** finds where a MiniMax H3 clip moves fastest from its own latent, shows
those frames several times over, and encodes the stretched clip with its audio slowed to
match, pitch kept, as the start latent for a refining pass. `mode` picks how much is held:
`balanced`, `wide`, `economy`, or `manual` with the threshold, peak hold, bridge and ramp.
`audio_mode` picks how much of the audio the pass re-renders the same way, and `denoise` carries
the strength on. A prompt wired through it comes out with its pinned frames moved to where those
frames land in the stretched clip, so a first or last frame still opens or closes it. With the
model wired through it, `low_vram` runs each model block in slices for a lower memory peak.

**H3 De-RoPE Refine** samples the stretched latent in one pass, or in windows as long as H3's
longest pass where the stretch runs past it, each carrying the clip it shares with the window
before. A SAMPLER, such as an affine-wrapped one, can stand in for the named sampler.

**H3 De-RoPE Recover** takes the held frames back out, keeping the first showing of each or the
one nearest the source frame, as frames with the source audio beside them for Create Video, or,
with the video VAE wired, as an H3 latent carrying the source audio.

The clip comes in as frames, as a latent, or both. For a clip generated from text, H3 De-RoPE
Stretch takes the sampler's finished output and reads its motion and its audio from it. Inside a
Prompt Timeline loop, each segment is de-roped between its sampler and H3 Extend Append, refined
by the model that sampled it: the frames it carried stay as they were sampled, its last clip is
never held, and the next segment continues from the de-roped result.

For re-rendering fast action at a slowed pace and putting it back on the clip's own timing, in a
finished H3 clip, in a clip generated from text, or in every segment of a long video.

[`NODES.md`](NODES.md) under **WAS Suite/Latent/Video**. Graphs:
[`minimax-h3-derope.json`](docs/workflows/minimax-h3-derope.json) for a finished clip,
[`minimax-h3-derope-t2v.json`](docs/workflows/minimax-h3-derope-t2v.json) for a clip generated from text,
[`minimax-h3-extend-loop-derope.json`](docs/workflows/minimax-h3-extend-loop-derope.json) for
every segment of a Prompt Timeline video.

---

## Texture pushed into a generation while it is still forming

**Latent Affine** multiplies a latent and adds an offset to it where a mask says to. The mask is
procedural grain, a repeating shape, a reading of the latent's own detail or edges, or one wired
in: 26 patterns, each with its settings on **Affine Options**.

The same transform runs during sampling on **Affine Sampler**, **KSampler Affine Advanced** and
**Custom Sampler Affine Advanced**, on a curve **Affine Schedule** defines. `affine_acts_on`
chooses the picture the model has resolved, the noise alone or the whole latent, and
`affine_keep_colour` holds the overall or regional colour while the multiplier scales detail.
On a video model, prefer `content`.

For adding grain, fabric and surface detail that a prompt will not reach.

[`NODES.md`](NODES.md) under **WAS Suite/Latent/Transform** and **WAS Suite/Sampling**. Graphs:
[`affine-krea2.json`](docs/workflows/affine-krea2.json),
[`affine-minimax-h3-example.json`](docs/workflows/affine-minimax-h3-example.json).

---

## Starting noise shaped before the first step

**Affine Pattern Noise** applies the affine transform to the starting draw, so the noise carries
a pattern's structure from the first step. **Temporal Noise Hold** carries each video frame's
noise into the next rather than drawing every frame fresh, which returns a denser, more detailed
scene the further it carries. Both replace **RandomNoise** on any custom sampler.

**Latent Detail Boost**, **Blend Latents** and **Latent Batch (Advanced)** work on a latent
directly. Latent Detail Boost treats the video half of a MiniMax H3 latent and passes its sound
through unchanged. **SPEED Sampler** and **KSampler Cycle** are samplers of their own. **Fast
KSampler** samples exactly as KSampler does with a cheaper live preview: the preview decoder
stays loaded, the preview is decoded at the size it is shown, and `preview_every` skips steps.

**CNS Model Patch** is colored noise sampling on any model: every sampler that adds noise each
step, such as `euler_ancestral`, `dpmpp_2m_sde`, `er_sde`, RES4LYF's samplers or RES4SHO's
`hfx_stochastic`, moves that noise toward the frequency bands the image has not finished yet
instead of spreading it evenly. Each run measures how far every band had come at each step and
the next run of that model at that size uses the measurement, so it needs no setup for any
model. `auto` uses the published settings, one set for runs with CFG above 1 and one without;
`manual` sets the divider, power, tilt and energy by hand. Its panel shows how many noise draws
the run coloured, on which sampler, or warns when the sampler adds no noise to colour. Graphs:
[`cns-klein9b.json`](docs/workflows/cns-klein9b.json) and
[`cns-krea2.json`](docs/workflows/cns-krea2.json).

For steering a generation from its initialisation rather than correcting it later.

[`NODES.md`](NODES.md) under **WAS Suite/Sampling** and **WAS Suite/Latent**. Graph:
[`fast-samplers-and-savers.json`](docs/workflows/fast-samplers-and-savers.json).

---

## The distilled FLUX 3 Image Klein on its base model

**Flux 3 Flow Map Patch** gives the FLUX 3 Image Klein base model the distilled checkpoint's
target-time branch. With one of the distillation LoRAs from
[WAS/flux3_klein](https://huggingface.co/WAS/flux3_klein) on the base, it samples as the
distilled model does from 16 steps: the distilled picture from the same seed at CFG 1, and
more contrast and colour at CFG 2.5 to 3.5, which the distilled model does not take.

For the distilled model's look with CFG, on the base model.

[`NODES.md`](NODES.md) under **WAS Suite/Sampling**. Graph:
[`flux3-klein-distill-lora.json`](docs/workflows/flux3-klein-distill-lora.json). Files:
[`docs/MODELS.md`](docs/MODELS.md#flux-3-image-klein).

---

## A large frame sampled in tiles

**Tiled Diffusion Model Patch** makes a model denoise the latent as overlapping tiles inside any
sampler, each tile a picture the model's native size, blended where they meet. `start_percent`
and `end_percent` are shares of the model's own noise schedule: the steps before `start_percent`
lay out the whole frame, and the tiles take over from there. A shift set on the model before the
patch, by **Flow Shift** or ModelSamplingFlux, lays out only those whole-frame steps, and the
tiles run at the model's own shift.

For detail across a frame larger than the model's native size, with one composition and no
repeated subjects.

[`NODES.md`](NODES.md) under **WAS Suite/Sampling**. Graphs:
[`flux3-klein-tiled-diffusion.json`](docs/workflows/flux3-klein-tiled-diffusion.json),
[`moss-image-high-res.json`](docs/workflows/moss-image-high-res.json). Files:
[`docs/MODELS.md`](docs/MODELS.md#flux-3-image-klein),
[`docs/MODELS.md`](docs/MODELS.md#moss-image).

---

## Latents doubled, and carried between VAEs, by Steppe

**Steppe Upscale Latent** doubles a Wan 2.1 or FLUX.2 latent's width and height, and a Wan 2.1
video's frame rate, with an upscaler from **Load Steppe Upscaler**; the result decodes straight
away with the same VAE. **Steppe Translate Latent** turns a MiniMax H3 Image latent into the FLUX.2
latent of the same picture, with a translator from **Load Steppe Translator**, which also feeds
**H3 Steppe VAE**. **Steppe Measure HFF** reads a reference picture's fine detail as the `hff` both
take.

For a larger picture or a smoother video without a second sampling pass, and for decoding or
upscaling an H3 Image picture in FLUX.2's latent space.

[`NODES.md`](NODES.md) under **WAS Suite/Loaders**, **WAS Suite/Latent/Transform** and **WAS
Suite/Image/Analyze**. Graph: [`steppe-latents.json`](docs/workflows/steppe-latents.json). Files:
[`docs/MODELS.md`](docs/MODELS.md#steppe-latent-upscalers),
[`docs/MODELS.md`](docs/MODELS.md#minimax-h3).

---

## A flow model's shift and schedule

**Flow Shift** sets the shift of a flow model, such as FLUX 3 Image Klein, MOSS-Image, FLUX or
SD3, as a plain factor, or grows it with the square root of the picture's area. **Shifted Tangent
Scheduler** makes the two-stage arctangent schedule of RES4LYF's `bong_tangent` in the model's
own time, so the shift moves where the steps fall, with every setting of the curve exposed.

For more steps on the layout of a large frame, and a tangent schedule that follows the model's
shift.

[`NODES.md`](NODES.md) under **WAS Suite/Sampling**. Graph:
[`flux3-klein-tiled-diffusion.json`](docs/workflows/flux3-klein-tiled-diffusion.json).

---

## Fewer model passes where sampling is smooth, one more where detail forms

**Spectrum Forecast** runs some of a sampler's steps through the whole transformer and forecasts
the rest from them, between `start_percent` and `end_percent` of the model's noise schedule. With
`taper` on, the full steps sit closer together toward both ends of that window. MOSS-Image,
FLUX.1, Fibo 2, Qwen-Image, Wan and MiniMax H3 forecast their last block; other models forecast
their output. Forecast steps soften fine detail. With `history_device` on `auto`, the full steps'
features wait in system memory when they would take more than 15% of the card, so a MiniMax H3 clip
at 1.2 MP samples on an 8 GB card. Each context window and guidance pass keeps its own features.

**LiteCa Feature Cache** runs some steps through the whole transformer and rebuilds the rest from
caches of those steps, re-weighted at every full step. `speed` plans the full steps from the run's
own step count: `quality`, `balanced` or `fast`, with `start_percent` and `end_percent` setting how much of
the start and the end of the run stays full.
`custom` sets the warm-up, the interval and the forecast by hand. It works on MiniMax H3,
Qwen-Image, FLUX.1, FLUX.2, HunyuanVideo and Wan with any sampler. On samplers that add fresh noise
each step, such as er_sde, lcm and the ancestral and SDE samplers, a speed caches from 45% of the run,
the forecast goes no higher than order 1, and each cached step is a deterministic Euler step cleared
of the noise the sampler added since the last full step, while the full steps run the chosen sampler;
the panel names the change. On MiniMax H3, cached steps take the sound and, with `colour_carry` on,
the broad colour and tone from the last full step, so neither washes out. Each context window and
guidance pass keeps its own caches, and with `capture_device` on `auto` a full step adds them up in
system memory when they would take more than 15% of the card.

**Block Residual Cache** runs only the first and last blocks of MiniMax H3 on steps where the first
blocks' output barely changed, adding back what the middle blocks did on the last full step, kept in
system memory. `threshold` sets how much change a reused step may carry; the first 15% and the last
tenth of the run always run every block. It works in context windows, each window keeping its own.

**Adaptive Detail** tells the model a slightly lower noise level on the steps where detail forms,
and the picture comes out with more fine texture in the composition its plain steps make. `detail`
sets how much, and the push stops at `end_percent`, leaving the last steps to clean it up. `extra`
gives the steps with the most fine-detail error a corrective second pass, picked during the run.
It works on samplers that call the model once per step, such as euler, and after Spectrum Forecast
on the same model, where it brings back the detail the forecasts soften.

Each node's panel shows the run's steps: which ran in full or were forecast, and which were
refined.

For faster sampling, and for more fine detail from the same steps without moving the picture.

[`NODES.md`](NODES.md) under **WAS Suite/Sampling**. Graphs:
[`spectrum-and-adaptive-detail.json`](docs/workflows/spectrum-and-adaptive-detail.json),
[`liteca-feature-cache.json`](docs/workflows/liteca-feature-cache.json).

---

## MOSS-Image without banding, and past its native size

**Model Block Restore** puts a range of a model's transformer blocks back to another checkpoint of
the same model, with the LoRAs on the model still applied. Blocks 32 to 41 from MOSS-Image Base
remove the vertical banding MOSS-Image SFT draws across skies and smooth backgrounds.

**RoPE Extension Patch** scales a model's RoPE on every call longer than its native side.
MOSS-Image widens its RoPE frequencies and FLUX compresses its positions. Tiles at native size
from Tiled Diffusion Model Patch stay unscaled.

For MOSS-Image SFT pictures with clean gradients, and for frames longer than the model's native
side.

[`NODES.md`](NODES.md) under **WAS Suite/Sampling**. Graph:
[`moss-image-high-res.json`](docs/workflows/moss-image-high-res.json). Files:
[`docs/MODELS.md`](docs/MODELS.md#moss-image).

---

## Models and LoRA

38 nodes. **Power LoRA Loader** stacks LoRAs on one node, **Power LoRA Merger** bakes a stack
into a model, and **Apply Reweighted LoRA** reweights one. Each Power LoRA Loader row has a
strength curve over sampling, drawn in its LoRA window, for a LoRA that fades out once the
layout is set, comes in only for the detail, or hands over to another LoRA partway through; a
list on strength or on a row's weight, such as Number Sequence's, sets it per step as well. The
window's Blocks tab weights a row per model block, and its Overview reads the file's metadata
and, with Civitai Lookup and `features.network` on, its Civitai page, trigger words and previews.
Rows fold under their headers. `apply_mode` adds a LoRA at run time on quantized layers and
wherever merging would round its change away, which is most of a MiniMax H3 LoRA even on bf16,
and the loader's run-time LoRAs are held where ComfyUI counts their memory. On MiniMax H3 the
loader reads Diffusers and PEFT names, Acc LoRAs with their PDD head banks, and LoRAs trained on
the pruned or the unpruned transformer on either. Graphs:
[`power-lora-h3-curves.json`](docs/workflows/power-lora-h3-curves.json),
[`number-sequence-lora-schedule.json`](docs/workflows/number-sequence-lora-schedule.json). Power LoRA Loader
hands its rows on a LoRA stack wire, and Power LoRA Merger merges a stack from that wire, from the loader's model
output or from another pack's stack nodes in place of its own rows. All three take LoKr files
too, such as MOSS character LoKrs. Power LoRA Merger keeps a LoKr as a LoKr where it alone
covers a layer and writes the layer whole where it meets another LoKr or LoRA, so the merged
file holds every source exactly; `lokr_layers` on Power LoRA Merger Options writes those layers
as one smaller fitted LoKr, or as a LoRA, instead. The pack's LoRA nodes leave
out any part of a LoRA that does not fit the model, with one line in the console naming it.
**BLIP Analyze Image** captions,
**MiDaS Depth Approximation** estimates depth, **Image Remove Background** cuts a subject out
and hands on its mask for compositing, and **CLIPSeg Model Loader** and **SAM Model Loader** feed the masking nodes. **Model Info**
reports what a loaded model is.

Weights ship with the pack or download on first use to a stated folder:
[`docs/MODELS.md`](docs/MODELS.md).

[`NODES.md`](NODES.md) under **WAS Suite/LoRA**, **WAS Suite/Loaders** and
**WAS Suite/Image/AI**. Graphs:
[`face-detection.json`](docs/workflows/face-detection.json),
[`power-lora-stack.json`](docs/workflows/power-lora-stack.json).

---

## A model quantized in ComfyUI's own formats

**Quantize Model** turns a loaded diffusion model into int8 convrot, w6a8, w4a8, int8, fp8, mxfp8
or nvfp4, with any LoRAs applied before it merged in, and writes the file Load Diffusion Model
reads. Set to `like Comfy-Org`, it makes the file Comfy-Org publishes for that model and format.
Its panel shows the size before and after, what every other format would come to, and the layers
that lost the most.

For a smaller, faster copy of any finetune or merge, laid out as the official releases are.

[`NODES.md`](NODES.md) under **WAS Suite/Utilities**. Formats and releases:
[`docs/MODELS.md`](docs/MODELS.md#quantized-models).

---

## One render judged against another

**Compare Video** plays two videos on the node under a divider that drags left and right, both
from one clock. **Image Compare (Advanced)** does the same for stills, with metrics, showing
both at full resolution however far the graph is zoomed in.

For settling whether a change to a graph improved anything.

[`NODES.md`](NODES.md) under **WAS Suite/Animation** and **WAS Suite/Image/Analyze**.

---

## Parts of a graph that do not run

**Execution Gate** passes a value on while its switch is on. Switched off, the branch feeding it
is never evaluated and every node after it stops. `bypass_downstream` draws those nodes as
bypassed on the canvas instead. **Execution Gate Controlboard** lists every Execution Gate and
Any Gate in the workflow, subgraphs included, with a switch on each and **All open** and **All
closed** beside them. A gate whose `open` comes from a subgraph input or a Boolean node is
switched there; one whose `open` the graph computes is listed as `wired` and left to it.

For skipping an expensive sampler, or a save, on a condition the graph works out, and for turning
a large workflow's branches on and off from one node.

[`NODES.md`](NODES.md) under **WAS Suite/Logic**. Graphs:
[`execution-gate.json`](docs/workflows/execution-gate.json),
[`execution-gate-controlboard.json`](docs/workflows/execution-gate-controlboard.json).

---

## Content Viewer

<img src="docs/images/content-viewer.jpg" alt="Content Viewer" width="800">

Markdown, HTML, SVG, documents, code, JSON, CSV, logs and an image canvas, rendered in the node
and passed on unchanged. For inspecting what a graph is carrying without leaving the canvas.

The image canvas composes pictures as layers, and its output carries where each picture layer
sits: `bboxes` for the Bounding Box Editor, SAM3 Detect and Crop By Bounding Boxes, and
`elements` for MOSS-Image Layout Prompt, FLUX 3 Image Layout Prompt and the Ideogram 4 JSON prompt.
**CV Canvas Compose Batch** gathers the pictures, its `masks` slots carrying each Load Image's
transparency. For laying out a layout prompt by placing the pictures themselves.

Further views install as an extension `.zip`, configured under `viewer:` in `config.yaml`. Two
exist: [Image Search](https://github.com/WASasquatch/ComfyUI_Viewer_Image_Search_Extension) and
[OpenReel Video](https://github.com/WASasquatch/ComfyUI_Viewer_OpenReel_Extension).

[`NODES.md`](NODES.md) under **WAS Suite/View**. Graph:
[`content-viewer.json`](docs/workflows/content-viewer.json).

---

## Three.js scenes

48 nodes for geometry, materials, lights, cameras, model loading, rendering and path tracing,
with the scene drawn on the canvas. For building and rendering a 3D scene inside a graph.

**Three Viewer** is a viewport: orbit and frame a shot inside a gate the size of the Three Render
it feeds, pick objects and move, turn or scale them with a gizmo, and look from front, side or
top. With `override` on, that framing and those moves replace the upstream camera and placement
in the app it hands on, so the render matches what was framed, and they are saved with the
workflow. **Three Path Trace Render** takes a `denoise` strength, so a few dozen samples stand in
for hundreds. Every Three Viewer on the page stops drawing while a render draws, and starts again
when it ends. A viewer draws at most 60 frames a second, and a paused one only while it is
orbited or touched. **Three Track** with `offset_space` on `object` rides with its target and turns as
it turns, which is a chase camera. **Three Follow Ground** keeps a walking character on uneven
ground, a terrain or a cave floor, so it neither floats over dips nor sinks into rocks.

The group starts on. Set `features.threejs` to false in `config.yaml` to leave the 48 nodes
out.

[`NODES.md`](NODES.md) under **WAS Suite/Three**. Five graphs in
[`docs/workflows/`](docs/workflows). Guide, graphs and troubleshooting: [`docs/3D.md`](docs/3D.md).

---

## Blockout scenes filmed by MiniMax H3

**Three Blockout Scene** builds a grey-box set, its people, their motion and a list of shots from
a JSON scene, and writes the MiniMax H3 prompt to match, one line per shot. A language model writes
that JSON from one sentence through the built-in **Three Blockout Scene Writer** skill, and **MiniMax
H3 Reference to Video** films the render as live action with every block replaced by the real
thing. For directing the camera, the blocking and the cuts of a generated film without drawing a
frame. With **Audio Beat Map** wired to `beats`, shots are counted and cut on a song's beats, and a
shot's `sounds` land at set moments in it.

**Three Blockout Prop** stands a plain shape on the ground, chained one into the next to build a
set by hand, and **Three Camera Move** moves a camera with a preset move, from push in and orbit
to dolly zoom, chained to cut one move into the next.

| Graph | Makes |
|---|---|
| [`blockout-scene-film.json`](docs/workflows/blockout-scene-film.json) | A song and a sentence, a language model writing the scene, the grey box cut to the beat and filmed by H3 with the song under it |
| [`blockout-shot.json`](docs/workflows/blockout-shot.json) | A set built from chained Blockout Props, a push in, a crane and an orbit from Camera Moves, and H3 painting the grey box as a finished shot |
| [`video-blueprint-reshoot.json`](docs/workflows/video-blueprint-reshoot.json) | A video measured by Video Blueprint, written back as a blockout with a change asked for, and filmed again by H3 |

**Video Blueprint** turns a finished video into a blockout: it finds the cuts, measures each shot's
camera path and lens, places the people and objects it sees at their real size, and marks the sound
hits. Its brief and pictures go to the same writer skill, and `reshoot_directions` asks for a change,
such as another season or time of day. For remaking a shot you like with new people, places or
weather while keeping its camera and timing. With a hearing language model on `listener`, the sound
hits are named and the speech written down; with Shot Reader on `shot_reader`, each shot also gets
its own description.

Scene format, shot keys and troubleshooting: [`docs/BLOCKOUT.md`](docs/BLOCKOUT.md).
[`NODES.md`](NODES.md) under **WAS Suite/Three**.

---

## Point cloud worlds

**Point Cloud From Pictures** turns a few photos or a video's frames into a Gaussian splat and the
camera each was taken from, and **Point Cloud From Depth** lifts a picture or a video into a coloured
point cloud, holding a video's moving people frame by frame. **Point Cloud Camera Path** and **Point
Cloud Navigator** fly a camera through it, and **Point Cloud Render** draws each view with its depth
and the holes nothing covers. For walking a camera through a place seen in one photo or clip, past
where it was filmed. MiniMax H3 repaints the views whole, and **Point Cloud Refine** fits those
repainted views back into a sharp splat, so the world grows with every shot.

A person is captured with an orbit for the whole body and a spiral for the face and the detail: the
`spiral down` and `spiral up` moves on Point Cloud Camera Path turn at an even pace around whatever
sits in the middle of the view while the camera cranes down or up it. Point Cloud Refine's `cutout`
fits only the subject in each view, such as a person's mask, and leaves everything outside it
see-through.

| Graph | Makes |
|---|---|
| [`point-cloud-world.json`](docs/workflows/point-cloud-world.json) | A street photo and a walking video turned into point clouds and splats, flown through and repainted by H3 |
| [`point-cloud-world-explore.json`](docs/workflows/point-cloud-world-explore.json) | A drone video and a street photo grown into worlds by H3 shots baked back in, then toured |
| [`point-cloud-world-scenes.json`](docs/workflows/point-cloud-world-scenes.json) | Three H3 clips each lifted into a world and flown on past its end |
| [`point-cloud-reshoot.json`](docs/workflows/point-cloud-reshoot.json) | A walking video reshot from a camera drifting away from the original |
| [`point-cloud-picture-tour.json`](docs/workflows/point-cloud-picture-tour.json) | An H3 Image scene toured by H3, rebuilt as a splat and finished by Kandinsky 6 Upscale Video |
| [`point-cloud-person-spiral.json`](docs/workflows/point-cloud-person-spiral.json) | A person orbited by H3, rebuilt alone as a splat, then spiralled from face to shoes and fitted again |
| [`h3-source-clips-for-worlds.json`](docs/workflows/h3-source-clips-for-worlds.json) | H3 clips made to be grown into worlds |

[`NODES.md`](NODES.md) under **WAS Suite/3D/Point Cloud**. Core splat nodes, camera rigs, limits and
troubleshooting: [`docs/POINT_CLOUDS.md`](docs/POINT_CLOUDS.md).

---

## Generated 3D models in a Three.js scene

**Three Load Model** takes a model straight from a 3D generator: ComfyUI-Tripo's `model_file` on
`path`, or the 3D file socket core's Tripo, Hunyuan3D, Meshy, Rodin and Load 3D nodes put out on
`model_3d`, where a model from the pack's 3D nodes also goes. It reads glTF compressed with meshopt
or Draco, plays a VRM 0.x or 1.0 avatar's spring bones so hair and cloth swing as the model moves, resizes the model with `fit_size`,
stands it on the floor with `origin`, and reports its triangles, textures, clips, bones and
compression on the node. For lighting, animating and rendering a generated model the moment it
arrives, without exporting it anywhere. With `keep_as`, it keeps a copy of the model in
`ComfyUI/input`, so the generator can be bypassed afterwards and the menu still finds it.
`metalness` and `min_roughness` correct a generated model whose hair, skin or cloth came out
as polished metal, in the live view and the path tracer alike.

**Three Play Animation** keeps a walk on the spot with `root_motion`, so a path or a turn carries
the character without it jumping back each step. With `feet` on `flat when planted`, a clip
retargeted from another skeleton, such as a Tripo preset on a character in heeled boots, stands
on flat feet.

| Graph | Makes |
|---|---|
| [`tripo-turntable.json`](docs/workflows/tripo-turntable.json) | A Tripo model on a studio floor, a seamless 6 second turntable video and a path traced hero still |
| [`tripo-hdri-showcase.json`](docs/workflows/tripo-hdri-showcase.json) | A Tripo model on a turntable plinth inside an HDRI panorama, path traced with denoising |
| [`tripo-character-walk.json`](docs/workflows/tripo-character-walk.json) | Z-Image Turbo concept art, made into a rigged Tripo character walking on a turntable |
| [`tripo-render-to-art.json`](docs/workflows/tripo-render-to-art.json) | A Tripo model's depth pass painted in three styles through Z-Image's Fun ControlNet |
| [`tripo-reference-sheet.json`](docs/workflows/tripo-reference-sheet.json) | Eight views of a Tripo model as colour, depth and normal sheets |
| [`tripo-drow-turntable.json`](docs/workflows/tripo-drow-turntable.json) | A drow adventurer from a prompt: concept art, a Tripo model and a path traced HDRI turntable, each stage a subgraph |
| [`tripo-cave-asset-kit.json`](docs/workflows/tripo-cave-asset-kit.json) | Twelve cave camp props from Tripo text to 3D, kept for the scene and rendered as a lineup |
| [`tripo-drow-scene.json`](docs/workflows/tripo-drow-scene.json) | The drow rigged and walking through the cave camp, filmed by a wide and a chase camera |

The Tripo graphs need [ComfyUI-Tripo](https://github.com/VAST-AI-Research/ComfyUI-Tripo) and a
Tripo API key, set up as [`docs/3D.md`](docs/3D.md#setup-for-the-tripo-graphs) lists.
[`NODES.md`](NODES.md) under **WAS Suite/Three**.

---

## Models built from nothing

15 nodes. **Mesh Shape** gives boxes, balls, rings and pipes. **Mesh Extrude** raises letters, masks and
drawn shapes into solids with rounded, slanted, hollowed or chiselled edges. **Mesh Lathe** turns a drawn
line into a pot, a bottle or a cape, and **Mesh Sweep** draws a tube or a profile along a path, for handles,
horns, ropes and springs. **Mesh Boolean** cuts one closed model out of another, joins them into one skin,
or keeps what they share. **Mesh Displace** presses any procedural look, height map or picture into a
surface, with small triangles only where the relief bends, and **Mesh Paint** colours a model everywhere, in
its hollows or on its worn edges. For props, lettering and product shapes with no scan and no generator.

**Mesh Array** repeats a model in rings, rows, grids and along paths, seated on another surface where one is
wired. **Mesh Scatter** spreads thousands of copies over a surface by slope, distance and mask, kept as one
shape in the file. **Mesh Anchor** names a place on a model, set by a click on its picture, and **Mesh Attach** stands
something there, where it follows a rigged figure's bone. **Mesh Hair** grows hair, fur or grass that is
combed, clumped and curled, and rests on what is under it. **3D Model Merge** puts two models in one.

**Procedural GLSL Solid** sculpts a solid in a few lines of GLSL, and **Procedural Mesh** turns that, or any
procedural solid, into a real model with its colour, shine and metal. For shapes no outline can draw.

**3D Model Save** also writes USD, as `usdz` or `usda`, with materials, skeletons, motion, cloth and copies.
**Three Path Trace Render** and **Three Path Trace Viewer** have a lens: `aperture` softens what lies in front
of and behind `focus`.

| Graph | Makes |
|---|---|
| [`mesh-pot-of-grass.json`](docs/workflows/mesh-pot-of-grass.json) | A worn clay pot studded with brass, with soil, scattered pebbles, grass and a lettered label, saved as USD and path traced |

[`NODES.md`](NODES.md) under **WAS Suite/3D/Build**. Files, limits and troubleshooting:
[`docs/3D.md`](docs/3D.md#building-dressing-and-moving-models).

---

## Things that fall, break and blow

**Mesh Rigid Bodies** drops parts, pieces and copies, which hit each other, stack and settle by their true
shapes, hollows included, on a floor, on another model or on a character that moves. **Mesh Shatter** breaks a
closed model into solid pieces that fit each other exactly, evenly, from the point it was hit, as glass or as
splinters, and the pieces can hold together until a hit is hard enough. **Mesh Cloth** hangs, drapes and
blows a sheet as silk, cotton, wool, canvas, leather or rubber, over a table or a walking figure. Each answers
with a settled shape or an animation. For heaps, breakage, flags, capes and tablecloths, on the graphics card.

| Graph | Makes |
|---|---|
| [`mesh-shattering-jar.json`](docs/workflows/mesh-shattering-jar.json) | A painted Greek jar with two handles that drops, topples and breaks, path traced into a video |
| [`procedural-feature-presentation.json`](docs/workflows/procedural-feature-presentation.json) | A videotape era title: metal letters fall apart, the frames play backwards so they assemble, with a score written as text |

[`NODES.md`](NODES.md) under **WAS Suite/3D/Build**. Settings and troubleshooting:
[`docs/3D.md`](docs/3D.md#building-dressing-and-moving-models).

---

## A figure to dress, pose and walk

**Character Mannequin** makes an adult figure of any build, with a skeleton, fingers, eyes and a mouth that can
speak. **Character Pose** poses it, or any rigged character, by dragging a stick figure on the node, the feet
staying planted. **Character Motion** moves it with a motion capture clip made for any other skeleton, from a BVH, FBX,
GLB or VRMA file, with sliding feet held to the ground, a limb kept still to carry something, and an end
eased into its beginning for a loop. **Character Lip Sync** makes it speak a recording in any language: every
sound is heard, and lips, teeth and tongue take its shape and run into the next with the timing measured on
real speakers, meeting on each m, b and p, with a blink now and then, on the mannequin or on a VRM, VRChat,
Ready Player Me or ARKit avatar. For a stand-in, a reference for video, a
presenter, or a character wearing what the mesh nodes made.

| Graph | Makes |
|---|---|
| [`character-lip-sync.json`](docs/workflows/character-lip-sync.json) | A mannequin speaks a recorded line to the camera, rendered into a video with its voice |
| [`character-mannequin-cape.json`](docs/workflows/character-mannequin-cape.json) | A mannequin walking to a motion capture clip in a wool cape that swings with it, path traced into a video |

[`NODES.md`](NODES.md) under **WAS Suite/3D/Character**. Motion files and troubleshooting:
[`docs/3D.md`](docs/3D.md#building-dressing-and-moving-models).

---

## 3D models, meshes and characters

23 nodes. **3D Model Load** reads GLB, glTF, VRM, FBX and OBJ into one model with its materials,
skeleton, skin, shape keys and clips, and **3D Model Save** writes it as GLB, VRM 1.0 avatar, FBX,
OBJ, glTF or USD, to the output folder or to the input folder, where a generator's import menu lists
it. **3D Model Meta** sets an avatar's name, authors and licence terms. **3D Model Parts** keeps,
drops, merges, splits, renames and labels parts and adds another model. **3D Model Transform**
moves, turns and sizes a model and faces a rigged one forward, skeleton included. **3D Model
Material** tones down metalness and raises roughness on chosen parts, for hair or skin a generator
made look like chrome.

**Character Assemble** puts a separately generated head, hair and one extra piece on a body. It
faces the body forward, fits the new head over the head the body already has, cuts that head away
along with any hair hanging below the neck, seams the new head's neck into the body's with its hair
kept whole, tones its skin to the body's and stands the character at a set height. **Character Neck
Join** welds that head and body into one surface at the neck, so the seam cannot open, crease or
crack when the head turns. **Character Rig** fits a VRM humanoid skeleton to a standing character
from its own shape, fingers and eyes included, skins it, writes a VRM look-at and turns sloping
arms level into a T-pose, with no rigging service. **Character Springs** gives hanging hair, and a skirt or cape split off as
its own part, chains of spring bones and the body colliders to rest on, so they swing in VRM viewers,
games and the Three viewer. For a VRM avatar
made from a head and a body generated apart, without Blender.

**Mesh Decimate** cuts the triangle count and keeps UV seams, normals, skin and shape keys.
**Mesh Retopology** rebuilds a model as quads. **Mesh Remesh**, **Mesh Smooth** and **Mesh
Subdivide** even out, smooth and refine a surface. **Mesh Clean** welds, removes floaters and
broken faces and fills holes. **Mesh Symmetrize** mirrors one side onto the other, and **Mesh
Cut** cuts by a plane and caps the opening. **Mesh UV Unwrap** lays out new texture coordinates,
and **Mesh Bake Textures** bakes colour, normal, metallic-roughness, emissive and occlusion maps
from the original onto them. **Mesh Inspect** reports what a modeller checks before export. For
taking a generated model from millions of triangles to a light, clean asset with its look
intact.

**Mesh Render Views** renders a model's colour, depth and normals from cameras set round it, and
**Mesh Project Views** projects those pictures back into its base colour, roughness, metallic,
normal or occlusion map once any image model has enhanced, upscaled or repainted them, or Power
Preprocessor has read roughness or surface direction off them. For a sharper, cleaner or restyled
texture with matching surface maps on a generated model, from whatever image model suits the job.

Each of the 23 draws a report of the model it made: parts, vertices, triangles, quads, joints,
height and what it changed.

| Graph | Makes |
|---|---|
| [`tripo-character-vrm.json`](docs/workflows/tripo-character-vrm.json) | A body and a head generated apart by Tripo, assembled, rigged with the VRM skeleton and saved as a VRM avatar and a GLB |
| [`3d-upscale-textures.json`](docs/workflows/3d-upscale-textures.json) | A model's six projections each redrawn by MiniMax H3 Image at 67 megapixels from the projection itself and scaled to 4096, delit into flat colour, read for roughness and surface direction, recompiled into its base colour, roughness and normal maps with no metal, and shown in Preview 3D beside the original |

[`NODES.md`](NODES.md) under **WAS Suite/3D/Model**, **WAS Suite/3D/Mesh** and **WAS
Suite/3D/Character**. Formats, limits and troubleshooting:
[`docs/3D.md`](docs/3D.md#3d-models-meshes-and-characters).

---

## A graphics card kept cool

**GPU Probe** reads a card at one point in a run: its name and index, temperature, load, power,
clocks, memory in use and the models ComfyUI holds loaded, with their sizes. **GPU Thermal
Wait** holds a run until the card has cooled to around its idle temperature, given as a number,
wired from a GPU Probe taken at the start of the run, or left at `0` to be worked out from the
coolest reading since ComfyUI started and the cooling curve. **GPU Thermal Wait Model Hook**
pauses sampling whenever the card reaches a ceiling and resumes once it has cooled. **Sleep**
waits a fixed number of seconds. Each draws its readings on the node, the waits as a live
temperature trace or countdown.

For long videos, loops and overnight batches on a card that runs hot.

[`NODES.md`](NODES.md) under **WAS Suite/Utilities/GPU** and **WAS Suite/Utilities**. Graph:
[`gpu-thermal-wait.json`](docs/workflows/gpu-thermal-wait.json).

---

## Graph plumbing

**Bus Node** and **Bus Node (Dynamic)** carry many wires as one. **Fast Groups** toggles groups
of nodes. **Free Memory** releases VRAM mid-graph. **Display Any**, **Text to Console** and
**Debug Number to Console** print what is on a wire. The text Display Any shows selects with the
pointer, and its Copy button copies the whole value. **Image History Loader** and **Text File
History Loader** reopen what a previous run produced. **App Workflow** turns a graph into a
form.

For keeping a large graph readable, and for seeing what is on a wire without wiring a preview.

[`NODES.md`](NODES.md) under **WAS Suite/Utilities**, **WAS Suite/Debug**,
**WAS Suite/History** and **WAS Suite/Workflow**. Graphs:
[`app-workflow.json`](docs/workflows/app-workflow.json),
[`comfyui-interop.json`](docs/workflows/comfyui-interop.json).
