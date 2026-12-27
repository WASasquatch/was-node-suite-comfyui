# Procedural Math Functions

Build your own effects, animations, 3D worlds and textures from small blocks. A block makes a
pattern, bends one, colours one, or reads a picture, a video or a song. Wire a few together and
the result is a look nobody else has. There is no model to download, and live views on the blocks
show what each one makes while its settings are turned.

<a href="https://youtu.be/91WHuTc1yj0"><img src="images/procedural/video.jpg" alt="Procedural Math Functions, on YouTube: a galaxy drawn from maths, with an owl in neon, a black hole, crystals and folded silk below" width="800"></a>

[Procedural Math Functions](https://youtu.be/91WHuTc1yj0) shows the blocks at work, then plays a
music video drawn with nothing else.

<img src="images/procedural/worlds.jpg" alt="Sixteen scenes made of nothing but blocks: a silver galaxy, a comet, folded silk, a ringed planet, crystals, a kaleidoscope of gems, a storm, green caves, rain on an ocean, a black hole, woven cloth, ink, a clockwork orrery, a chrome ball, mountains under an aurora and a web of stars" width="1000">

Sixteen scenes from the music video. Every one is noise, shapes and arithmetic.

| Page | What it holds |
|---|---|
| [`NODES.md`](../NODES.md) | Every input, output and tooltip, under **WAS Suite/Procedural** |
| [Blueprints](PROCEDURAL_BLUEPRINTS.md) | 192 finished looks to drop on the canvas and open up |
| [Example graphs](#example-graphs) | Graphs that run as they are |

## The idea

A photo is a grid of dots. A **field** is a rule: ask it about any place, at any time, and it
answers with a number or a colour. A block takes fields in and gives a new one out.

- A rule has no size. The same graph draws a thumbnail and a 4K frame.
- A rule has no end. Noise goes on forever, across, down and into the picture.
- A rule can go in where a number goes. Put a photo in a line's `width` and the lines swell where the
  photo is bright.

## The words

| Word | Means |
|---|---|
| Field | A rule that answers a value, a direction or a colour at every place |
| Value | One number at each place, mostly 0 to 1. Black is 0, white is 1 |
| Direction | Which way and how far. Bends pictures, throws points, steers cameras |
| Points | Places. Marks are drawn at them |
| Shapes | Outlines. Drawn as lines, filled, or stood up in 3D |
| Solid | A 3D form, given as how far away its skin is |
| Noise | Seeded randomness with soft edges: clouds, veins, cracks, grain |
| Matte | A black and white picture that says where. White is in |
| Canvas height | The ruler. `1` is the whole height, `0.1` a tenth of it |

## One graph, block by block

<img src="images/procedural/graph.jpg" alt="Nine blocks on the canvas, numbered: Noise, Solid, a Formula that takes one from the other, a Color Ramp, a Camera fed by two Formulas, a 3D View and a Render" width="1000">

A flight through a cave, in nine blocks. The two without a number steer the camera.

| | Block | Does | Without it |
|---|---|---|---|
| 1 | **Procedural Noise** | Makes the rock's bumps | A smooth pipe |
| 2 | **Procedural Solid** | A hollow tube, without end | Nothing to fly through |
| 3 | **Procedural Formula** | Takes the noise away from the tube: `a - b * 0.8` | A smooth pipe |
| 4 | **Procedural Color Ramp** | Turns the same noise into purple, pink and gold | Grey rock |
| 5 | **Procedural Camera** | Goes forward with `time * 1.4`, along a path that sways | A still picture |
| 6 | **Procedural 3D View** | Looks at the rock through the camera and lights it | Nothing to see |
| 7 | **Procedural Render** | Draws it as a picture or a clip, for any other node | |

One change makes another world:

| Change | And it is |
|---|---|
| Noise `pattern` to `cells` | A tunnel of bubbles |
| Solid `shape` to `square tube` | A corridor |
| Solid `shape` to `ground` | A landscape |
| The colours on the ramp | A different planet |

## What a block shows

<img src="images/procedural/node.jpg" alt="Two blocks with labels: wires in on the left, settings that take a number or a wire, outputs on the right, the live view with a tab for each output, what kind of thing it is, and on Render the play button, time, the green line of ready frames and Draft" width="900">

| Part | Is |
|---|---|
| Live view | The block's own answer, drawn as settings change. Nothing is queued |
| Tabs over it | One for each output |
| Line under it | What kind of thing it is, and its lowest and highest number |
| **Play** and the slider | Time, for every live view at once |
| Green line | Frames that are ready to play |
| **Draft** | Rougher and faster, on the screen only. A run is always full quality |

A setting with a socket takes a number, a field, a picture or a mask.

## Put something in

| Start with | Block | Gives |
|---|---|---|
| A picture or a video | **Procedural Picture** | Its colours, frame for frame |
| A mask | Any matte input | An effect on the subject alone, or on all but the subject |
| A depth map or a normal map | **Procedural Picture** | Height lines round the form, fog, new light |
| Words | **Procedural Text** | Shapes to fill, trace, stand up in 3D or build out of a swarm |
| A song | **Procedural Beat** and **Loudness**, from a beat map; **Spectrum**, from the sound itself | Kicks, loudness and pitch as numbers |
| Nothing | **Procedural Noise**, **Pattern**, **Position** | Everything in the sixteen scenes at the top |

<img src="images/procedural/looks.jpg" alt="One video of an owl in sixteen looks, among them neon outline, linocut, stained glass, thermal camera, cross-stitch, hologram, halftone, sticker, pencil sketch, toy bricks and woodblock print" width="1000">

One video of an owl, sixteen blueprints.

## Noise and patterns

**Procedural Noise** is the natural side: seeded, endless, never the same twice across the canvas.

<img src="images/procedural/noises.jpg" alt="Eleven kinds of noise: smooth, ridged, cells, cell edges, random, billow, warped, plates, crystals, spots and scratches, and one with stretch at 12" width="1000">

| For | `pattern` |
|---|---|
| Clouds, soft drift | `smooth` |
| Veins, lightning, mountain ridges | `ridged` |
| Pebbles, bubbles | `cells` |
| Cracks, leather, dry earth | `cell edges` |
| Marble, smoke, liquid | `warped` |
| Puffs, moss, foam | `billow` |
| Shards, ice, stained glass | `plates`, `crystals` |
| Paint spots, snow, stars | `spots` |
| Wear on metal and film | `scratches` |
| Brushed metal, wood, water | Any, with `stretch` at `12` |

**Procedural Pattern** is the made side: every piece has its own random number, to colour, time or
turn it by.

<img src="images/procedural/patterns.jpg" alt="Twelve patterns: stripes, waves, rings, checker, grid, dots, bricks, hexagons, herringbone, weave, scales and triangles" width="1000">

`scale` counts repeats down the canvas, `width` how much of each is filled, and the `edge` output
rises from each border to its middle, for bevels.

## Materials

**Procedural Material** turns one height into every map a 3D program asks for.

<img src="images/procedural/material.jpg" alt="Dragon scales as eight pictures: lit, color, normal, roughness, metal, occlusion, height and packed" width="1000">

| Map | Goes to |
|---|---|
| `color` | Base colour, or albedo |
| `normal` | Normal. `normal_format` `OpenGL` for Blender, Unity and Three.js; `DirectX` for Unreal |
| `roughness`, `metal` | Roughness and metallic |
| `occlusion` | Ambient occlusion |
| `height` | Displacement |
| `packed` | Occlusion, roughness and metal in one picture, for glTF and Unreal |

- `tile` at `1` on every Noise and Pattern makes opposite edges meet, in every map.
- **Procedural Relight** holds a lamp over a material, a photo or a video. Wire `lamp_x` to time, a
  beat or a tracked subject.

<img src="images/procedural/materials.jpg" alt="Twelve materials under a lamp: brick, cracked earth, dragon scale, hammered gold, marble, mossy cobblestone, rusted metal, sci-fi panel, terrazzo, wood plank, worn leather and woven cloth" width="1000">

Twelve materials, each a blueprint with its colours and sizes on the outside.

**From a photo or a render.** **Power Preprocessor** reads maps off any picture. Its Comfy
Tatami model gives base colour, normal, height, roughness and occlusion of a flat texture, and its
`seamless` keeps a tile a tile. It reads relief from light and shade: a flat drawing reads as flat. See
[Models](MODELS.md#comfy-tatami).

<img src="images/procedural/read.jpg" alt="A picture of cobbles, the normal map Comfy Tatami reads from it, and the same cobbles lit from the right and from the left" width="1000">

## Move it

| To move with | Wire |
|---|---|
| Time | **Procedural Time**, or `time` in a Formula |
| A kick, a snare, a bar | **Procedural Beat**. A distance in `delay` sends each hit out as a ripple |
| Loudness, bass, treble | **Procedural Loudness** |
| Pitch | **Procedural Spectrum**, along any field: bars, rings, crowds, mountains |
| The clip's own movement | **Procedural Motion**, into Warp, Fluid or Move Points |
| Its own last frame | **Procedural Loop Start** and **Loop End** with `over_time` on: trails, growth, swarms |
| Shots and song parts | **Procedural Timeline**, then **Director**, **Cue** or **Mixer** |

The beat map comes from **Audio Beat Map**; see [Beat maps](H3_BEATMAPS.md). `start` on all three
sound blocks is where in the song the clip begins, in seconds.

**Procedural Timeline** holds clips on lanes, with the song's bars and the video's cuts marked.
Clips snap to both. **Procedural Director** plays up to eight looks from it, and works out a look
only while it shows.

<img src="images/procedural/timeline.jpg" alt="Procedural Timeline with labels: a song and a video wired in, three lanes with one clip each, sloping ends that fade, a curve with its points, the red line at the present moment, and the same timeline as text above" width="1000">

## Loops and tiles

<img src="images/procedural/tile.jpg" alt="One square tile of coloured scales outlined in amber, repeated six times with no seam" width="800">

| For | Set |
|---|---|
| Any clip that repeats, as a GIF, WebP or background | Render `loop` to the seconds its end melts into its start: `0.5` is quick, `1.5` soft |
| A clip that repeats with no melt | Noise `loop` to the clip's length in seconds, and whatever else moves driven by whole turns of **Procedural Time**'s `loop` output |
| A texture, wallpaper or game asset | `tile` at `1` on Noise and Pattern |
| A tile from anything else | Render `tile` to `both`. `tile_blend` is how wide the join is melted |
| A clear background | Render `background` to `clear` |

## Ask for it

**Procedural Script** holds a whole graph as text. Each line gives a name to a block, or to sums of
blocks, and `out` is the picture:

```python
# A moon over drifting fog
fog = noise("warped", scale=2, detail=5, speed=0.1)
far = length(direction(across - 0.3, down + 0.15))
night = color_ramp(y * 0.7 + fog * 0.5, "#070b1e, #1d2f63 55%, #8fb0dd")
moon = mix(night, "#fdf4d8", 1 - smooth(far, 0.11, 0.115))
out = moon + color("#ffdf9e") * exp(far * -7) * 0.6
```

<img src="images/procedural/moon.jpg" alt="The picture those five lines draw: a bright moon with a warm glow over drifting blue fog" width="640">

**Lay out as nodes** turns it into real blocks, under what is already on the canvas. One undo takes
them away.

<img src="images/procedural/script-nodes.jpg" alt="A black hole script laid out as 44 blocks on the canvas, each with its live view" width="1000">

A black hole, written as a script and laid out as 44 blocks.

The **Procedural Director** skill teaches a language model to write these. Pick it on **System
Prompt Library** under `Procedural`, wire it into any language model node, and ask for a picture in
plain words.

<img src="workflows/images/procedural-director.webp" alt="A moonlit sea: a silver moon, thin clouds and light glittering on the waves" width="640">

"A moonlit sea at night: a silver moon, thin blue clouds, and cold light glittering on slow waves",
written by a 9B model on the same computer.

- A strong hosted model follows a brief closely. A small local one, such as Qwen 3.5 9B with thinking
  on, starts from the nearest of the skill's 31 worked scripts and changes it: seas, cities, caves,
  titles, countdowns, materials, looks for a photo.
- The skill is about 20,000 tokens: give a local model a context of at least 32,000 tokens.
- A script is read, never run as code. It cannot open a file, reach the network or start anything.
- With `on_trouble` at `tell`, a mistake comes back as a sentence that names the line, what is
  wrong and what would be right. Send it back to the model and it repairs the script.

## Shaders in, shaders out

| Block | Does |
|---|---|
| **Procedural GLSL** | Runs a shader from Shadertoy, ComfyUI or a site as one more block. `iTime`, `iResolution`, `iFrame` and four pictures work, and four numbers it asks for are read from `control_1` to `control_4` |
| **Procedural Export**, `how` `shadertoy` or `glsl` | One shader as text. Noise, patterns, formulas and 3D fit in it; pictures, blurs, drawn marks and lines, words, loops and sound do not |
| **Procedural Export**, `how` `web page` | One file that plays the look in a browser, pictures and sound's movement included. Desktop browsers play it; a phone needs WebGL 2 with float textures |

A shader reads only what is wired into it, and a loop without an end is stopped. Shaders on
Shadertoy belong to their authors: the site's default licence forbids commercial use.

### A space station bumper

<img src="images/procedural/space-bumper.jpg" alt="Four frames: a ship on an exterior camera feed, four screens showing one cat, a corridor, and a glowing title on a metal plate" width="1000">

[`procedural-space-bumper.json`](workflows/procedural-space-bumper.json) is a fifteen second TV ident for any clip and title. Each
shot is one **Procedural GLSL**, and a second one after it is the lens, the film and the camera feed. The clip's own sound
plays in the room while its picture is up, and the station's music dips under it. It needs no model.

| File | Goes in |
|---|---|
| [`space-bumper-clip.mp4`](https://raw.githubusercontent.com/WASasquatch/was-node-suite-comfyui/main/docs/workflows/space-bumper-clip.mp4), or any clip, of which 7.8 seconds play | `ComfyUI/input` |
| [`space-bumper-sound.mp3`](https://raw.githubusercontent.com/WASasquatch/was-node-suite-comfyui/main/docs/workflows/space-bumper-sound.mp3) | `ComfyUI/input` |

| Setting on the finish block | Does |
|---|---|
| `control_1` | The camera feed: scanlines, a label, a clock and a frame that closes on its target. `0` = off; `1` = on |
| `control_2` | Bloom. `0.5` = a soft glow |
| `control_3` | Vignette. `0.65` = dark corners |
| `control_4` | Grain and colour fringes. `0.5` = a film camera |

| For longer or shorter screens | Set to |
|---|---|
| `num_frames` on the clip's loader, and `frames` on the third **Procedural Render** | The same number, 60 for each second. `468` = 7.8 seconds |
| The soundtrack | One of the new length, as the one supplied is timed to 7.8 seconds |

| Sound | Comes from | Switched off with |
|---|---|---|
| The show | The clip itself | `mute` on the track named `Show` |
| The station | `space-bumper-sound.mp3`, in **Load Audio** | `mute` on the track named `Station` |

| Setting for the sound | Does |
|---|---|
| `gain_db` on the track named `Show` | How loud the clip is |
| `gain_db` on the track named `Station` | How loud the music is |
| `mix` on **Audio Reverb** | How large the room sounds. `0` = none |
| `threshold_db` on **Audio Compressor** | How far the music dips. Higher = less |

At 960 x 720, as saved, it takes between one and a half and three minutes on an RTX 4090.

| Sees | Fix |
|---|---|
| A loader outlined in red | Its file is not in `ComfyUI/input`. Add it, then press `R` |
| A stretched picture | The scenes are framed for 4:3. Keep the width and height in that shape |
| The screens start over partway | The clip is shorter than 7.8 seconds |

### A late night bumper

<img src="images/procedural/night-swim.jpg" alt="Four frames: words painted on a pool floor, a swimmer in black and white, a red name under splashing water, and the name in neon on the floor of a pool at night" width="1000">

[`procedural-night-swim.json`](workflows/procedural-night-swim.json) is a twenty second station bumper cut from footage. One
**Procedural GLSL** develops each clip and puts words in it, and a second one is the film it is printed on. The last pool has
no footage in it. It needs no model.

| File | Goes in |
|---|---|
| [`night-swim-clips.mp4`](https://raw.githubusercontent.com/WASasquatch/was-node-suite-comfyui/main/docs/workflows/night-swim-clips.mp4), five moments one after another made with MiniMax H3, or a clip of your choice in each loader | `ComfyUI/input` |
| [`night-swim-sound.mp3`](https://raw.githubusercontent.com/WASasquatch/was-node-suite-comfyui/main/docs/workflows/night-swim-sound.mp3), 90 beats a minute with a cut on the beat | `ComfyUI/input` |

| Setting on the first block | Does |
|---|---|
| `control_1` | The look. `0` = pink slide film; `1` = gold; `2` = black and white; `3` = deep teal |
| `control_2` | The words. `0` = none; `1` = painted on the floor; `2` = red, under the surface |
| `control_3` | The white flash a shot opens on. `0` = a plain cut |
| `control_4` | How fast the picture creeps closer |

| Setting on the second block | Does |
|---|---|
| `control_1` | The red glow film leaves round bright things |
| `control_2` | Grain |
| `control_3` | Dust, hairs and weave. `0` = a clean copy |
| `control_4` | Vignette |

| Size | On an RTX 4090 |
|---|---|
| 1280 x 720, as saved | about 40 seconds |
| 1920 x 1080 | about 65 seconds |

| Sees | Fix |
|---|---|
| Floor words that do not lie flat in another clip | They are set in the perspective of the sample. Use `2`, which suits any water seen from above |
| Red words in front of the swimmer | The swimmer is told from the water by colour. Use a clip where the water is blue or green |

### A film studio logo

<img src="images/procedural/was-productions.jpg" alt="Four frames: a large dark figure standing in a foggy forest at dawn, Mount Rainier under a stack of coral lens clouds, gold letters rising out of the cloud, and the finished name" width="1000">

[`procedural-was-productions.json`](workflows/procedural-was-productions.json) is a seventeen second studio logo in wide film
format. Each shot is one **Procedural GLSL**, and another is the finish of the film. The words are three **Procedural Text** blocks,
and the mountain takes them as one picture, so the letters stand in the same light and cloud as the summit. It needs no model.

| File | Holds |
|---|---|
| [`rainier-height.png`](https://raw.githubusercontent.com/WASasquatch/was-node-suite-comfyui/main/docs/workflows/rainier-height.png), [`rainier-normal.jpg`](https://raw.githubusercontent.com/WASasquatch/was-node-suite-comfyui/main/docs/workflows/rainier-normal.jpg), [`rainier-photo.jpg`](https://raw.githubusercontent.com/WASasquatch/was-node-suite-comfyui/main/docs/workflows/rainier-photo.jpg) | 29 by 16 km round the summit: its height, the way the ground faces, and its photograph |
| [`forest-firs.png`](https://raw.githubusercontent.com/WASasquatch/was-node-suite-comfyui/main/docs/workflows/forest-firs.png), [`forest-floor.png`](https://raw.githubusercontent.com/WASasquatch/was-node-suite-comfyui/main/docs/workflows/forest-floor.png) | Three firs, two banks of fern and the boughs at the edge of the frame |
| [`was-productions-sound.mp3`](https://raw.githubusercontent.com/WASasquatch/was-node-suite-comfyui/main/docs/workflows/was-productions-sound.mp3) | The score |

All six go in `ComfyUI/input`. The height and the photograph are from the U.S. Geological Survey's National Map and are in the
public domain.

| Setting | Block | Does |
|---|---|---|
| `control_1`, `control_2` | The forest | How thick the fog is, and how far along the figure stands |
| `control_1` | The mountain | Seconds before the name starts to rise |
| `control_2` | The mountain | The clouds over the summit. `0` = a clear sky; `1` = a full stack |
| `control_3` | The finish | The shape of the frame. `2.39` = wide film; `0` = the whole canvas |

At 1920 x 1080, as saved, it takes about three and a half minutes on an RTX 4090. Keep the canvas at 16:9, as the survey is laid
out in that shape.

## Blueprints

A blueprint is a finished look in one node, with its main settings on the outside. Open it and every
block is there to change.

<img src="images/procedural/catalog.jpg" alt="The 192 blueprints as small pictures: titles, transitions, print looks, music visuals, worlds, materials and more" width="1000">

They stand in the node library under **Subgraph Blueprints › Comfy Blueprints › WAS Suite ›
Procedural › Blueprints**, and in node search by name. The [gallery](PROCEDURAL_BLUEPRINTS.md) shows every one.

| Category | For |
|---|---|
| Social | Covers, stickers, neon, split screens, phone clips |
| Music Video | Looks that cut, pulse and bloom with a song |
| Special Effects | Fire, rain, holograms, portals, glitches, transitions |
| Print and Art | Halftone, engraving, stitches, mosaics, paint |
| Professional | Lower thirds, charts, keys, mattes, finishing, materials |
| Worlds | Flights and scenes in 3D |

Those made for a clip take its size, upright or wide. The rest have `width` and `height`.

## Speed

| Slow | Faster |
|---|---|
| Live views while several blocks are open | **Draft**, or fold the blocks that are done |
| 3D View | `samples` `1`, `crevices` `0`, `shadow` `0` |
| Volume | A wider `gap` |
| Noise | Lower `detail` |
| A long clip | Fewer `frames` while building |

Blocks are drawn by shaders on the graphics card where ComfyUI's own shader support starts, and by
PyTorch where it does not, slower and with the same picture.

## When something looks wrong

| Sees | Fix |
|---|---|
| Black | Read the live views from the left. The first black one is the cause |
| Flat white | A value over 1. Bring it down with **Procedural Remap** |
| A hard edge that should be soft | Raise `softness`, or use `smooth(a, 0.4, 0.6)` in a Formula |
| Nothing moves | Noise `speed` is `0`, or nothing is wired to time |
| Nothing moves with the song | `start` is not where the clip begins in the song, or that drum rests there. Try `percussion`, or **Procedural Loudness** |
| It snaps on the beat | Wire Beat's `phase` into a Formula: `1 - smooth(a, 0, 0.6) + smooth(a, 0.75, 1)` swells into each hit and sinks after it |
| A 3D view with nothing in it | The camera stands inside the solid. Set `z` to `-1.4` |
| A jump where the clip repeats | Render `loop` is `0`. Set it to `0.5` |
| A seam where a texture repeats | One Noise or Pattern still has `tile` at `0` |
| "Buffering" on the player | Frames are being drawn. **Draft** gets there sooner |
| Part of a **Procedural GLSL** picture is unfinished, and the log says a loop was ended | The shader reached its limit of work for one pixel. Lower the steps written in it |

## Example graphs

| Graph | What it shows |
|---|---|
| [`procedural-flight.json`](workflows/procedural-flight.json) | Nine blocks: noise carved out of a tube, coloured, and flown through by a camera on a swaying path. The graph the guide takes apart. |
| [`procedural-3d-blocks.json`](workflows/procedural-3d-blocks.json) | Three scenes from solids and a camera: a cave of ridged noise, an endless city of one repeated box, and turning letters. |
| [`procedural-materials.json`](workflows/procedural-materials.json) | One height becomes every map of flaking paint over rust, a lamp passes over it, and Comfy Tatami reads the maps of another picture and lights it again. |
| [`procedural-timeline.json`](workflows/procedural-timeline.json) | Halftone, neon lines and melting on three lanes of Procedural Timeline, played over one picture by Procedural Director. Needs no files. |
| [`procedural-loops-and-tiles.json`](workflows/procedural-loops-and-tiles.json) | Noise that returns to its start, a flight without an end, a stone texture that tiles, a turning star on clear, and any video made to loop. |
| [`procedural-music.json`](workflows/procedural-music.json) | Points in a sunflower's spiral, each answering its own pitch, with the kick rippling out from the centre. |
| [`procedural-script.json`](workflows/procedural-script.json) | Procedural Script holds a black hole as 18 lines, with a button that lays them out as 44 nodes. |
| [`procedural-director.json`](workflows/procedural-director.json) | A request in plain words, the built-in Procedural Director skill, and a loop that sends mistakes back until the script draws. |
| [`procedural-shaders.json`](workflows/procedural-shaders.json) | A Shadertoy style shader wrapped round a tunnel, and a cave flight saved as a shader and as a web page that plays in a browser. |
| [`procedural-space-bumper.json`](workflows/procedural-space-bumper.json) | Four scenes drawn by shaders and finished with bloom, grain and a camera feed: stars, a ship, four screens that join into one picture, and a corridor to a title. |
| [`procedural-night-swim.json`](workflows/procedural-night-swim.json) | Two cards, three looks of pool footage, words painted on the pool floor, a name lying under the water behind a swimmer, and the same name in neon in a pool made of shaders. |
| [`procedural-was-productions.json`](workflows/procedural-was-productions.json) | A film studio logo: a still, dark shape in a foggy forest, then Mount Rainier, built from public survey data, under a tower of lens clouds as a gold name rises through the sea of cloud. |
