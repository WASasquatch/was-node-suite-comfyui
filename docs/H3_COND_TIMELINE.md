# MiniMax H3 Conditioning and the Prompt Timeline

**MiniMax H3 Conditioning** prompts every segment of a MiniMax H3 video on one node. The
**Prompt Timeline** is its editor window, opened from the node's **Open Prompt Timeline** button.
Every edit in the window writes the node's own widgets or a chain of **MiniMax H3 Asset** and
**MiniMax H3 RefMod** nodes, so the graph runs the same with the window closed. Graphs:
[`minimax-h3-prompt-timeline.json`](workflows/minimax-h3-prompt-timeline.json), three scenes
joined by the three common transitions, and
[`minimax-h3-refmods.json`](workflows/minimax-h3-refmods.json), a cast saved as RefMods and named
in every scene.

<img src="images/h3-timeline/window.jpg" alt="The Prompt Timeline" width="900">

## The node

One row per segment. A new row appears as the last one is filled; the window adds and removes
rows itself.

| Row widget | Holds |
|---|---|
| `prompt_N` | The segment's prompt |
| `duration_N` | Its length in seconds, snapped to the model's 17-frame clip grid |
| `overlap_N` | Frames carried from the segment before, or the frames of sound or reference a cut reads |
| `continuity_N` | The transition into it, from the table under [Transitions](#transitions) |
| `source_N` | The segment it continues from: `-1` the one before, `2` segment 2 |
| `header_footer_N` | `both`, `header only`, `footer only` or `neither` of `prompt_header` and `prompt_footer` |
| `model_N` | `auto`, `fl2va` or `ref2va`; `auto` is ref2va where the scene or its transition references anything, fl2va otherwise |
| `strength_N` | How firmly it holds its pinned frames and references, `1.0` as given; carried frames are always held exactly |
| `sound_N` | `auto`, `carry` or `fresh` |
| `seed_N` | `0` for the run's seed plus the segment number, any other value its own |

| Node widget or input | Holds |
|---|---|
| `mode` | `t2va`, `i2va`, `fl2va`, `fl2va_batched` or `ref2va` |
| `aspect_ratio`, `megapixels`, `width`, `height` | The canvas |
| `context_windows`, `context_length`, `context_overlap` | Every row snapped to a whole number of context windows of that size, for [Rows for context windows](#rows-for-context-windows) |
| `prompt_header`, `prompt_footer` | Text put before and after every row that takes them; a section a row writes itself replaces theirs |
| `ref_image_size` | The size reference pictures are encoded at |
| `ref_min_edge` | The shortest edge a reference picture is encoded at, `1024` by default; a smaller picture is enlarged, bilinear, and this wins over `ref_image_size` |
| `loop` | Closes the last scene on the video's first frame |
| `assets` | The last node of a chain of MiniMax H3 Asset and MiniMax H3 RefMod nodes |
| `vlm_clip` | A language model for the window's writing tools; never loaded by a render |

Every input, output and tooltip is in [`NODES.md`](../NODES.md) under **WAS Suite/Latent/Video**.

### Named tags

A reference tag takes a name after a colon, in the header or in a scene. The name then stands
for the tag anywhere in that scene's prompt, the header and the footer.

| Written | Sent to the model |
|---|---|
| `<Subject 1: He-Man> is the muscular hero in <Picture 1>, ...` | `<Subject 1> is the muscular hero in <Picture 1>, ...` |
| `<Subject 1: He-Man> is He-Man, the muscular hero in <Picture 1>, ...` | `<Subject 1> is He-Man, the muscular hero in <Picture 1>, ...` |
| `He-Man sits at a chair.` | `<Subject 1> sits at a chair.` |
| `He-Man's sword glows.` | `<Subject 1>'s sword glows.` |
| `He-Man (S1) says, <d>[English] I am He-Man!</d>` | `<Subject 1> (S1) says, <d>[English] I am He-Man!</d>` |
| `a banner reading "He-Man Fan Club"` | unchanged |

- Names match whole words and are case sensitive. `<Picture N>`, `<Video N>` and `<Audio N>`
  take names the same way.
- Spoken lines, quoted on-screen text, other tags and the line that gives the name keep it as
  written. The model reads the name only where it is kept.
- A name a scene gives takes precedence over the same name in the header.
- The node's report lists every name and the tag it became.

## RefMods

A RefMod is a reference encoded once and saved: a character, a place, a style or a voice. A
scene's prompt names it as `<Picture N>`, `<Video N>` or `<Audio N>` like any other reference,
and nothing is encoded again.

| RefMods live in | |
|---|---|
| Windows portable | `ComfyUI_windows_portable\ComfyUI\models\refmods` |
| Any other install | `ComfyUI/models/refmods` |
| More folders | A `refmods:` entry under a root in `extra_model_paths.yaml` |

| Which files load | |
|---|---|
| Saved by **MiniMax H3 Save RefMod** | One file per name; a look and a voice saved together are one file |
| Saved by ComfyUI-MiniMaxH3Mod or ComfyUI-Fantastic-MiniMaxH3-PromptBuilder | The same format; a bundle loads every member |
| A `.png`, `.jpg` or `.webp` of the same name beside it | The RefMod's picture in the Media bin and on its chip |

| A RefMod reaches a scene through | Its tags are numbered |
|---|---|
| A **MiniMax H3 RefMod** node on the asset chain, a file picked or a RefMod Stack's bundle wired | In chain order, with the other assets |
| A RefMod tile dragged from Media onto References or All scenes | As a MiniMax H3 RefMod node at the end of the chain |
| A `<ref:...>` token in the scene's prompt, header or footer | After everything on the chain, in the order the tokens are written |

### RefMods in a prompt

A `<ref:...>` token loads a RefMod for the scene whose prompt holds it, or for every scene that
takes the header or footer holding it, and is sent to the model as the tags it took.

| Written | Loads | Sent as |
|---|---|---|
| `<ref:alice>` | Everything `alice.safetensors` holds | `<Picture 2> and <Audio 1>` |
| `<ref:cast/alice>` | The file in the `cast` subfolder | The same |
| `<ref:alice=image>` | Its picture alone | `<Picture 2>` |
| `<ref:alice=audio>` | Its voice alone | `<Audio 1>` |
| `<ref:alice=image,audio>` | Both, as `<ref:alice>` | `<Picture 2> and <Audio 1>` |
| `<ref:alice:0.6>`, `<ref:alice=image:0.6>` | At strength 0.6; `1` as saved | As above |

- The parts are `image`, `video`, `audio`, and `look` for whichever picture or clip it holds.
- A name without a folder takes a file at the top of `models/refmods` first; where two subfolders
  hold the name, the run stops and names both.
- Case and the `.safetensors` suffix do not matter.
- A reference two tokens of one scene load is loaded once and both tokens take its tag.
- The node's report lists each token and the tags it became, as
  `prompt <ref:alice=image> = <Picture 2>`. The Prompt Timeline shows each on the References track
  with its tags, and in the Scene tab marked **In the prompt**.

### Beat prompts

A `<beats>` block closing a scene's prompt holds beat prompts, one per line. With Beat Keys wired
into `keys`, each beat key inside the scene starts the next line, cycling, while the scene's own
prompt holds the shot; before the first key the scene's prompt plays alone. Without `keys`, the lines
share the scene evenly. The model wired into `model_fl2va` or `model_ref2va` is patched for that scene
alone.

```
The dancer moves through a concrete garage lit by warm sodium lamps.

<beats mode="envelope" hold="0.25" release="0.5" curve="ease out">
Every ceiling lamp flashes cold white.
The lamps turn deep blue.
</beats>
```

| Setting | Values | Default |
|---|---|---|
| `mode` | `gaussian`, as published, fades each line softly past its span; `hard` switches on the frame; `envelope` strikes each line on its key, holds it, then releases it back to the scene's prompt | `gaussian` |
| `strength` | How firmly each line keeps to its time; `0` plays every line throughout, `2` switches sharper. `hard` ignores it | `1` |
| `sigma` | `gaussian` fade past a span, in latent frames of 4 video frames | `0.932` |
| `attack` | `envelope` seconds a line rises before its key | `0` |
| `hold` | `envelope` seconds a line stays at full after its key | `0.25` |
| `release` | `envelope` seconds a line falls after the hold | `0.5` |
| `curve` | Shape of the `envelope` rise and fall: `linear`, `ease in`, `ease out`, `ease in-out`, `exponential` | `ease out` |

- `prompt_footer` is heard across the whole scene, after the beat prompts.
- The node's report lists each scene's beat prompts and the frames their keys fall on.
- Graph: [`was-beat-prompts.json`](workflows/was-beat-prompts.json).
- Beat maps, keys and what shows on screen: [`H3_BEATMAPS.md`](H3_BEATMAPS.md).

## The window

| Area | Shows |
|---|---|
| Media | **Inputs**: every picture, clip and sound the pack may read, by kind and folder; files dropped here upload to `ComfyUI/input`. **Assets**: what the node already has attached, one tile per file or wired source with where it is used. Under them, every RefMod in `models/refmods` with what it holds |
| Scene, Video settings, LLM settings | The chosen scene, the whole video, and the language model tools |
| Monitor | **Preview**, each segment as it samples, and **Final**, the video the run saved |
| Timeline bar | Add scene, Write scenes, Plan transitions, Duplicate, Delete, the run's length, the transition legend and zoom |
| Tracks | Beats, Scenes, Pinned frames, References and All scenes, on one time ruler |

## Tracks

| Track | Gesture | Result |
|---|---|---|
| Scenes | Click a scene | Chooses it for the Scene tab |
| Scenes | Drag a scene's right edge | Sets its length |
| Scenes | Drag a scene | Moves it to another position |
| Scenes | Double-click a scene | Puts the cursor in its prompt |
| Scenes | Click the round button between two scenes | Opens the transition menu |
| Scenes | Drag the round button | Sets the overlap; dragged to the edge it makes a hard cut |
| Scenes | Right-click a scene | Insert, duplicate, delete, colour |
| Pinned frames | Drop a picture | Pins it at that moment; near a scene's start or end it becomes the opening or closing frame |
| Pinned frames | Drag a pinned frame along the track | Moves it; near a scene's start or end it becomes the opening or closing frame, elsewhere a keyframe |
| Pinned frames | Drag a pinned frame onto References or All scenes | Makes it a reference of that scene, or of every scene |
| References | Drop a picture, clip or sound | The scene's prompt names it as `<Picture N>`, `<Video N>` or `<Audio N>` |
| References, All scenes | Drag a reference | Moves it to another scene, or onto All scenes |
| References, All scenes | Drag a reference onto Scenes or Pinned frames | Pins it as an opening frame, closing frame or keyframe, the same as a file dropped there |
| All scenes | Drop a file | Every scene's prompt can name it |
| References, All scenes | Drop a RefMod from Media | Adds a MiniMax H3 RefMod for that scene, or for every scene; its chip shows the tags its prompt names it by |
| Media | Right-click a RefMod tile | Places it in a chosen scene, or in every scene |
| Any track | Drop a tile from Media's **Assets**, or right-click it; or place a file from **Inputs** that an asset already reads whole | Adds the part chosen to that asset's `also`, so one MiniMax H3 Asset reads it once for every place it plays; its other places stay |
| References | A chip named `<ref:...>` | A RefMod a token in the prompt loads; it moves and goes with the token |
| Any | Click an asset | Shows it full size in the monitor |
| Any | Right-click an asset | Gives it another part from the role list |
| Ruler | Click or drag | Moves the playhead |
| Beats | Hover a pip or a span | Names the section, bar, beat, drum hit, beat key or beat prompt under it |

A frame of the video being made is saved as a picture in `input/` when it is pinned. It can be
pinned once a preview or the Final video has drawn it. A RefMod is a reference only and is never
pinned.

<img src="images/h3-timeline/transition-menu.jpg" alt="The transition menu" width="900">

## Transitions

| In the window | `continuity_N` | Picture | Sound |
|---|---|---|---|
| Continue the shot | `carry` | The same shot goes on from its last frames | Carried |
| Continue, refreshed | `refresh` | The same shot, carried frames re-noised | Carried |
| Cut on the last frame | `handoff` | A new shot opening on the last frame | New |
| Cut, reference last frames | `reference (video)` | A new shot referencing the last frames | New |
| Cut, keep the cast | `reference (sample)` | A new shot referencing stills from the whole clip | New |
| Hard cut | `cut` | A new scene, nothing carried | New |
| Cut, keep the sound | `carry (audio only)` | A new scene | Carried across the cut |
| Cut, keep the sound and cast | `carry (audio) + reference (video)` | A new shot referencing the last frames | Carried across the cut |
| Continue, keep the set | `carry + reference (sample)` | The same shot goes on from its last frames, referencing stills from the scene it continues | Carried |

A scene's **Sound** setting overrides the transition's: **Carry over** runs the last scene's sound
on across any cut, **Fresh** gives a carried shot new sound. A cut trims the 5 frames the model
renders past the last whole clip; the scene line under a scene's title gives the frames on screen,
sampled and carried.

## Rows for context windows

With **MiniMax H3 Context Window Prompts**, each window takes the row playing at its centre and
renders that whole prompt over its own length. A row long enough for four windows plays its story
four times. One row per window gives every window its own beat.

| Row length | Result |
|---|---|
| One window step, `context_length` less `context_overlap` | One window plays the row once |
| Several window steps | Every window under the row plays the whole prompt again; the node's report names the row and its window count |
| Less than one window step | No window takes the row; the report names it |

At the default windows, 192 frames sharing 22, the step is 170 frames:

| Row | `continuity_N` | `duration_N` | Frames it adds |
|---|---|---|--:|
| First | any | `8.0` | 192 |
| Later | `carry` | `8.0` | 170 after the 22 carried |
| Later | `cut` | `7.29` | 170 after a 5 frame lead |

A clip of these rows is 192 frames plus 170 for every row after the first: 10 rows run 72 seconds,
14 rows 100 seconds.

`context_windows` on MiniMax H3 Conditioning sets these lengths itself. Each row snaps to the
nearest whole number of window steps, one at least, a carried row carries `context_overlap`, and
MiniMax H3 Context Window Prompts samples in the windows the node names, whatever its own
`context_length` and `context_overlap` say. The report lists each row's windows and every length
it changed. At 192 frames sharing 22:

| `duration_N` typed | First row | Later `carry` row | Later `cut` row |
|---|---|---|---|
| `5.0` | 8.00 s, 1 window | 8.00 s, 1 window | 7.29 s, 1 window |
| `10.0` | 8.00 s, 1 window | 8.00 s, 1 window | 7.29 s, 1 window |
| `12.0` | 15.08 s, 2 windows | 15.08 s, 2 windows | 14.38 s, 2 windows |
| `20.0` | 22.17 s, 3 windows | 22.17 s, 3 windows | 21.46 s, 3 windows |

A smaller `context_length` snaps rows in finer steps: at 124 sharing 22 the step is 4.25 seconds.

| A row's prompt | Holds |
|---|---|
| Action | What happens in its own 8 seconds, opening where the row before ends |
| Shots | Up to four, each at least 1.5 seconds, timed `At 00:00.000` from the start of the window |
| Style, place and cast | The same sentences, word for word, in every row of a scene |
| A scene's first shot | A wide shot of the place with the cast in full costume; with `anchor_frame` on, every later window of the scene is held to it |
| A new place, a title card, a jump in time | A row of its own set to `cut` |

| Seen | Fix |
|---|---|
| The same scene plays over and over | A row runs longer than one window. Split it into rows one window step long, one beat each |
| Light, colours or costumes change from window to window | The scene opens on a close-up. Open its first row on a wide shot of the place and cast |
| Things fade in or morph over a second or two | The row carries into a new place. Set its `continuity_N` to `cut` |
| An action plays slowly or holds still | The row's action is shorter than the row. Add the next beat, or shorten the row and the clip |
| The last window plays the end of the row before it again | The clip is not a whole number of window steps. Set the durations from the table above, or turn on `context_windows` |
| A row runs shorter or longer than typed | `context_windows` is on and snapped it to whole windows. Rewrite its timeline for the length the report gives, or set a smaller `context_length` |
| Changing `context_length` on MiniMax H3 Context Window Prompts changes nothing | `context_windows` is on, so the windows are the ones MiniMax H3 Conditioning names. Set them there |

## Scene tab

<img src="images/h3-timeline/scene-tab.jpg" alt="The Scene tab" width="900">

| Field | Sets |
|---|---|
| Prompt | The row's prompt without its `<beats>` block; **Rewrite…** opens [Rewrite](#rewrite), **Text \| Stems** switches to [Stems](#stems) |
| Beat prompts | The scene's [beat prompts](#beat-prompts): one box per line, how they play, and for `envelope` the attack, hold, release and curve |
| Length | `duration_N`; with `context_windows` on, the line under it gives the snapped length and its windows, and dragging a scene's end moves it a window at a time |
| Transition in | `continuity_N` |
| Sound | `sound_N`: As the transition, Carry over, Fresh |
| Carried frames, Sound carried, Referenced frames | `overlap_N`, named for what the transition reads |
| Hold | `strength_N` |
| Model | `model_N`; the line under it and the scene's subtitle name the model the scene samples on |
| More options | Continues from `source_N`, Shared text `header_footer_N`, Seed `seed_N` |
| In this scene | Every asset placed on the scene, with its role and scene |

## Stems

The **Text | Stems** switch on the Scene tab's Prompt, and on the Header and Footer in Video settings,
shows that prompt as the Conditioning Stem Builder, as on the Conditioning Stem Builder node. A
scene's `<beats>` block is kept apart, as in Text. Each field keeps its choice.

| Part | Does |
|---|---|
| Stems, Templates, Files | The stem library by folder, whole prompts kept by name, and the files a block takes as its references |
| Blocks | Typed text, stems, blends and saved blocks in prompt order; drag to reorder, drop a stem on another stem's edge to blend the two |
| Emphasis | A stem's preset, strength, boost and curve, named or drawn, with sharp and taper under **More** |

A saved block's reference files are encoded with it at the size `ref_image_size` gives, 768 for
`match`. A stem placed at a weight, a boost or on a curve needs a model wired into `model_fl2va` or
`model_ref2va`. Tags and their values: [`CONDITIONING_STEMS.md`](CONDITIONING_STEMS.md).

## RAMP and Guide

Under a reference's card in the Scene tab, **RAMP** sets how strongly the video follows that reference. Under a
pinned frame's card, **Guide** sets how strongly the video is held to that frame. Both use H3 RAMP's settings and
need no H3 Apply RAMP node; they are kept on the MiniMax H3 Asset, `ramp` for its references and `guide` for its
pinned frames.

| Setting | Does |
|---|---|
| Strength | 0 = absent, 1 = unchanged, 2 = counted twice, up to 16 |
| Late strength | Strength on the last sampling step, moving in a line from Strength |
| Binding | How much the prompt's words attend to it, relative to Strength |
| From, To | The share of the clip the strength applies over |
| Outside | Strength outside From and To, and outside the mask |
| Body | `both`, `latent` or `vision`: which copy of a reference is scaled |
| Mask | Where in the frame the strength applies, white or opaque = inside |
| Soft | On a pinned frame: Strength 1, Late strength 0.25, so the frame sets the layout and the motion runs through it |

A picture or clip becomes a mask from **Apply RAMP Mask** when dropped on a reference or pinned frame's chip, or
from **RAMP mask on** in an Inputs file's menu. Scale, Full at and Sparse steps in Video settings apply to every
scene's settings.

## Video settings tab

<img src="images/h3-timeline/video-settings.jpg" alt="The Video settings tab" width="900">

| Field | Sets |
|---|---|
| Mode | `mode` |
| Aspect ratio, Megapixels, Width, Height | The canvas; the line under Megapixels gives the size in pixels |
| Context windows, Window length, Window overlap | `context_windows`, `context_length`, `context_overlap`; the line under Context windows gives the step rows snap in |
| Ending | `loop` |
| Header, Footer | `prompt_header`, `prompt_footer` |
| Wired into the node | Which inputs are connected |

## LLM settings tab

<img src="images/h3-timeline/llm-settings.jpg" alt="The LLM settings tab" width="900">

The tab's settings are saved with the workflow.

| Field | Sets |
|---|---|
| Model | The loader wired into `vlm_clip`, as Load CLIP with `qwen3vl_8b_fp8_scaled.safetensors` |
| System prompt | The rules every scene, header, footer and rewrite is written under; **Reset to default** restores the nodes' own |
| Temperature, Top P, Top K, Min P, Repetition penalty | How the model draws its words |
| Thinking | Lets a reasoning model think before each answer |
| Fast decode | Off decodes as core Generate Text |
| Transitions | **Planned** reads the written scenes back and picks each transition; **All cuts** cuts between every scene |
| Seed | **New each time**, or **Fixed** with a value |

Each writing job is a queued prompt of its own holding the model loader and one of **MiniMax H3
Scene Writer**, **MiniMax H3 Prompt Rewrite** or **MiniMax H3 Plan Transitions**, so it waits
behind any run already queued.

## Write scenes

<img src="images/h3-timeline/write-scenes.jpg" alt="Write scenes" width="900">

**Write scenes…** on the timeline bar opens the dialog; with no scene yet, the Scene tab shows it
in place. The model reads each reference picture in the asset chain, outlines the video, writes the
header, footer and every scene, and plans the transitions.

| Field | Sets |
|---|---|
| Describe the video | Who is in it, where it goes, what happens, who speaks which language |
| Scenes | How many, `1` to `24` |
| Each about | Seconds per scene, at most `12` |
| Transitions | Planned or All cuts |
| Look | The style, finishing "The target video is ..." |

**Apply** replaces every scene, the header, the footer and the reference pictures; pinned frames
stay, and Ctrl+Z restores the previous video.

## Rewrite

<img src="images/h3-timeline/rewrite.jpg" alt="Rewrite" width="900">

**Rewrite…** above the chosen scene's prompt rewrites it under the system prompt, keeping its
tags and dialogue unless the directions change them. An empty scene shows **Write…** and is
written from the directions. **Use it** replaces the prompt, as one undo.

## Plan transitions

<img src="images/h3-timeline/plan-transitions.jpg" alt="Plan transitions" width="900">

**Plan transitions** reads the scenes as they stand and picks each transition, with a reason for
each. **Apply** sets every row's transition and overlap. A scene with reference pictures of its own
is never given a cast transition.

## Monitor

<img src="images/h3-timeline/final.jpg" alt="Final" width="900">

| Control | Does |
|---|---|
| Preview | Each segment as it samples, from a `taeh3` decoder in `ComfyUI/models/vae_approx` ([`MODELS.md`](MODELS.md#minimax-h3)); the last step stays |
| Final | The video the run saved, with its sound, on the same playhead |
| Play, previous scene, next scene | Space, Home, End |
| Ready, N to fix, N to check | Lists what needs fixing before a run, then what runs as it stands and is worth checking, such as `ref2va` with nothing to reference |
| Stop, Run | Stops the sampling run; queues the graph |
| Reference frame | Makes the frame under the playhead a picture reference |

| State | Means |
|---|---|
| Sampling · step | The segment is sampling now |
| Stopped | The run stopped part way through the segment |
| Changed | The scene was edited after its preview or the Final video was made |
| Different length | The saved video is not the length the timeline adds up to |

### Reference frame

<img src="images/h3-timeline/reference-frame.jpg" alt="Reference frame" width="900">

Once a preview or Final holds the frame, Reference frame saves it as a picture in `ComfyUI/input`,
from Final where it holds the frame and the preview otherwise, and adds a MiniMax H3 Asset holding
it. The picture is listed under Media and its reference can be dragged to any scene. Before then,
the asset reads the frame from the video as it is made, and reaches the scenes after it only.

| Entry | Once the frame is drawn | Before then |
|---|---|---|
| Scene N | The saved picture, in scene N | The frame from the video, in scene N; later scenes only |
| Every scene, Every later scene | The saved picture, in every scene | The frame from the video, in every scene after it |
| A new scene at the end | A scene after the last, referencing the saved picture | A scene after the last, referencing the frame from the video |

<img src="images/h3-timeline/references.jpg" alt="References on the tracks" width="900">

## Keys

| Key | Does |
|---|---|
| N | Adds a scene |
| D | Duplicates the chosen scene |
| Delete | Removes the chosen scene or asset |
| ← → | Chooses the scene before or after |
| Space | Plays from the playhead |
| Home, End | The start of this scene or the one before, the start of the next |
| V | Switches Preview and Final |
| + − F | Zoom in, zoom out, fit |
| Esc | Closes the full-size asset, the Write dialog, then the window |
| Ctrl+Z | Undoes the last gesture |

## Settings

| Setting | Under | Does |
|---|---|---|
| Show the Open Prompt Timeline button | WAS Node Suite, MiniMax H3, Prompt Timeline | Draws the button on MiniMax H3 Conditioning |

## Troubleshooting

| Seen | Fix |
|---|---|
| Idle Preview through a whole run | Put a `taeh3` decoder in `ComfyUI/models/vae_approx`, leave `live_preview` on H3 Extend Window, and feed the guider's model from H3 Extend Window's `model` output |
| Preview reads `No Model Through H3 Extend Window` | Wire the model into `model_fl2va` or `model_ref2va` on MiniMax H3 Conditioning, and the guider's model from H3 Extend Window's `model` output |
| Preview reads `No MiniMax H3 Preview VAE` | No `taeh3` file is in a `vae_approx` folder ComfyUI reads. Hover **Unavailable** for the folders searched |
| Preview reads `Invalid MiniMax H3 Preview VAE` | The file is not the video decoder listed in [`MODELS.md`](MODELS.md#minimax-h3). Replace it; the next run reads it |
| Preview reads `MiniMax H3 Preview Failed` | Decoding a step raised. Hover **Unavailable** for the error; sampling goes on without previews |
| Write scenes asks for a language model | Wire Load CLIP with a language model into `vlm_clip` on MiniMax H3 Conditioning |
| Queued behind the runs ahead of it | The job starts when the runs ahead of it finish |
| Reference frame entries for this scene and earlier ones are greyed | Run the graph; once a preview or the Final video holds the frame, every scene takes it |
| A frame reference dragged to an earlier scene springs back | A frame read from the video reaches later scenes only; run the graph and use Reference frame again to save it as a picture |
| A saved frame still shows the old render after a new run | The saved picture keeps the frame it was saved from; use Reference frame again on the new Final |
| Final shows Different length | The saved video came from a run before the scenes changed length; run again |
| The window opens on an empty Scene tab | The node has no prompt yet; write one or use Write scenes |
| An asset is missing from the timeline | Its MiniMax H3 Asset node is bypassed or muted, and the run leaves it out. A muted one also cuts off every asset chained before it; bypass it (Ctrl+B) to leave out only that one |
| A name stays as text in the prompt | The name is spelled or capitalised differently from its tag, or sits inside a spoken line or quotes; the report's `names` lists what was matched |
| The run stops: no RefMod is called `alice` | Save it with MiniMax H3 Save RefMod, or put the file in `models/refmods`; the message lists the RefMods found |
| The run stops: 2 RefMods answer to that name | Write the folder as well, as `<ref:cast/alice>` |
| The run stops: a token asks for a part the RefMod lacks | Ask for a part the message names, or leave `=...` off to load everything |
| The run stops: a RefMod at two strengths | Give every token naming it in that scene one strength |
| A RefMod saved during this session is missing from MiniMax H3 RefMod's menu | Press R to refresh node definitions; **Refresh** under RefMods in Media reads the folder again |
| A RefMod chip reads `numbered after a run` | Its name or a RefMod Stack is wired into the node; after one run the chip shows its tags |
| MiniMax H3 Save RefMod refuses its name | A file of that name was written by something else and is left as it is; type another name |
| A RefMod tile shows no picture | The RefMod stores no picture; place a `.png` of the same name beside it |
| The report says no beat key falls inside a scene | Its beat prompts do not play there; pick keys on Beat Keys that land inside the scene, or move the scene |
| The run stops: beat prompts and no H3 model | Wire the H3 model into `model_fl2va` or `model_ref2va` on MiniMax H3 Conditioning |
| The run stops: beat prompts with `context_windows` | Turn `context_windows` off, or put MiniMax H3 Prompt Relay on the model instead |
| The run stops: Prompt Relay cannot share a model with H3 Apply RAMP | Take H3 Apply RAMP off the model of the scenes carrying beat prompts |
