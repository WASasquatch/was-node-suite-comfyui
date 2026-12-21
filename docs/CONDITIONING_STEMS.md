# Conditioning stems

The stem library, the tags that place a stem in a prompt, the builder window and its templates,
and the ready-made library.

<img src="images/conditioning-stem-builder-window.jpg" alt="The builder window: the stem library by family and folder, and the prompt as coloured blocks" width="800">

## Where it is

| Install | Stems | Templates |
|---|---|---|
| Windows portable | `ComfyUI_windows_portable\ComfyUI\models\conditioning_stems` | `ComfyUI_windows_portable\ComfyUI\user\default\was-node-suite\stem_templates` |
| Any other install | `ComfyUI/models/conditioning_stems` | `ComfyUI/user/default/was-node-suite/stem_templates` |

A folder that `extra_model_paths.yaml` lists under the key `conditioning_stems` is read too.
Stems saved in `ComfyUI/user/was-node-suite/stems` are still read, and a stem of the same name in
`models` is used first. Save Conditioning Stem and `<save:>` write to the first `models` folder.

Folders inside the library, six levels deep, are part of a stem's name:
`conditioning_stems/minimax-h3-video/looks/cinema/Film noir 1940s.safetensors` is
`minimax-h3-video/looks/cinema/Film noir 1940s`. A file or folder whose name starts with `.` is not
listed.

## Family folders

A stem works only with the text encoder it was saved from. Each model family keeps its stems under
a folder of its own.

| Folder | Text encoder | Used with |
|---|---|---|
| `minimax-h3-video` | `qwen3vl_32b_minimax_h3` | MiniMax H3 video |
| `moss-image` | `qwen3.5_9b` | MOSS-Image |

## Kinds

A stem's kind comes from the first folder in its name that names one, in the singular or the
plural, at any depth. The kind sets the block's colour in the builder.

| Folder | Kind |
|---|---|
| `subjects` | subject |
| `scenes` | scene |
| `looks` | look |
| `motion` | motion |
| `sound` | sound |
| `music` | music |
| anything else | other |

## Tags in a prompt

Tags are read in a MiniMax H3 prompt on **MiniMax H3 Conditioning**, **MiniMax H3 Prompt**,
**H3 Extend Window**, **MiniMax H3 Context Window Prompts** and the **Prompt Timeline**, and on
**Conditioning Stem Builder** for any text encoder. Text between tags is encoded on the run; a stem
is never encoded again.

| Tag | Places |
|---|---|
| `<stem:minimax-h3-video/sound/Rainy city night>` | The stem, as saved |
| `<stem:minimax-h3-video/music/Noir jazz:2>` | The stem at a weight from 0 to 32. In a MiniMax H3 prompt the weight is applied in the model's attention: 2 = counted as if written twice, 0.5 = half, 0 = ignored. Other text encoders fade the stem toward its mean token, at most 1 |
| `<stem:minimax-h3-video/motion/High speed:8:2>` | The stem at weight 8 and boost 2, from 1 to 4. In a MiniMax H3 prompt the boost pushes the attention past the stem's own effect: 2 = twice as far from the prompt without the stem. Other text encoders ignore it, and the report says so |
| `<stem:minimax-h3-video/motion/High speed:8:2:rise>` | The stem fading in and out over the clip along a curve, from left out (0) to its full weight and boost (1). `rise` and `fall` ramp across the clip, `early` holds the first half, `late` the second, `bell` peaks in the middle, `constant` is the default, and `keys` follows the beat keys or beat curve wired into `keys`. On MiniMax H3 Conditioning a curve runs over each segment. Each distinct curve in a prompt adds one model pass per step |
| `<stem:minimax-h3-video/motion/High speed:32:2:sharp=2:taper=0.7>` | Named fields after the others. `sharp`, 1 to 4, hands more of the stem's attention to its best matching words, keeping its total share: 1 = even. `taper`, 0 to 1, eases weight and boost back toward 1 over the sampling steps: 1 = back to 1 by the last step, 0 = held |
| `<stem:minimax-h3-video/motion/High speed:32:2:rise:to=0.5>` | `from` and `to`, 0 to 1, run a built-in curve between two shares of the clip, holding its first level before and its last after: `rise:to=0.5` is full by the middle. A `keys` curve and drawn points take neither |
| `<stem:minimax-h3-video/motion/High speed:8:2:points=0/0,0.4/1,1/0.3>` | A drawn curve in place of a named one: 2 to 16 `position/level` pairs, both 0 to 1, positions rising. The level runs straight between points and holds before the first and after the last. The builder window draws it |
| `<save:minimax-h3-video/motion/High speed:8>text</save>` | Saved text placed at a weight, with a boost and a curve after further colons, as above |
| `<blend:minimax-h3-video/music/Solo piano\|minimax-h3-video/music/String quartet:0.3>` | Two stems mixed: 0 = the first, 1 = the second, 0.5 when left out |
| `<save:minimax-h3-video/scenes/My harbour>text</save>` | The text, encoded once and kept as a stem under that name. It is encoded again only when the text changes |
| `<save:minimax-h3-video/subjects/Ann\|ann.png [input]>text</save>` | The same, with reference files after the name. A subject saved this way carries its pictures |

A prompt holds up to 64 blocks.

## A stem file

| | |
|---|---|
| Extension | `.safetensors` |
| Largest file | 2 GB |
| Stems listed | 2000 at most |
| Tensors | `cond`, the encoded section `[1, tokens, width]`; `tags`, one per token; `ref.N.latent` and `ref.N.audio_latent` for each reference; `thumbnail`, a picture up to 256 pixels on its longest edge |
| Metadata | `was_stem` = `1`, `name`, `kind`, `description`, `tokens`, `width`, `references`, `refs`; `digest` and `text` when saved from text |

A `.safetensors` file without `was_stem` is not listed. A stem carries its prompt text only when
its author kept it.

## The builder window

**Open builder** on Conditioning Stem Builder opens the window. Its column has three tabs, and the
prompt stands beside them as blocks in its kind's colour.

| Tab | Lists |
|---|---|
| **Stems** | The library by family, then by folder. Folders open collapsed, and the ones opened stay open |
| **Templates** | Whole prompts kept by name |
| **Files** | Pictures, clips and sounds that can be dropped on a block of text as its references |

| To | Do |
|---|---|
| Place a stem | Drag it into the prompt, where it lands at the nearest gap, or double-click it to add it at the end |
| Blend two stems | Drop a stem on the left or right edge of a stem block |
| Move a block | Drag it by its grip |
| Keep typed text as a stem | Type a `folder/name` on the text block; it is saved on the next run |
| Set a strength | The number on a stem block, 0 to 1 |
| Undo a blend | **Split** on the blend block |

## Templates

A template is a whole prompt kept under a name: every stem, strength, blend and typed block, in
order. It is a `.txt` file holding the prompt's text, in folders of any depth below the templates
folder.

<img src="images/conditioning-stem-templates.jpg" alt="The Templates tab with two templates, each showing its blocks as a strip of colours" width="800">

| To | Do |
|---|---|
| Save one | Type a `folder/name` above the list and press **Save**. A name in use asks for a second press |
| Load one in place of the prompt | **Load**, or double-click the template. A prompt with blocks asks for a second press |
| Add one after the prompt | **Add** |
| Put one at a place in the prompt | Drag it into the prompt |
| Replace the prompt by dragging | Drop it on the strip that appears over the prompt while a template is dragged |
| Delete one | **✕**, pressed twice |

## The ready-made library

[huggingface.co/WAS/conditioning-stems](https://huggingface.co/WAS/conditioning-stems) holds 388
stems laid out as the `models` folder: its `conditioning_stems` folder goes into `ComfyUI/models/`,
whole or one folder at a time.

| Folder | Stems |
|---|--:|
| `minimax-h3-video/looks/animation` | 24 |
| `minimax-h3-video/looks/art` | 30 |
| `minimax-h3-video/looks/cinema` | 40 |
| `minimax-h3-video/looks/colour` | 12 |
| `minimax-h3-video/looks/lighting` | 25 |
| `minimax-h3-video/motion/acting` | 15 |
| `minimax-h3-video/motion/camera` | 25 |
| `minimax-h3-video/motion/physics` | 20 |
| `minimax-h3-video/music` | 60 |
| `minimax-h3-video/scenes` | 60 |
| `minimax-h3-video/sound/ambience` | 40 |
| `minimax-h3-video/sound/style` | 15 |
| `minimax-h3-video/subjects` | 12, each with its reference picture |
| `moss-image` | 10 |

A place in `scenes` names its layout, objects and what moves, with no colour, light or surface
wear. Colour, light and medium come from the looks beside it.

<img src="images/conditioning-stem-looks.jpg" alt="One harbour shot under six look stems" width="800">

| Folder | Licence |
|---|---|
| `minimax-h3-video` | MiniMax H3 Community License, as the encoder that made them |
| `moss-image` | Apache-2.0, as Qwen3.5 9B |

## Troubleshooting

| Trouble | Cause |
|---|---|
| A stem is not in the menu or the window | It is outside the library folders, or was not saved by Save Conditioning Stem. Press the refresh button; a stem just added or removed can need a second press |
| The video ignores a stem | It was saved from another text encoder, or under another family's folder |
| A look stem does not show | Typed text beside it names colours, light or surface wear, which outweigh the look. Describe the place by its layout and objects only |
| `<save:>` encodes every run | The text inside it changed, or the stem it names was deleted |
| A template loads with a missing stem | The stem was renamed or moved after the template was saved. Fix the name on the block, or save the template again |
| A strength above 1 does nothing more | Strength stops at 1 |
