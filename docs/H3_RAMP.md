# A strength for each MiniMax H3 reference

MiniMax H3 treats every reference picture, video and sound alike. **H3 RAMP Reference** and
**H3 Apply RAMP** give each one its own strength, the way a LoRA has a strength: turn a reference
down, leave it out, make it win over the scene, or limit it to part of the clip or part of the
frame. The prompt and the references stay as they are. Only how much attention each reference gets
changes.

Graphs:

| Graph | What it shows |
|---|---|
| [`minimax-h3-ramp.json`](workflows/minimax-h3-ramp.json) | Two picture references, the kaiju in Picture 2 turned down to `0.5` |
| [`minimax-h3-ramp-mask.json`](workflows/minimax-h3-ramp-mask.json) | The kaiju kept off the left half of the frame, so the boy holds the left and the kaiju takes the right |

Every input, output and tooltip of the nodes is in [`NODES.md`](../NODES.md) under **WAS Suite/Sampling**.

<img src="images/ramp/kaiju.jpg" alt="Three rows of four frames from one prompt and seed, each opening on a boy hero on a night rooftop. Top: both references at 1, the black kaiju towers over a small boy in the middle of the frame. Middle: the kaiju at 0.5 becomes a white robot with a red glow, the boy on the left. Bottom: the kaiju kept off the left half, the boy on the left and the black kaiju roaring on the right" width="1000">

Top to bottom: both references at `1` (the same as no RAMP), Picture 2 at `0.5`, and Picture 2 at
`0` on the left half of the frame and `1` on the right.

## In four steps

1. Name every reference in the prompt by its tag, as usual: `<Picture 1>`, `<Picture 2>`,
   `<Video 1>`, `<Audio 1>`.
2. Add one **H3 RAMP Reference** for each reference to change. Set `reference` and `index` to its
   tag: `Picture` and `2` for `<Picture 2>`. References with no node stay at `1`.
3. Chain the nodes through `ramp`, and wire the last one into **H3 Apply RAMP**. Put H3 Apply RAMP
   between the model (after any LoRA) and the guider or sampler.
4. Wire the positive conditioning into H3 Apply RAMP's `conditioning`. The node then lists what
   each tag found before sampling starts, which shows a wrong tag before the render.

## Strength

| `strength` | What happens |
|---|---|
| `0` | The reference is left out. H3 makes up something else in its place |
| `0.25` to `0.75` | Part of it: the outfit and colours come in first, then the hair, then the skin and fine detail |
| `1` | Unchanged. Every reference at `1` gives exactly the video H3 gives without the nodes |
| `1.5` to `2` | Stronger. The reference keeps its own look against the prompt's scene |
| `3` to `8` | The reference takes over: its line weight, shading, palette and clothing fill the frame |
| Past `16` | Motion starts to break |

A reference H3 recognises as a known character keeps that character's usual face at every strength.

## H3 RAMP Reference

| Input | What it does |
|---|---|
| `reference`, `index` | Which reference, by its tag in the prompt |
| `strength` | How much the video and sound follow it, from the table above |
| `late_strength` | The strength on the last step. Strength moves in a straight line from `strength` to this over sampling. Equal to `strength` keeps it constant |
| `binding` | How much the prompt's own words follow the reference, as a multiple of `strength`. `1` follows strength, `0` cuts the words' link to it |
| `body` | H3 holds two copies of each reference: the encoded picture (`latent`) and what the text encoder saw (`vision`). `both` scales both, and is the setting to use |
| `clip_start`, `clip_end` | The part of the clip where `strength` applies, from `0` (first frame) to `1` (last frame) |
| `outside_strength` | The strength outside that part of the clip and outside the mask |
| `mask` | Where in the generated frame `strength` applies. White is inside. A batch of masks spreads over the clip. Unwired covers the whole frame |
| `ramp` | The chain so far, from the previous H3 RAMP Reference |

## H3 Apply RAMP

| Input | What it does |
|---|---|
| `branches` | `both` changes the positive and the negative prompt; `positive` leaves the negative prompt's references at `1` |
| `scale` | `share` fades a reference smoothly as strength goes down. `multiplier` acts like repeating its tokens: the reference stays nearly whole down to about `0.1`, then drops out |
| `full_at` | Where a fade below `1` ends. `0.25` suits characters and pictures, `1.0` suits video references |
| `conditioning` | Optional. The positive prompt, for the list of what each tag found |
| `sparse` | Under sparse attention on clips of 12,288 tokens or more. `accurate` carries the strengths as extra head dimensions. `fast` carries them as one key bias: a quarter quicker, strength lands about 20% high. With `scale` at `share` and a reference below `1`, both read each reference's share and correct by it |

The `report` output and the panel on the node give that list: each reference with its strength,
and any tag that matches no reference.

## Recipes

| To | Set |
|---|---|
| Turn a reference down | `strength` `0.5` |
| Leave a reference out | `strength` `0` |
| Make a reference stand out | `strength` `1.5` to `2` |
| Copy a reference's layout and pose, then free its detail | `strength` `1`, `late_strength` `0.2` |
| Use a reference for part of the clip only | `clip_start` and `clip_end` around that part, `outside_strength` `0` |
| Keep a reference out of one side of the frame | A mask white on that side, `strength` `0`, `outside_strength` `1` |
| Keep a reference to one area of the frame | A mask white on that area, `strength` `1`, `outside_strength` `0` |
| Fade a video reference as smoothly as a picture | H3 Apply RAMP `full_at` `1.0` |

The mask covers the video being generated, not the reference picture. A mask made with **Solid
Mask** and **Mask Composite**, at the video's width and height, is enough for a half or a strip.

## H3 RAMP Experiment

**H3 RAMP Experiment** sits in the chain after an H3 RAMP Reference and changes one tagged
reference with settings still being tested. At its defaults it changes nothing, and H3 RAMP
Reference and H3 Apply RAMP behave the same with or without it.

| Input | What it does |
|---|---|
| `full_at` | This reference's own `full_at`, so a picture and a video on one model can fade differently. `0` uses H3 Apply RAMP's |
| `ramp_start`, `ramp_end` | Hold `strength` until `ramp_start`, then move to `late_strength` by `ramp_end`. Both at `0.5` switch halfway |
| `sound_strength` | How much the generated sound follows the reference, as a multiple of its strength. The picture changes too, as H3 makes both together |
| `mask_feather` | Softens the mask's edges, in steps of 32 pixels |
| `window_feather` | Fades `clip_start` and `clip_end` in and out instead of switching |
| `reference_mask` | Which part of the reference picture the setting reaches, drawn over the picture as loaded. The rest of the picture stays at `1`. `Picture` references only |

The two masks answer different questions: `mask` on H3 RAMP Reference picks where in the generated
video the strength applies, and `reference_mask` picks which part of the reference picture it
applies to. A head mask from **CLIPSeg Masking** (`head`), through **Threshold Mask** and **Grow
Mask**, is enough for a face swap:

| Reference | Setting |
|---|---|
| The outfit picture | `strength` `0`, `reference_mask` its head mask |
| The face picture | `strength` `0`, `reference_mask` its head mask through **Invert Mask** |

The prompt names both: the person with the face and hair of `<Picture 2>`, wearing the jacket of
`<Picture 1>`.

## Works with

| Node | Result |
|---|---|
| H3 Reference Token Prune | Works. The strengths hold on the steps that reuse the pruned references |
| MiniMax H3 Context Windows, the tiled samplers | Works. `clip_start`, `clip_end` and the mask apply to the whole clip, not to each window or tile |
| H3 Low VRAM | Works |
| H3 Sparse Attention, H3 Stripe Attention, core Block Sparse Attention | Works. Steps where a reference is not at `1` run Spark-Attn through comfy-kitchen with the text and every reference read exactly, on clips of 12,288 tokens or more, and RAMP's exact attention on shorter ones or without comfy-kitchen's Spark-Attn. Steps at `1` keep the node's own attention |
| LiteCa Feature Cache | Works, before or after H3 Apply RAMP |
| H3 Scene Attention, H3 World | Stops with an error naming the node. Each one's attention is its feature, which RAMP's would replace |

## Troubleshooting

| What you see | Fix |
|---|---|
| Nothing changes | The tag does not match a reference. Wire `conditioning` into H3 Apply RAMP and read its list |
| An error naming H3 Scene Attention or H3 World | Bypass that node, or take H3 Apply RAMP out |
| A step stalls at full GPU use on Windows | Start ComfyUI with `--vram-headroom 1` |
| The reference still shows at `strength` `0` | Set `body` back to `both`. Either copy alone still carries the reference |
| The mask acts on the wrong area | The mask covers the generated video. Make it at the video's width and height, white where `strength` applies |
| A reference the prompt never names plays no part | Name it in the prompt by its tag |
| A workflow made with the standalone RAMP pack | It opens on these nodes with every setting kept when that pack is not installed |
