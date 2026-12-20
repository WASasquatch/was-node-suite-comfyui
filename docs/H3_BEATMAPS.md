# Beat maps for MiniMax H3

A MiniMax H3 video keyed to a song in three steps: **map** the song, **pick** the moments, then
**drive** something on them. Every node reads the same beat map: one song can drive the light, the
poses, the look and the action of one clip.

| Graph | What it shows |
|---|---|
| [`was-beat-map.json`](workflows/was-beat-map.json) | A whole song mapped for its sections and drop, then one clip of it: its bars, kicks, a swelling kick curve, rings and a punch track. No video model; it runs in seconds |
| [`was-beat-music-video.json`](workflows/was-beat-music-video.json) | One take whose light changes on every bar, with three poses landing on bars 2, 4 and 6 |
| [`was-beat-prompts.json`](workflows/was-beat-prompts.json) | Lamps that flash a new colour on each bar, hold, then fade back |
| [`was-h3-dials.json`](workflows/was-h3-dials.json) | A psychedelic look struck on every bar, motion that follows the bass, and a neon dial that follows Beat Masks rings |
| [`was-beat-audio-guide.json`](workflows/was-beat-audio-guide.json) | A boxer whose punches land on the kick drum |

Every input and output is in [`NODES.md`](../NODES.md) under **WAS Suite/Animation**, **WAS
Suite/Sampling** and **WAS Suite/Latent/Video**.

<img src="images/beatmaps/planning-graph.jpg" alt="The was-beat-map graph on the canvas. Top row: Load Audio, Audio Beat Map over a whole five minute song, and its report. Bottom row: Audio Beat Map over a 14 second clip, two Beat Keys for bars and kicks, two Beat Curves for a drawn rise and the kicks it swells, Beat Masks drawing rings, and Beat Guide Audio" width="1000">

## The words

| Word | Means |
|---|---|
| Beat | One foot tap |
| Bar | One count of 1-2-3-4. The bar line, or downbeat, is the 1 |
| Kick | The deep boom drum |
| Snare | The sharp crack drum, mostly on 2 and 4 |
| Hi-hat | The ticking cymbal |
| Section | One part of the song: a verse, a chorus. The same letter is the same part again |
| Build | The rise before a drop |
| Drop | The big hit after a build |
| Key | One moment picked to land on, as a frame of the clip |
| Envelope | How a key rises and fades: `attack` up, `hold` at full, `release` down |
| Curve | A slider from 0 to 1 that moves with the song, one value per frame |
| Mask | Where in the frame: one black and white picture per frame |

## 1. Map the song

**Audio Beat Map** listens to the song and marks where everything lands.

<img src="images/beatmaps/map-song.jpg" alt="Audio Beat Map's strip for a whole song: loudness in blue, red bar lines every 2.8 seconds, sections lettered A to O along the top and the last one marked drop, with kick, snare, hi-hat and notes lanes underneath" width="1000">

The whole song: sections `A` to `O` along the top, the drop at 285.8 s.

<img src="images/beatmaps/map-clip.jpg" alt="Audio Beat Map's strip for 14 seconds of the same song: five red bar lines, white beat ticks, loudness jumping up at the fourth bar line, and single hits in the drum lanes" width="1000">

One 14 second clip of it, `start` `276`, `length` `14`: five bar lines, the drop on the fourth.

| On the strip | Is |
|---|---|
| Letters along the top | Sections, the drop marked `drop` |
| Blue bars | Loudness, frame by frame |
| Red lines | Bar lines |
| White ticks under the loudness | Beats |
| `kick`, `snare`, `hi-hat`, `notes` rows | Each hit in its own lane |

| Setting | For MiniMax H3 |
|---|---|
| `fps` | `24` |
| `start`, `length` | The stretch of song the clip covers, in seconds. `0` and `0` map the whole song |
| `tracker` | `beat this`. `spectral flux` needs no download and guesses the bar lines from the bass |
| `octave` | `one tempo`, which brings stretches heard at half or double speed back to the song's tempo |
| `sensitivity` | `2` finds quieter hits, `0.5` only the hardest |

- Sections, builds and drops come from the stretch mapped. A short clip maps as one section with
  no drop: map the whole song once to find them, then set `start` to the moment wanted.
- `brief` is the song as text for a language model: tempo, bar starts, sections and the hardest
  hits, in seconds.

## 2. Pick the moments

**Beat Keys** picks the moments the video lands on. Each green pin is a key, and the green line is
its envelope.

<img src="images/beatmaps/keys-kick.jpg" alt="Beat Keys' strip over the clip's beat map: 18 green pins on the kicks, each with a green line that jumps to the top and falls back over a quarter second" width="1000">

`source` `kick`, `release` `0.25`: 18 keys, each falling over a quarter second.

| To land on | Set |
|---|---|
| Every bar | `source` `downbeats` |
| Every beat | `source` `beats` |
| Every kick, snare or hi-hat | `source` `kick`, `snare` or `hi-hat` |
| Beats 1 and 3 | `source` `1/2 beats`, `pattern` `x...x...` |
| Every other bar | `source` `downbeats`, `every` `2` |
| Only the loud part, or only the drop | `only_in` `loud` or `drop` |
| The 16 hardest hits | `most` `16` |
| At most two a second | `min_gap` `0.5` |
| Motion that peaks on the beat | `shift_frames` `-3` |
| A pulse rather than a blip | `hold` and `release` in seconds, shaped by `curve` |

- Two Beat Keys chained through `keys` join their keys: bars and kicks together.
- `frames` lists the frame of the clip each key falls on.

## 3. A slider that moves with the song

**Beat Curve** turns the song into one strength per frame, 0 to 1. Anything that takes beat keys
takes a curve.

<img src="images/beatmaps/curve-kick-rise.jpg" alt="Beat Curve's strip: an orange curve of kick spikes that start small and grow taller toward the drop at 9.8 seconds, then hit full height after it" width="800">

`source` `kick`, `release` `0.3`, multiplied through `modulate` by a drawn rise: the kicks swell
into the drop.

| `source` | Follows |
|---|---|
| `loudness` | How loud the song is |
| `kick`, `snare`, `hi-hat`, `notes` | Each hit, as a spike |
| `low`, `mid`, `high` | Bass, middle and treble |
| `beat`, `downbeat` | A pulse on every beat or every bar |
| `builds` | 0 to 1 across each build into its drop |
| `drops` | 1 across each drop |
| `drawn` | The curve drawn on the node |

| To make it | Set |
|---|---|
| Push harder, or the other way | `gain` `2`, or `-1` |
| Skip the quiet hits | `threshold` `0.4` |
| Rise and fall softly | `attack` `0.05`, `release` `0.3` |
| Give 0 where the song is loud | `invert` on |
| Swell with another curve | That curve into `modulate` |

## 4. Where in the frame

**Beat Masks** draws a mask for every frame that pulses with the song: noise, cells, rings, a
spiral, a tunnel, a lattice, stripes or a kaleidoscope.

<img src="images/beatmaps/masks-rings.jpg" alt="Beat Masks' strip: ten ring masks along the top, black between kicks and growing white toward the drop, over a green drive line and a blue line of how full each mask is" width="1000">

`pattern` `rings`, `react` `spread`, driven by the swelling kick curve above: the rings grow on
each kick until the frame is white.

| `react` | What a hit does |
|---|---|
| `strength` | The shapes light up |
| `spread` | The shapes grow until the frame fills |
| `zoom` | The shapes swell in size |

| Wired into | The mask decides |
|---|---|
| **H3 Apply Dial**, `mask` | Where the dial acts |
| **MiniMax H3 Mask Mix Guider**, `mask` | Where an effect prompt takes over from the scene |
| **MiniMax H3 Beat Guide Frames**, `mask` | Where each guide picture holds, read at the guide's frame |
| **MiniMax H3 Prompt Relay**, `mask` | Where the prompts switch |

- Big white shapes show. Thin rings, small spots and grey values are pulled back to the scene.
- A white frame in Mask Mix Guider gives the effect prompt in full.
- `width` and `height` follow the clip's shape: `512` by `288` for 16:9.

## 5. Make H3 move on them

| Driver | What lands on the beat | Graph |
|---|---|---|
| **H3 Soundtrack** and the prompt | Light and pulses H3 makes when it hears the song | Any H3 graph with the song laid under it |
| **MiniMax H3 Prompt Relay** | A new prompt on each key, in one take | [`was-beat-music-video.json`](workflows/was-beat-music-video.json) |
| Beat prompts in **MiniMax H3 Conditioning** | A line struck on each key, held, then released | [`was-beat-prompts.json`](workflows/was-beat-prompts.json) |
| **MiniMax H3 Beat Guide Frames** | A picture hit on each key | [`was-beat-music-video.json`](workflows/was-beat-music-video.json) |
| **H3 Apply Dial** | A look or a motion turned up on each key or with a curve | [`was-h3-dials.json`](workflows/was-h3-dials.json) |
| **Beat Guide Audio** and **H3 Audio Guide** | The action itself: a punch, a stomp, a landing on the drum | [`was-beat-audio-guide.json`](workflows/was-beat-audio-guide.json) |

### H3 hears the song

**H3 Soundtrack** lays the song under the clip, and H3 makes the picture and the sound together. A
prompt line such as `The cells swell and flare on every beat` then lands on the beat with no
other node. A still or slow camera shows it; a camera flying the whole clip hides it.

### A new prompt on every bar: Prompt Relay

**MiniMax H3 Prompt Relay** plays several prompts in turn inside one clip. `global_prompt` holds
the subject, the place and the camera; `local_prompts` holds one line per key, cycling.

<img src="images/beatmaps/relay-spans.jpg" alt="Prompt Relay's strip: six coloured bars, one per local prompt, each covering one bar of the song from 0 to 10 seconds, with the start of each prompt's text written beside it" width="1000">

<img src="images/beatmaps/relay-bars.jpg" alt="Six frames of one take, one per bar: a dancer in a concrete garage lit orange, then cold white, deep blue, magenta and cyan, gold, and red, over the song's loudness with a red line on each bar" width="1000">

Six lines on six bar lines: the garage's light changes on every bar of one take.

| `mode` | Each prompt |
|---|---|
| `gaussian` | Fades softly past its span, as published |
| `hard` | Switches on the frame |
| `envelope` | Strikes on its key, holds, then releases back to the global prompt |

- One change per bar lands on the bar. A change on every kick is too fast to show.
- Prompt Relay cannot share a model with an active **H3 Apply RAMP**.

### A flash on every bar: beat prompts

A `<beats>` block closing a scene's prompt in **MiniMax H3 Conditioning** holds one line per key,
with **Beat Keys** wired into `keys`. Each key strikes the next line, then it fades back to the
scene's prompt. The settings are under
[Beat prompts](H3_COND_TIMELINE.md#beat-prompts).

<img src="images/beatmaps/beat-prompts.jpg" alt="Six frames of the garage: cool light before bar 2, deep blue on bar 2, back to warm 0.8 seconds later, cyan rows of light on bar 3, fading 0.8 seconds later, and deep red after bar 5, over the song with a red line on each bar" width="1000">

Each line strikes on its bar and fades back to the scene's light. Bar 5's red lands about a
second late.

```
... The garage is lit by warm orange sodium lamps in the ceiling; on every bar of the music the
lamps flash another colour for a moment and fade back to warm orange ...

<beats mode="envelope" attack="0" hold="0.4" release="0.7" curve="ease out">
Every ceiling lamp flashes cold white and the haze glows white.
Every ceiling lamp flashes deep blue and the haze turns blue.
Every ceiling lamp flashes deep saturated amber-gold and the concrete floor and pillars are washed gold.
</beats>
```

- The scene's own prompt says what the flashes are and what they fade back to.
- Write the light as concrete, saturated colour that touches the room: `deep saturated amber-gold
  and the concrete floor and pillars are washed gold`. A bare colour word barely shows.
- A `hold` of `0.4` and a `release` of `0.7` show on every bar. A strike held `0.12` s and
  released over `0.3` s on every kick does not.

<img src="images/beatmaps/timeline-beats-lane.jpg" alt="The Prompt Timeline's Beats lane over a 10 second scene: the section letter and loudness, then rows of bars, beats, kick, snare, hi-hat and green key pins, and under each key a coloured block that rises and fades for its beat prompt, above the scene's strip of frames" width="1000">

The Prompt Timeline with Beat Keys wired into `keys`: sections and loudness, a row each for bars,
beats, kick, snare, hi-hat and the keys, and a block for each beat prompt showing when it strikes
and fades. Hovering a pip names it.

### A pose on the beat: Beat Guide Frames

**MiniMax H3 Beat Guide Frames** pins one picture on each key: a batch used in turn, at random, or
read from a video at each key's frame.

<img src="images/beatmaps/guide-frames.jpg" alt="Three guide pictures above the three frames of the clip they landed on: hands on hips on bar 2, arms up on bar 4, arms wide on bar 6, each matching its guide's pose and light" width="900">

Three guide pictures, Beat Keys on every other bar from bar 2: each pose lands on its bar.

- `strength` `1` holds the picture on its exact frame. `strength` `0.3` with a `reach` of `12`
  lets H3 move through the pose instead of stopping on it.
- `strength`, `reach` and `mask` take effect through **H3 Apply RAMP** on the model.

### A look on the beat: H3 Dials

A dial is a slider for one quality, such as still to moving, plain light to neon, or photo to
paper. **H3 Apply Dial** turns it up and down over the clip. **H3 Load Dial** reads dial files,
**H3 Make Dial** makes one from prompt pairs, and **H3 Make Dial from Pictures** makes one from
two groups of pictures. The Dials idea and file format are aimatlow's.

<img src="images/beatmaps/dial-strikes.jpg" alt="H3 Apply Dial's strip: six orange ramps over 10 seconds, each jumping to full strength on a bar line and falling to zero before the next" width="800">

<img src="images/beatmaps/dials-bars.jpg" alt="Six frames of a dancer in a garage: on bars 1, 3 and 5 the garage flares bright orange and white, and between bars it settles back to cool blue light" width="1000">

A psychedelic dial at `2.5`, struck on every bar by Beat Keys: the garage flares on the bar and
settles back between bars.

| To drive the dial by | Wire |
|---|---|
| Keys: up on each key, down with its envelope | Beat Keys into `keys` |
| A curve: the bass, the loudness, a drawn shape | Beat Curve into `keys`, or Audio Beat Map into `beats` with `curve` set |
| A mask: only where the mask is white | Beat Masks into `mask` |

- `steps` `6` changes the look strongly; `2` changes the shapes and keeps the detail. Each driven
  dial costs one more model call on those steps.
- Past a `strength` of about `1.5`, scenes restage and detail drops.
- Several H3 Apply Dial nodes chain: `blend` `add` sums them, `over` lays one over the others.
- Dial files go in `ComfyUI/models/dials` or `ComfyUI/models/loras/dials`; the H3-Dials library
  is listed in [`MODELS.md`](MODELS.md#minimax-h3).

### A hit on the drum: audio guide

**Beat Guide Audio** turns keys into a guide track: a `punch` or `clap` on every key, or a `whoosh`
or `tone` that swells with a curve. **H3 Audio Guide** holds that track in the clip's sound for the
first share of the steps, then lets H3 make its own. The action lands on the guide.

<img src="images/beatmaps/audio-guide-punches.jpg" alt="Six frames of a boxer at a heavy bag over an 8 second song: on each of three kicks his glove is in the bag, and between kicks his gloves are back at his chin. Green ticks under the song mark the kicks" width="1000">

`punch` on every kick, `end_at` `0.5`: the glove is in the bag on each kick and back at the chin
between them.

| Setting | Does |
|---|---|
| `sound` | `punch` for hits, steps and landings; `whoosh` for swings and rushes |
| `end_at` | `0.5` holds the guide for half the steps, then lets go. `1.0` keeps the guide as the final sound |
| `strength` | `1.0` holds the guide exactly; `0.5` is a nudge |

- Write the action as single hits with pauses of different lengths. The guide decides when.
- Keep the camera locked off.
- Lay the song over the finished video: the clip's own sound is H3's, made around the guide.

## What shows

| Shows | Hardly shows |
|---|---|
| A still or slow camera | A camera flying the whole clip |
| One change per bar | A change on every kick |
| A strike held `0.4` s and released over `0.7` s | A strike held `0.12` s and released over `0.3` s |
| Concrete, saturated light that touches the room | A bare colour word |
| A guide sound held for the first half of the steps, then let go | The action written alone: it keeps its own time |

## Troubleshooting

| What happens | Fix |
|---|---|
| Masks or curves run out of step with the clip | `fps` on Audio Beat Map is not the clip's: `24` for MiniMax H3 |
| No `drop` or `builds` on a clip | The clip is too short to hold a section change. Map the whole song to find the drop, then key the clip with `start` |
| Twice as many keys as wanted | Beat Keys `every` `2`, or `octave` `one tempo` on Audio Beat Map |
| Motion peaks after the beat | Beat Keys `shift_frames` `-2` or `-3` |
| Beat prompts or relay lines do not show | Longer `hold` and `release`, concrete saturated wording, and one line per bar |
| The run stops: Prompt Relay cannot share a model with H3 Apply RAMP | Take H3 Apply RAMP off that model |
| A dial turns the picture to mush | Lower `strength`, or `steps` `2` on H3 Apply Dial |
| The punches drift off the kicks | A prompt of single hits with pauses of different lengths, and a higher `end_at` on H3 Audio Guide to hold the guide for more of the steps |
