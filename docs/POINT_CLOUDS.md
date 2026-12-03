# Point clouds and Gaussian splats

The **Point Cloud** nodes turn a photo, a few pictures or a video into a world a camera flies
through: a coloured point cloud or a fitted Gaussian splat, the camera each picture was taken from,
a path, and renders with depth and holes for MiniMax H3 to repaint. Every input, output and tooltip
is in [`NODES.md`](../NODES.md) under **WAS Suite/3D/Point Cloud**.

<img src="images/point-clouds/push-in.jpg" alt="Left: a street cafe photo. Right: the point cloud lifted from it, rendered from a camera pushed in along the street, with black holes behind the car and the man where the photo saw nothing" width="800">

## The chain

| Node | Takes | Hands on |
|---|---|---|
| **Point Cloud From Depth** | Depth from core's **Run MoGe Inference** or **Run Depth Anything 3**, a cloud to grow | A point cloud and the camera of each picture |
| **Point Cloud From Pictures** | Two or more pictures of one scene, or a video's frames | A Gaussian splat and the camera of each picture |
| **Point Cloud Camera Path** | A cloud and a start camera, or a wired path | One camera per frame along a move |
| **Point Cloud Navigator** | A cloud, drawn on the node to fly through | One camera per frame along the flown or keyed path |
| **Point Cloud Render** | A cloud and cameras | Each view, its depth, and the holes nothing covers |
| **Point Cloud Refine** | A cloud, pictures and their cameras, repainted views and theirs | A fitted Gaussian splat and the refined cameras |

| Source | Into |
|---|---|
| One photo | **Run MoGe Inference**, then **Point Cloud From Depth** |
| A video's frames | **Run Depth Anything 3** in multi-view mode, then **Point Cloud From Depth** |
| A few photos, or frames, with no cameras | **Point Cloud From Pictures** |
| Views H3 repainted along a path | **Point Cloud From Depth** with the world on `point_cloud`, or **Point Cloud Refine**'s `repainted` with the path's cameras |

**Point Cloud Render** answers each view, its depth and its holes:

<img src="images/point-clouds/render-passes.jpg" alt="Point Cloud Render's three outputs for one pushed-in frame of the street: the view with black gaps, its depth from near white to far black, and the holes mask in white" width="800">

H3 repaints a render, holes and all, into a finished frame:

<img src="images/point-clouds/repaint-holes.jpg" alt="Left: a cottage point cloud rendered from a new camera, smeared and full of black holes. Right: the same frame repainted by MiniMax H3 Structure Video, the wall, roof, door and garden whole" width="800">

## Splats with core's 3D nodes

The clouds and splats are core's `SPLAT`, and the cameras core's `LOAD3D_CAMERA`.

| To | Core node |
|---|---|
| Save a splat as `.ply` or `.spz` | **Save Splat**, or **Create 3D File (from Splat)** |
| Load a `.ply`, `.splat`, `.ksplat` or `.spz` | **Get Splat**, into a Point Cloud node's `point_cloud` |
| Look at a splat | **Preview Splat** |
| Join, move or count splats | **Merge Splats**, **Transform Splat**, **Get Splat Count** |
| Turn a splat into a mesh | **Extract Mesh from Splat** |
| Draw a navigator path | **Render Splat**, with **Point Cloud Navigator**'s `camera_info` |

<img src="images/point-clouds/preview-splat.jpg" alt="Core's Preview Splat showing the street cloud from Point Cloud From Depth, saved as spz by Create 3D File (from Splat) and seen from the photo's own camera" width="800">

A cloud lifted with `motion` on `find what moves` or `each frame apart` carries its moving points
frame by frame. The Point Cloud nodes draw frame N's movers over the still scene. Core's nodes read
it as two items: the still scene, then every frame's movers together.

## Camera rigs

**Point Cloud Navigator** imports and exports a path through its **Import** and **Export** buttons.

<img src="images/point-clouds/navigator-orbit.jpg" alt="Point Cloud Navigator in Orbit, turned off the photo's camera so the street cloud shows its depth: tables, the red car and the facade at their distances, under the Fly, Orbit, Record, Key, Import, Export and Align toolbar" width="800">

| File | Import | Export |
|---|---|---|
| nerfstudio `camera_path.json` | Yes | Yes |
| Nuke `.chan`, for Blender, Nuke and Houdini | Yes | Yes |
| glTF `.glb` or `.gltf` holding a camera | Yes | No |
| The navigator's own path JSON | Yes | Stored in the node's `path` |

| `.chan` column | Holds |
|---|---|
| 1 | Frame, at 24 frames a second |
| 2 to 4 | Position x, y, z |
| 5 to 7 | Rotation x, y, z in degrees, applied Z, then X, then Y |
| 8 | Vertical field of view in degrees, 50 when left out |

The navigator's path is `{"v": 1, "kind": "keys", "keys": [[seconds, x, y, z, qx, qy, qz, qw, fov], ...]}`
in world space, `kind` either `keys` or `recording`. A recording plays as flown; keys follow `easing`.
**Align** on moves an imported rig so its first camera sits on the start camera.

| In the view | Does |
|---|---|
| **Fly** and **Orbit** | Switch how the view moves |
| The frame button | Switches the output shape the guide shows |
| Fly: drag | Look |
| Fly: `W` `A` `S` `D` or the arrow keys | Move |
| Fly: `Q` and `E`, or `C` and `Space` | Down and up |
| Fly: `Shift` | Faster |
| Orbit: drag, right drag, wheel | Orbit, pan, move in and out |
| Fly: wheel | Fly speed |
| **Record** | Records the flight as the path until pressed again |
| **Key** | Keeps the view as the next key, a second after the last |

## Weights, speed and limits

Weights and where they go, and the optional `slangpy` kernels that draw splats on NVIDIA cards:
[`MODELS.md`](MODELS.md#point-clouds). **Point Cloud From Pictures** fetches its checkpoint on first
use only with `features.network` on ([`CONFIG.md`](CONFIG.md)). No feature group switches the Point
Cloud nodes off.

| Limit | Value |
|---|---|
| Points or splats the navigator draws | 1,500,000; a larger cloud is drawn thinned |
| Pixels **Point Cloud Render** draws in one run | 201,326,592, views times width times height |
| Keys a navigator path holds | 40,000 |
| Pictures **Point Cloud From Pictures** reads | At least 2 |

**Point Cloud Refine**'s time follows the splat count and `size`. Its panel names `kernels compiled`
or `kernels torch`.

<img src="images/point-clouds/refine-panel.jpg" alt="Point Cloud Refine's panel after 300 steps on the street photo: 977,432 splats in, match 15.08 dB before and 51.73 dB after in 9.7 seconds, the picture, before and after views, and kernels compiled" width="560">

## Graphs

| Graph | Makes |
|---|---|
| [`point-cloud-world.json`](workflows/point-cloud-world.json) | A street photo and a walking video turned into point clouds and splats, flown through and repainted by H3 |
| [`point-cloud-world-explore.json`](workflows/point-cloud-world-explore.json) | A drone video and a street photo grown into worlds by H3 shots baked back in, then toured |
| [`point-cloud-world-scenes.json`](workflows/point-cloud-world-scenes.json) | Three H3 clips each lifted into a world and flown on past its end |
| [`point-cloud-reshoot.json`](workflows/point-cloud-reshoot.json) | A walking video reshot from a camera drifting away from the original |
| [`point-cloud-picture-tour.json`](workflows/point-cloud-picture-tour.json) | An H3 Image scene toured by H3, rebuilt as a splat and finished by Kandinsky 6 Upscale Video |
| [`h3-source-clips-for-worlds.json`](workflows/h3-source-clips-for-worlds.json) | H3 clips made to be grown into worlds |

## Troubleshooting

| What happens | Cause | Fix |
|---|---|---|
| Point Cloud From Depth stops on `geometry` | The geometry came from another node | Wire **Run MoGe Inference** or **Run Depth Anything 3** |
| Point Cloud From Pictures stops on `needs at least two pictures` | One picture is wired | **Run MoGe Inference** into **Point Cloud From Depth** for one picture |
| Point Cloud Render stops on views passing what a size allows | The path times the frame size is over the limit above | Lower `width` and `height`, or split the path |
| Point Cloud Refine stops on pictures and cameras | The cameras are not one per picture, in order | Wire the cameras the pictures were lifted or rendered from |
| Walking people leave smears or ghosts | They were lifted into the still scene | `motion` on `find what moves`, or a tracked mask on `moving` |
| A person walking straight at the camera is not held | The depth alone does not show them moving | A tracked person mask per frame on `moving` |
| Holes along a new path | Nothing the pictures saw covers them | Render the path, repaint it with H3, and grow the cloud from the repainted views with `add` on `holes` |
| A tour washes out white past a full orbit | The camera passed inside the sky's splats | Keep new paths inside the span the pictures cover |
| A reshoot from a fitted splat smears away from the source camera | The source video never moved its camera | Render the cloud from **Point Cloud From Depth** for the reshoot, not the fit |
| Point Cloud Refine runs for minutes | Millions of splats at a large `size` drawn in torch | Install `slangpy`, lower `size`, or lift with a higher `stride` |
| Point Cloud Refine's panel shows `kernels torch` on an NVIDIA card | `slangpy` is missing or its kernels did not start | See [`MODELS.md`](MODELS.md#point-clouds); the ComfyUI log names the cause on the first run |
