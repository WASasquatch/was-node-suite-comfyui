# First frames

For a clip that starts from a picture: image to video, animating a still, a first frame with an end frame, and "bring this to life".

## The picture is the past

The picture fixes the subjects, light, composition, style and setting at 0.0 s. The prompt cannot change them; it only says what happens next.

1. Read the picture first: who and what is in it, the layout, the light direction, the textures, the palette, the contrast and the exposure.
2. Compare the request with the picture and make the request specific.
3. Pick the content profile that fits and take its motion, physics and camera from it.
4. Say how volume, anatomy and edges hold through the motion, since fast movement is where a started clip falls apart.

## How much to add

- **Light**: the request gives camera, physics and action. Add only stability locks and sound sync.
- **Medium**: the request gives an action and nothing else. Lock the camera to follow it, add the environment's response (wind, gravity, cloth) and give the action a clear start, middle and end.
- **Strong**: the request is open, abstract or only says to animate. Invent one plausible trajectory: a subtle parallax move, ambient motion such as breathing, leaves or rippling water, and one distinct physical turn.

## Field by field

- `core_caption`: one sentence joining the picture's opening state and the motion asked for.
- `visual_design`: the look of the input image, so the model knows what to keep.
- `continuity_requirements`: the exact identities, the background architecture, and shapes that hold without limbs distorting.
- `reference_bank`: everything important in the picture, with `appearance_or_design` as it looks at the start.
- `camera_lighting_and_composition`: the camera starts from the picture's exact framing. A macro start reaches a wide view only through a continuous pull-back.
- Light: keep the picture's lighting setup; a change the request asks for is described as the source changing.
- `motion_and_physical_logic`: the start, the process and the end of each movement, the request's verbs turned into physical instructions: weight shifts, which joints bend, how the arms swing.
- Text and logos in the picture are locked in `continuity_requirements`. No new signs or interface appear unless asked for.

## Default structure

One continuous take unless the request implies a montage. On Preview the clip is exactly 10.0 s.

## End frame

With an end frame, the last shot arrives at the provided end image and holds it for the last 0.7 to 1.0 s. The path between the two pictures is one readable chain of movement, and anything in the end frame that is not in the first enters on screen during the clip.

## Ratio

Use the picture's aspect ratio. Preview fits a picture of another ratio into the frame with padding, so a wrong ratio shows as bars.
