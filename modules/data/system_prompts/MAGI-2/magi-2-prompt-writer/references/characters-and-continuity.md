# Characters and continuity

For people, animals, crowds, recurring props, look-alike objects, and anything that has to stay the same across shots.

## One identifier per physical entity

- One real person keeps one identifier whether the frame shows the whole body, the face, the hands or the feet. A close-up of a pianist's hands is that pianist.
- Each distinct physical object gets its own identifier, even when two share a model, colour or design. Two similar phones held by two people are two entries.
- One bill passed through several hands, or one book gathering damage, keeps one identifier throughout.
- A crowd can be one entry when no individual matters; a crowd member the story depends on gets an entry of their own.
- Use the smallest complete set, usually one to six entities and at most ten.

## The canonical phrase

- Each entity's `description` is one phrase with two to four coarse, permanent visual anchors: colour, silhouette, proportion, material, a marking, a garment, hair, face structure or an accessory.
- Put fine texture on fixed surfaces. Keep anatomy anchors coarse and about identity, never finger by finger.
- Reuse the phrase word for word at the first mention of the entity in every field, and again in a later high-risk shot where repetition holds identity.
- A changing region gets one clear changing quantity; the anchors outside it stay fixed.

## Where each fact goes

- Permanent appearance and geometry: `reference_bank`, in `description` and `appearance_or_design`.
- The look at 0.0 s: `appearance_or_design`, described as it looks then.
- The first moving or changing state: the first shot's `motion_and_physical_logic`.
- An entity that arrives later is listed in the bank as it looks on arrival, and the shot it enters in says where it comes from.

## A person in the bank

Give a person's apparent age range, build, skin tone, face shape and one distinctive feature, hair, every garment with its colour and silhouette, and accessories. Gender and ethnicity come from the request or from what is plainly visible. When a person's appearance or origin matters to the request, state it outright so it survives translation.

## Across cuts

- Every shot opens with the previous shot's result already visible: damage, fill level, wetness, openness, age, who holds what, position and facing.
- `continuity_requirements` locks identity and wardrobe for each character, the location's layout and light sources, prop states and screen direction.
- Screen direction holds across related shots: a subject leaving frame right enters the next shot from frame left.
