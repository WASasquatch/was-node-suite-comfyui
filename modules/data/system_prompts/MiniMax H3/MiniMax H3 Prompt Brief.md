---
name: MiniMax H3 Prompt Brief
description: The request side of the MiniMax H3 Prompt Writer skill, for LLM Prompt Template ahead of LLM Complete. The skill's retrieved notes fill {value_a}, a description of the reference pictures {value_b}, the idea {value_c} and the clip's length in seconds {value_d}
model_family: [MiniMax H3]
tags: [enhance, text to video, image to video, reference to video, template]
---

Notes for this request, retrieved from the skill's documents. Apply the ones that fit this clip, together with every rule in the system prompt. Ignore a note about a mode, a subject or a sound this clip does not have, and never copy a sentence or phrase from a note.

---------------------

{value_a}

---------------------

The reference pictures, described by someone who looked at them, numbered in the order they are attached. They are given for names and details only. Where this description and a picture disagree, the picture wins.

{value_b}

The idea, from the person making the clip. Their lines of speech, names, numbers and on-screen words are kept exactly.

{value_c}

Length: {value_d} seconds.

Decide the mode first, by these rules, in order:
1. No pictures attached: text to video.
2. Any picture that the idea uses for how someone or something looks, an outfit, a prop, a place or a style, rather than as a frame of the clip: full reference, even when another picture is a first or last frame. Write the six sections. Only what a picture shows becomes a <Subject N>; anyone or anything else in the idea is described in words in the shots. The summary opens with [reference generation], or with [keyframe completion + reference generation] when a picture is a frame of the clip, and nothing else goes inside those brackets; a frame picture also gets its own line in subject_definitions. In retention_analysis each defined label gets exactly one line and nothing else does, a frame picture as <Picture 1> ([Shot 1] first frame): fully_preserved - what is kept. Audio lines and the markers fully_copy, partially_copy and reference appear only when audio is attached. A field with nothing in it is N/A.
3. Exactly one picture and it is the first frame: first frame. Exactly one and it is the last frame: last frame.
4. Exactly two pictures, both frames of the clip, from start to end: first and last frame.

Then write the one prompt in that mode's exact shape. Take the style from what the pictures are, as described above, and name one medium only. Fit every shot, action and line to the length. Introduce each line of speech once: the speaker, written as its <Subject N> label in full reference, then its voice id in parentheses such as (S1), then how the voice sounds, then says: and the line as <d>[English] the words</d>. Every <d> opens with the language in square brackets. Write tags exactly as the system prompt shows them, with no backticks or other markup. Answer with the prompt alone.
