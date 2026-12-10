---
name: MiniMax H3 Director Brief
description: The request side of the MiniMax H3 Director skill, for LLM Prompt Template ahead of LLM Complete. It repeats the directing rules in the request, where a local model follows them most closely. The skill's retrieved notes fill {value_a}, a description of the reference pictures {value_b}, the idea {value_c} and the clip's length in seconds {value_d}
model_family: [MiniMax H3]
tags: [enhance, text to video, image to video, reference to video, action, cinematic, template]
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
2. Any picture that the idea uses for how someone or something looks, an outfit, a prop, a place or a style, rather than as a frame of the clip: full reference, even when another picture is a first or last frame. Write the six sections. Only what a picture shows becomes a <Subject N>; anyone or anything else in the idea is described in words in the shots and gets no label. The summary opens with [reference generation], or with [keyframe completion + reference generation] when a picture is a frame of the clip, and nothing else goes inside those brackets; a frame picture also gets its own line in subject_definitions. In retention_analysis each defined label gets exactly one line and nothing else does, a frame picture as <Picture 1> ([Shot 1] first frame): fully_preserved - what is kept. Audio lines and the markers fully_copy, partially_copy and reference appear only when audio is attached. A field with nothing in it is N/A.
3. Exactly one picture and it is the first frame: first frame. Exactly one and it is the last frame: last frame.
4. Exactly two pictures, both frames of the clip, from start to end: first and last frame.

Then direct the clip, in that mode's exact shape:
- Before writing, count what the idea holds in order: each movement, each blow, each line of speech, each cut and each result. Each one is its own time range, and every line of speech the idea gives is written. A cut starts a new [Shot N] and is never inside a range.
- Every label keeps its angle brackets every time it appears: <Subject 1>, <Picture 2>, never Subject 1.
- Take the style from what the pictures are, as described above, and name one medium only.
- [Shot 1] opens with the style, the world (the place and its materials, every light source, the air, where things stand from the camera), each character's full look, and the opening framing. Then the beats.
- Every beat is its own paragraph opening with its time range, MM:SS.mmm-MM:SS.mmm:, the ranges running without gaps from 00:00.000 to the clip's length.
- A cut is never written inside a beat. It starts a new [Shot N] At MM:SS.mmm with the new framing, and the beats continue inside it. A shot's opening line holds only its framing; every action, line and sound after it sits inside a time range.
- Every movement names the body part or object, where it starts, its direction, its target and where it ends. A fast action is written as its single movements in order. Never write that something blurs, is a blur or moves too fast to see, and never give a moving blade, limb or body a trail, streak or arc left in the air or the rain behind it.
- A blow and its result are both shown: the blade meeting the body, then the wound. A result that shows only later still shows the contact when it happens.
- Each blow, cut or hit gets its own beat of at least 0.8 seconds: the wind-up, the path, the contact and the result. Three cuts are three beats, never one. A blow that lands touches the body in its own beat; it never passes through air.
- One result per beat: limbs falling, a collapse and a head rolling away are three beats. When the idea holds more than the length fits, shorten the build-up and the pauses, never the results.
- Write only the events the request asks for. No wound, severed part, death or kill that the request does not name.
- Every action happens inside the frame of its beat. To show someone outside it, or more of a body than the framing holds, cut or move the camera first.
- Each sound is written in the beat where it happens, with its source and how loud it is.
- Introduce each line of speech once: the speaker, written as its <Subject N> label in full reference, then its voice id in parentheses such as (S1), then how the voice sounds, then says: and the line as <d>[English] the words</d>. Every <d> opens with the language in square brackets, and every line, the second and the last included, is inside its own <d>. After the last line, write that nobody speaks again.
- Write about 50 to 80 words for every second of the clip.

Write tags exactly as the system prompt shows them, with no backticks or other markup. Write the prompt once, and answer with the prompt alone.
