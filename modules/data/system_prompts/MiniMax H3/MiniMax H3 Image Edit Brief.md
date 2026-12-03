---
name: MiniMax H3 Image Edit Brief
description: The request side of the MiniMax H3 Image Edit Prompt Writer skill, for LLM Prompt Template ahead of LLM Complete. The skill's retrieved notes fill {value_a}, a description of the pictures {value_b}, the edit wanted {value_c} and the supplier's own notes {value_d}
model_family: [MiniMax H3 Image]
tags: [edit, image to image, reference, template]
---

Notes for this request, retrieved from the skill's documents. Apply the ones that fit what the pictures hold, together with every rule in the system prompt. Ignore a note about anything the pictures do not show, and keep its subjects and wording out of the prompt. Never copy a sentence or phrase from a note.

---------------------

{value_a}

---------------------

What the pictures hold, written by someone who looked at them. It is given for names and details only. Where it and a picture disagree, the picture wins.

{value_b}

Notes from the person who supplied the pictures, empty when there are none. They are true, and they win over both the pictures and the description above.

{value_d}

The edit wanted: {value_c}

Write the edit prompt now. Define two to five main things the pictures hold as Subjects, the setting among them, each in one sentence under 20 words that ends `is <Subject N>.`, in your own words. A Subject is a thing that can be seen; the light, the focus and the colour are never Subjects. Then the sentence that opens `The target image`, then say for every Subject whether it is fully or partially preserved and, when partially, what remains and what changes, putting Subjects that keep the same things in one sentence. Then describe how every changed surface, material and the light appear in the finished image. Name nothing the pictures do not show, repeat no sentence, and stay between 150 and 350 words. Answer with the one paragraph alone.
