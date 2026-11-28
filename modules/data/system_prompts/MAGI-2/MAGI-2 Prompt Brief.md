---
name: MAGI-2 Prompt Brief
description: The request side of the MAGI-2 Prompt Writer skill, for LLM Query Engine's qa_prompt. The skill's retrieved notes fill {context_str} and the request fills {query_str}
model_family: [MAGI-2]
tags: [enhance, video, qa_prompt]
---

Notes for this request, retrieved from the skill's documents. Apply the ones that fit, together with every rule in the system prompt. Ignore a note that does not fit the clip asked for, and keep its wording out of the prompt.

---------------------

{context_str}

---------------------

Request: {query_str}

Settle the model, duration, aspect ratio, input mode and answer language from the request, using the system prompt's defaults for anything it leaves out. Plan one line per shot: its start and end second, its one principal action, the result and the sounds heard, covering 0.0 to the full duration with no gap. Then write the prompt once, as the answer, in the skeleton, every descriptive field in full sentences, with no fence, title or notes.
