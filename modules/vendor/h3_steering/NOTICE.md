# H3 post-refiner steering, vendored

The prompt steering maths of Fred Bliss's **ComfyUI-h3-explorations** for MiniMax H3 control vectors
(`h3-control-vector/1`): a push normalised to a fixed row size, Pole-A erasure of the prompt's own
footprint along a rank-8 basis before the push, holds, and the joint erasure and soft cap used when
several vectors are stacked.

- Upstream: <https://github.com/fblissjr/ComfyUI-h3-explorations>
- Taken at commit `389f384e2ef56e9c4b8ab33758c05e687d21091b` (2026-12-18), the last commit carrying
  the post-refiner apply path
- Licence: MIT, Copyright (c) 2026 Fred Bliss, retained verbatim in `LICENSE` beside this file

## Files taken from upstream

| File | Upstream path | Changed |
|---|---|---|
| `runtime.py` | `steering/runtime.py` | no |
| `math_ops.py` | `steering/math_ops.py` | no |
| `constants.py` | `steering/constants.py` | yes, below |
| `spans.py` | `h3_spans.py` | yes, below |
| `prompt_contract.py` | `h3_prompt_contract.py` | yes, below |

## Changes

- `constants.py` keeps only the names `runtime.py` and `math_ops.py` import, at upstream's values.
  The family table, path helpers and node option lists are left out.
- `spans.py` imports its section names from `prompt_contract.py` instead of upstream's
  `h3_prompt_contract`; nothing else in it is changed.
- `prompt_contract.py` keeps only the section names, summary task tags and retention markers
  `spans.py` reads, at upstream's values. The prompt validator and the reference ordering it
  depends on are left out.
