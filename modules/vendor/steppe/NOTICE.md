# Steppe, vendored

The Steppe latent upscalers and latent translators, from **ComfyUI-Steppe** by TensorForger: 2x
spatial and 2x temporal upscaling of Wan 2.1 and FLUX.2 latents, and the network that turns a
MiniMax H3 Image latent into the FLUX.2 latent of the same picture.

- Upstream: <https://github.com/TensorForger/ComfyUI-Steppe>
- Taken at commit `4139a16135cb7e4845c666db58ef25c991be171f` (2026-12-01), version 1.2.0
- Licence: MIT, Copyright (c) 2026 TensorForger, retained verbatim in `LICENSE` beside this file
- Weights:
  - <https://huggingface.co/TensorForger/Steppe-Wan2.1> and
    <https://huggingface.co/TensorForger/Steppe-Flux.2>, MIT
  - <https://huggingface.co/TensorForger/Steppe-H3-to-Flux.2>, under the MiniMax-H3-Image
    Community License Agreement, since they were trained on MiniMax H3 Image latents

**No weights are bundled.** They are fetched from Hugging Face or placed by hand in
`ComfyUI/models/latent_upscale_models`.

The networks operate on the latent spaces of two VAEs. Neither VAE's weights nor its code are
included.

- The Wan 2.1 VAE, Copyright (c) 2025 Wan Team, Alibaba Group, Apache-2.0
  (<https://github.com/Wan-Video/Wan2.1>). `latent_spaces.py` holds its per-channel latent mean
  and standard deviation.
- The FLUX.2 VAE, Copyright (c) 2025 Black Forest Labs, Apache-2.0
  (<https://github.com/black-forest-labs/flux2>).

## Files taken from upstream

| File | Upstream path | Changed |
|---|---|---|
| `flux_transformer.py` | `steppe/flux_transformer.py` | no |
| `wan_transformer.py` | `steppe/wan_transformer.py` | no |
| `translator_transformer.py` | `steppe/translator_transformer.py` | no |
| `latent_spaces.py` | `steppe/latent_spaces.py` | no |
| `sampling.py` | `steppe/sampling.py` | no |
| `hff.py` | `steppe/hff.py` | no |
| `translation.py` | `steppe/translation.py` | yes, below |
| `model.py` | `steppe/model.py` | yes, below |

## Every change made

1. **`translation.py`: no download.** `load_translator`, which fetched a released translator by name
   through the upstream catalog and `huggingface_hub`, is removed with the `os` and `catalog`
   imports and the `find_released` and `released_model_path` imports from `model.py`.
   `load_translator_file` is unchanged, and the module docstring's example calls it. The error for
   an upscaler file reads "is a Steppe upscaler, not a translator".
2. **`model.py`: no download.** `load_upscaler`, `find_released` and `released_model_path`, which
   fetched a released model through the upstream catalog and `huggingface_hub`, are removed with
   the `catalog` import. The error for a translator file reads "is a Steppe latent translator, not
   an upscaler".
3. **Not taken:** `catalog.py`, the package `__init__.py`, the ComfyUI nodes, example workflows,
   scripts and tests. This `__init__.py` is the pack's own.
