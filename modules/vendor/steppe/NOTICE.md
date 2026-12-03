# Steppe latent translator, vendored

The network that turns a MiniMax H3 Image latent into the FLUX.2 latent of the same picture,
from **ComfyUI-Steppe** by TensorForger.

- Upstream: <https://github.com/TensorForger/ComfyUI-Steppe>
- Taken at commit `4139a16135cb7e4845c666db58ef25c991be171f` (2026-12-01), version 1.2.0
- Licence: MIT, Copyright (c) 2026 TensorForger, retained verbatim in `LICENSE` beside this file
- Weights: <https://huggingface.co/TensorForger/Steppe-H3-to-Flux.2>, under the MiniMax-H3-Image
  Community License Agreement, since they were trained on MiniMax H3 Image latents

**No weights are bundled.** They are fetched from Hugging Face or placed by hand in
`ComfyUI/models/latent_upscale_models`.

The networks operate on the latent space of the FLUX.2 VAE, Copyright (c) 2025 Black Forest Labs,
Apache-2.0 (<https://github.com/black-forest-labs/flux2>). No VAE weights or code are included.

## Files taken from upstream

| File | Upstream path | Changed |
|---|---|---|
| `flux_transformer.py` | `steppe/flux_transformer.py` | no |
| `translator_transformer.py` | `steppe/translator_transformer.py` | no |
| `latent_spaces.py` | `steppe/latent_spaces.py` | no |
| `translation.py` | `steppe/translation.py` | yes, below |
| `model.py` | `steppe/model.py` | yes, below |

## Every change made

1. **`translation.py`: no download.** `load_translator`, which fetched a released translator by name
   through the upstream catalog and `huggingface_hub`, is removed with the `os` and `catalog`
   imports. `load_translator_file` is unchanged, and the module docstring's example calls it. The
   error for an upscaler file reads "is a Steppe upscaler, not a translator".
2. **`model.py`: metadata only.** Kept: `ModelInfo`, `read_metadata`, `parse_model_info`,
   `FORMAT_KEY`, `KIND_FLOW`, `KIND_SINGLE_STEP` and `DEVELOPMENT_TRANSLATORS`. Removed: the
   upscaler object, its builders and loaders, the release metadata writer, the catalog lookups and
   downloads, the upscaler development architectures, and the imports they needed
   (`catalog`, `sampling`, `wan_transformer`, `SteppeFluxTransformer`, `load_file`, `replace`,
   `torch`). `parse_model_info` reads translator files only and answers `None` for an upscaler's
   development checkpoint.
3. **Not taken:** `catalog.py`, `hff.py`, `sampling.py`, `wan_transformer.py`, the package
   `__init__.py`, the ComfyUI nodes, scripts and tests. This `__init__.py` is the pack's own.
