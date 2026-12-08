# Unlimited-SVG, vendored

The image encoder of **Unlimited SVG Works: Trace On**, Baidu ERNIE Multimodal Team: a SAM ViT-B
encoder whose features replace the patch embeddings of a CLIP-L transformer, and the linear
projector into the language model. It redraws a picture as SVG markup.

- Upstream: <https://huggingface.co/baidu/Unlimited-SVG>
- Taken at commit `b639846504cd82058351bd2db65da17c4a848b6c`
- Licence: MIT, Copyright (c) 2026 Baidu, retained verbatim in `LICENSE` beside this file
- Weights: the same repository, MIT

**No weights are bundled.** They are fetched from Hugging Face or placed by hand in
`ComfyUI/models/svg`.

## Files taken from upstream

| File | Upstream path | Changed |
|---|---|---|
| `deepencoder.py` | `deepencoder.py` | yes, below |

The language model in `modules/model/unlimited_svg.py` is the pack's own, written to load the same
checkpoint keys. `modeling_unlimitedsvg.py`, `modeling_deepseekv2.py`, `configuration_deepseek_v2.py`
and `conversation.py` are not taken.

## Every change made

1. **Imports.** `einops`, `easydict`, `copy` and `contextlib` are no longer imported. The CLIP
   configuration `vit_model_cfg`, an `EasyDict`, is the plain class `VitConfig` holding the same
   values; `use_flash_attn`, `understand_projector_stride`, `hidden_dropout`,
   `no_persist_layer_norm` and `recompute_list`, which nothing read, are left out.
2. **`MlpProjector`** keeps the `linear` projector type only, the one the checkpoint uses. It takes
   `input_dim` and `n_embed` in place of a configuration object, holds the same `layers`
   attribute, and loses `get_flops_per_sample`, `token_pooling` and `conv_fusion_high_low_features`.
3. **`quick_gelu`** is a plain function rather than `torch.jit.script`.
4. **`LayerNormfp32`** is removed. `VitModel` built it only for an `fp32norm` setting the
   configuration never set, and its branch named an undefined `logger`.
5. **`VitModel`** loses `freeze_embed`, `freeze_pre_norm`, `set_input_tensor` and the `micro_dp`
   attribute set on every parameter.
6. **`CLIPVisionEmbeddings.position_ids`** is registered with `persistent=False`. The checkpoint
   carries no `position_ids`, so the module loads with `strict=True`.
7. **`NoTPAttention`** keeps one of its two branches; both computed the same thing.
8. **SAM `Attention`** with relative positions attends the query rows in chunks of 1024 queries,
   each with the slice of the relative position bias it reads, when a window holds more than
   1024 queries. Each query row's result is unchanged; the bias for a 2048 pixel picture is no
   longer built whole at 12 x 16384 x 16384.
9. **`ImageEncoderViT.forward`** passes `net_2`'s output to `net_3` without a `.clone()`.
10. **`_build_sam`, `build_sam_vit_b`** take no checkpoint path and load nothing.
    `build_sam_fast_vit_b`, the commented code, the debug comments and the `megatron` import
    comment are removed.

Nothing else was touched. No parameter name differs from upstream.
