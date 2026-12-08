"""A clip's first frame held at the start of every later window of a MiniMax H3 extend loop.

Rows are latent frames along a window's time axis; the anchor sits in row 0.
"""

from __future__ import annotations

from ..latent import h3_control, h3_extend
from . import h3_window_chain

__all__ = ["DEFAULT_BALANCE", "anchored"]

#: Weight on the anchor frame when held-frame attention is split again; 1 turns it off.
DEFAULT_BALANCE = 20.0


def _patched(model, rows: int, context: list[int], balance: float, blocks: str):
    """A clone of the model whose chosen blocks draw attention toward row 0 of a ``rows`` row window."""
    network = model.get_model_object("diffusion_model")
    layers = getattr(network, "blocks", None)
    if layers is None:
        raise ValueError("H3 Anchor Frame patches MiniMax H3 video models, and this model has no such blocks.")
    patched = model.clone()
    state = {"attention": {"frames": int(rows), "anchors": [0], "context": list(context), "balance": float(balance)}}
    for layer in h3_window_chain.block_list(blocks, len(layers)):
        options = patched.model_options.get("transformer_options", {})
        previous = options.get("patches_replace", {}).get("dit", {}).get(("double_block", layer))
        patched.set_model_patch_replace(h3_window_chain._AnchorBlock(state, layers[layer].attn, previous), "dit",
                                        "double_block", layer)
    return patched


def anchored(model, window: dict, clip: dict, balance: float = DEFAULT_BALANCE,
             blocks: str = h3_window_chain.BLOCKS) -> tuple:
    """The window with the clip's first frame in its first held row, and the model drawing attention to it.

    Args:
        model: The MiniMax H3 model patcher this pass samples with.
        window: The pass's window, from H3 Extend Window or H3 Pin Video.
        clip: The clip so far, the latent the window continues.
        balance: Weight on the anchor frame against the held frames; 1 or less leaves attention alone.
        blocks: The blocks attention is balanced in, as ``31-33, 36-44, 47``.

    Returns:
        ``(model, window, report)``. A window that carries no frames is handed back unchanged.

    Raises:
        ValueError: Either latent is not a MiniMax H3 joint latent, or ``blocks`` names a block
            the model lacks.
    """
    place = h3_control.placement(window)
    head = int(place["head"])
    if not place["placed"] or head <= 0:
        return model, window, "the opening pass: nothing to anchor yet, passed through"
    video, audio = h3_extend.split(window)
    first, _ = h3_extend.split(clip)
    held_rows = h3_extend.tokens_for(head)
    if held_rows < 2:
        return model, window, f"carries {head} frames, too few to give one to the anchor; passed through"
    out_video = video.clone()
    out_video[:, :, 0] = first[:, :, 0].to(device=out_video.device, dtype=out_video.dtype)
    out = dict(window)
    out["samples"] = h3_extend.join(out_video, audio)["samples"]
    report = f"the clip's first frame holds row 0 of {int(video.shape[2])}, {held_rows - 1} carried rows after it"
    if float(balance) <= 1.0:
        return model, out, report + "; attention left as it is"
    patched = _patched(model, int(video.shape[2]), list(range(1, held_rows)), float(balance), blocks)
    return patched, out, report + f"; attention to it weighted x{float(balance):g} in blocks {blocks}"
