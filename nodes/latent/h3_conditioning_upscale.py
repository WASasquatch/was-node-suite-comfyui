"""Fitting a MiniMax H3 conditioning's pictures to a latent of another size."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.latent import h3_extend, h3_keyframes

NODE_NAME = "MiniMax H3 Conditioning Upscale"


def _video(latent):
    """The video half of an H3 latent, or of a video-only latent."""
    samples = latent.get("samples") if isinstance(latent, dict) else None
    if getattr(samples, "tensors", None) is not None:
        return h3_extend.split(latent)[0]
    if getattr(samples, "ndim", 0) == 5:
        return samples
    raise ValueError(
        f"{NODE_NAME} reads its size from a MiniMax H3 latent, and this one is not a video latent. "
        "Wire in the latent the sampler will sample, such as an upscaler's output.")


class MiniMaxH3ConditioningUpscale(io.ComfyNode):
    """Fit a conditioning's first frame and other keyframes to the latent it samples."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMiniMaxH3ConditioningUpscale",
            display_name=NODE_NAME,
            search_aliases=[
                "WASMiniMaxH3ConditioningUpscale",
                NODE_NAME,
                "conditioning upscale",
                "resize conditioning",
                "keyframe resize",
                "h3 upscale conditioning",
            ],
            category="WAS Suite/Latent/Video",
            description=(
                "Resize the first frame and other keyframe pictures a MiniMax H3 conditioning "
                "carries to the size of a latent, so the conditioning can sample a latent that "
                "was upscaled or resized after it was encoded. Reference pictures keep their own size."
            ),
            inputs=[
                io.Conditioning.Input(
                    "conditioning",
                    tooltip="The MiniMax H3 conditioning, such as the positive from Context Window Prompts.",
                ),
                io.Latent.Input(
                    "latent",
                    tooltip="The latent the sampler will sample, whose size the pictures are fitted to.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(
                    display_name="conditioning",
                    tooltip="The same conditioning with its keyframe pictures at the latent's size.",
                ),
                io.String.Output(
                    display_name="report",
                    tooltip="Each picture's size before and after, as `1280x736 to 1952x1120`.",
                ),
            ],
        )

    @classmethod
    def execute(cls, conditioning, latent) -> io.NodeOutput:
        """Fit every entry's keyframes to the latent.

        Raises:
            ValueError: The latent is not a video latent.
        """
        video = _video(latent)
        height, width = int(video.shape[-2]), int(video.shape[-1])
        fitted, changed = [], []
        for embedding, extras in conditioning:
            blocks, sizes = h3_keyframes.fit(extras.get("minimax_keyframes"), height, width)
            changed.extend(sizes)
            fitted.append([embedding, {**extras, "minimax_keyframes": blocks} if sizes else extras])
        target = f"{width * 16}x{height * 16}"
        if changed:
            report = "\n".join(f"{w * 16}x{h * 16} to {target}" for h, w in changed)
        elif any(extras.get("minimax_keyframes") for _, extras in conditioning):
            report = f"keyframes already at {target}"
        else:
            report = "no keyframe pictures in this conditioning"
        return io.NodeOutput(fitted, report)
