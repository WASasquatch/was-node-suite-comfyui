"""Pins frames of an existing clip as MiniMax H3 guides, one on each of the model's 17-frame chunks."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log

logger = log.get_logger("nodes.h3_clip_guides")

NODE_NAME = "H3 Clip Guides"

#: Frames in one MiniMax H3 chunk.
CHUNK = 17


def _core(name: str):
    """A core node class by id."""
    import nodes

    found = nodes.NODE_CLASS_MAPPINGS.get(name)
    if found is None:
        raise RuntimeError(f"{NODE_NAME} needs ComfyUI's own {name} node, which this ComfyUI does not have. "
                           "Update ComfyUI.")
    return found


class H3ClipGuides(io.ComfyNode):
    """MiniMax H3 conditioning with a clip's frames pinned at chunk starts."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3ClipGuides",
            display_name=NODE_NAME,
            search_aliases=["WASH3ClipGuides", NODE_NAME, "draft guides", "keyframes from video", "guide frames",
                            "add guide", "multi guide", "draft to final"],
            category="WAS Suite/Conditioning",
            description=(
                "Makes a MiniMax H3 run follow any clip at the clip's own size, such as an older render or footage, "
                "with a new seed, model or LoRA. Pins one frame every 17; first and last frames go into MiniMax H3 "
                "Image to Video. For a larger video, use H3 Draft Guide."
            ),
            inputs=[
                io.Conditioning.Input("positive", tooltip="The conditioning from MiniMax H3 Image to Video."),
                io.Latent.Input("latent", tooltip="The new run's empty latent, which sets the size and length."),
                io.Vae.Input("vae", tooltip="The MiniMax H3 video VAE."),
                io.Image.Input("images", tooltip="The clip's frames at any size, frame 0 first, such as a decoded "
                                                 "draft of the same length. Frames smaller than the run come out "
                                                 "soft."),
                io.Int.Input("every", default=1, min=1, max=32,
                             tooltip="Chunks between guides: `1` = every 17 frames; `2` = every 34; `3` = every 51. "
                                     "Fewer guides leave more motion to the model and run faster."),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive", tooltip="The conditioning with the guides added."),
                io.Image.Output(display_name="guides", tooltip="The frames pinned, as the model sees them."),
            ],
        )

    @classmethod
    def execute(cls, positive, latent, vae, images, every=1) -> io.NodeOutput:
        """Pick, resize and pin the frames."""
        import torch
        from comfy.utils import common_upscale

        video = latent["samples"].unbind()[0]
        height, width = int(video.shape[-2]) * 16, int(video.shape[-1]) * 16
        total = int(images.shape[0])
        # The closing chunk is partial and belongs to the last frame.
        picks = list(range(CHUNK * int(every), total - CHUNK, CHUNK * int(every)))
        if not picks:
            raise ValueError(f"{NODE_NAME}: {total} frames leave no chunk start to pin with every at {every}. Lower "
                             "every, or give it a longer clip.")
        frames = []
        for index in picks:
            frame = images[index:index + 1, ..., :3]
            frame = common_upscale(frame.movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
            positive = _core("MiniMaxH3AddGuide").execute(positive=positive, latent=latent, frame_idx=index, vae=vae,
                                                          image=frame).result[0]
            frames.append(frame.cpu())
        logger.info("%s: pinned frames %s at %dx%d.", NODE_NAME, ", ".join(map(str, picks)), width, height)
        return io.NodeOutput(positive, torch.cat(frames))
