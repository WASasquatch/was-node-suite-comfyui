"""Steers a full-size MiniMax H3 run onto a small draft without enlarging the draft's look."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log
from ...modules.latent import h3_native_guides

logger = log.get_logger("nodes.h3_draft_guide")

NODE_NAME = "H3 Draft Guide"

STAGED = "sharp, then exact"
FRAMES = "single frames"
WHOLE = "whole draft"

#: Conditioning level of frames enlarged for placement.
CLEAN = 0.999


class H3DraftGuide(io.ComfyNode):
    """MiniMax H3 model and conditioning steered by a small draft of the same video."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3DraftGuide",
            display_name=NODE_NAME,
            search_aliases=["WASH3DraftGuide", NODE_NAME, "draft to final", "draft upscale", "video upscale",
                            "2x video", "hires fix", "low resolution guide", "native size guide", "keyframes"],
            category="WAS Suite/Conditioning",
            description=(
                "Redraws a small MiniMax H3 draft as a larger video of the same shot, sampled from pure noise with no "
                "upscale model. The draft's own latent sets a sharp look on the first steps, then its enlarged frames "
                "place everything where the draft has it."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The MiniMax H3 model for the new run, from H3 Load Draft State."),
                io.Conditioning.Input("positive", tooltip="The conditioning from MiniMax H3 Image to Video, with no "
                                                          "first or last frame."),
                io.Latent.Input("latent", tooltip="The new run's empty latent, which sets the size and length."),
                io.Latent.Input("draft", tooltip="The finished draft's latent, as H3 Load Draft State gives."),
                io.Vae.Input("vae", tooltip="The MiniMax H3 video VAE."),
                io.Combo.Input("pin", options=[STAGED, FRAMES, WHOLE], default=STAGED,
                               tooltip="`sharp, then exact` = the draft's look, then its exact placement; `single "
                                       "frames` = one frame per 17 at the draft's size, looser; `whole draft` = every "
                                       "frame at the draft's size."),
                io.Float.Input("strength", default=0.7, min=0.0, max=1.0, step=0.01,
                               tooltip="How finished the model takes the draft's own-size frames to be: `0.7` = "
                                       "default; near `1.0` repeats objects."),
                io.Float.Input("switch_sigma", default=0.975, min=0.0, max=1.0, step=0.001,
                               tooltip="With `sharp, then exact`: the noise level at which placement takes over. "
                                       "`0.975` = after step 6 of 24 on shift 12; `0.95` = later; above `0.985` "
                                       "turns the picture soft."),
                io.Boolean.Input("even_sharpness", default=True,
                                 tooltip="With `sharp, then exact`: two model calls per placement step on staggered "
                                         "frames, so pinned frames are as sharp as the rest. Off = one call, with a "
                                         "soft frame every 17."),
            ],
            outputs=[
                io.Model.Output(display_name="model", tooltip="The model, reading the draft's guides."),
                io.Conditioning.Output(display_name="positive", tooltip="The conditioning with the draft pinned."),
            ],
        )

    @classmethod
    def execute(cls, model, positive, latent, draft, vae, pin=STAGED, strength=0.7, switch_sigma=0.975,
                even_sharpness=True) -> io.NodeOutput:
        """Pin the draft and patch the model to read it."""
        import node_helpers

        from ...modules.latent.h3_conditioning import KEYFRAME_CLEAN, held

        def video(samples):
            return samples.unbind()[0] if getattr(samples, "is_nested", False) else samples

        target, guide = video(latent["samples"]), video(draft["samples"])
        h3_native_guides.check(guide, target, NODE_NAME)
        rows = int(target.shape[2])
        kept = list(positive[0][1].get("minimax_keyframes", [])) if positive else []
        native = h3_native_guides.blocks(guide, rows, pin == WHOLE)
        staging = None
        if pin == STAGED:
            first, second = cls._placement(vae, guide[:1, :, :rows], target)
            staging = h3_native_guides.Staging(native, KEYFRAME_CLEAN * float(strength), first,
                                               second if even_sharpness else None, float(switch_sigma))
            positive = node_helpers.conditioning_set_values(
                positive, {"minimax_keyframes": kept + first, "minimax_visual_cond_noise_aug": CLEAN})
        else:
            positive = held(node_helpers.conditioning_set_values(positive, {"minimax_keyframes": kept + native}),
                            strength)
        logger.info("%s: %s, %dx%d over %dx%d, strength %.2f, switch %.3f.", NODE_NAME, pin, guide.shape[-1] * 16,
                    guide.shape[-2] * 16, target.shape[-1] * 16, target.shape[-2] * 16, float(strength),
                    float(switch_sigma))
        return io.NodeOutput(h3_native_guides.patched(model, staging), positive)

    @classmethod
    def _placement(cls, vae, guide, target) -> tuple:
        """The draft's frames at the run's size, as two staggered sets of keyframe entries."""
        from comfy.utils import common_upscale

        frames = vae.decode(guide)
        frames = frames.reshape(-1, *frames.shape[-3:])[..., :3]
        height, width = int(target.shape[-2]) * 16, int(target.shape[-1]) * 16

        def entry(index):
            frame = common_upscale(frames[index:index + 1].movedim(-1, 1), width, height, "bilinear", "center")
            return {"resolved_frame_index": index, "latent": vae.encode(frame.movedim(1, -1)),
                    h3_native_guides.MARK: True}

        sets = h3_native_guides.placement_frames(int(frames.shape[0]), int(target.shape[2]))
        logger.info("%s: placement frames %s and %s.", NODE_NAME, *(", ".join(map(str, s)) for s in sets))
        return tuple([entry(index) for index in chosen] for chosen in sets)
