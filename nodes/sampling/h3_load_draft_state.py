"""Replays a saved MiniMax H3 draft state in a full-schedule run."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log
from ...modules.sampling import h3_draft_state

logger = log.get_logger("nodes.h3_load_draft_state")

NODE_NAME = "H3 Load Draft State"


class H3LoadDraftState(io.ComfyNode):
    """A model and noise that steer a full-schedule run onto a saved draft's video."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3LoadDraftState",
            display_name=NODE_NAME,
            search_aliases=["WASH3LoadDraftState", NODE_NAME, "draft state", "load draft", "draft transplant",
                            "preview to final", "draft to final"],
            category="WAS Suite/Sampling",
            description=(
                "Reproduces a saved MiniMax H3 draft in a full-schedule run of the same prompt, from pure noise. Gives "
                "the draft's starting noise and holds the run to the draft's clean estimates on its first steps. For "
                "a larger video, set hold_steps to 0 and add H3 Draft Guide."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The final model, such as the plain transformer with its LoRAs."),
                io.Combo.Input("state", options=h3_draft_state.state_files() or ["none"],
                               tooltip="A file from output/h3_draft_states written by H3 Save Draft State."),
                io.Int.Input("hold_steps", default=2, min=0, max=64,
                             tooltip="Draft steps whose estimates are held: `0` = off, for a larger video "
                                     "with H3 Draft Guide; `2` = default; more keeps more of the draft."),
                io.Combo.Input("hold", options=list(h3_draft_state.HOLDS), default="full",
                               tooltip="`full` = the draft's whole estimate; `layout` = its broad shapes and "
                                       "motion, fine detail drawn by this run."),
                io.Int.Input("layout_size", default=64, min=16, max=1024, step=16,
                             tooltip="With `layout`: shapes broader than this many pixels are held, as `64`; "
                                     "`32` holds more."),
                io.Combo.Input("sound", options=list(h3_draft_state.SOUNDS), default="hold",
                               tooltip="`hold` = the draft's sound on the held steps; `free` = this run makes "
                                       "the sound, led by the video."),
                io.Int.Input("layout_steps", default=0, min=0, max=64,
                             tooltip="Draft steps, counted from the start, the broad shapes stay held after `hold_steps`, "
                                     "easing to nothing: `0` = none; `4` with `hold_steps` 2 = two more steps."),
            ],
            outputs=[
                io.Model.Output(display_name="model", tooltip="The final model, held to the draft."),
                io.Noise.Output(display_name="noise", tooltip="The draft's starting noise, for the sampler's noise "
                                                              "socket in place of RandomNoise."),
                io.Latent.Output(display_name="latent", tooltip="The finished draft with its sound, at the draft's "
                                                                "size, for H3 Draft Guide or a decode."),
            ],
        )

    @classmethod
    def execute(cls, model, state, hold_steps=2, hold="full", layout_size=64, sound="hold",
                layout_steps=0) -> io.NodeOutput:
        """Load the state and attach the hold."""
        loaded = h3_draft_state.read(state)
        format_ = getattr(getattr(model, "model", None), "latent_format", None)
        ratio = int(getattr(format_, "spacial_downscale_ratio", 16) or 16)
        holder = h3_draft_state.Hold(loaded, state, int(hold_steps), hold, max(1.0, layout_size / ratio), sound,
                                     NODE_NAME, int(layout_steps))
        patched = model.clone()
        if holder.layout_steps > 0:
            patched.set_model_sampler_post_cfg_function(holder.hook)
        logger.info("%s: %s, %d draft steps, holding %d (%s) to sigma %.4f, layout to %.4f, sound %s.", NODE_NAME,
                    state, len(loaded["sigmas"]), holder.steps, hold, holder.release, holder.layout_release, sound)
        return io.NodeOutput(patched, h3_draft_state.StoredNoise(loaded, state, NODE_NAME),
                             h3_draft_state.finished_latent(loaded))

    @classmethod
    def fingerprint_inputs(cls, state, **kwargs):
        """The state file's change time, so a rewritten file reloads."""
        import os

        try:
            return os.path.getmtime(os.path.join(h3_draft_state.state_folder(), os.path.basename(state)))
        except OSError:
            return state
