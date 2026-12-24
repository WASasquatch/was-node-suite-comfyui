"""Records a MiniMax H3 draft's state for a later full-schedule run."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.sampling import h3_draft_state

NODE_NAME = "H3 Save Draft State"


class H3SaveDraftState(io.ComfyNode):
    """A model that writes its sampling run's draft state to a file."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3SaveDraftState",
            display_name=NODE_NAME,
            search_aliases=["WASH3SaveDraftState", NODE_NAME, "draft state", "save draft", "draft transplant",
                            "preview to final", "cache draft"],
            category="WAS Suite/Sampling",
            description=(
                "Saves what decided a few-step MiniMax H3 draft, its starting noise and each step's clean estimate, "
                "to a file in output/h3_draft_states when the draft's sampler finishes. H3 Load Draft State "
                "replays it in a full-schedule run of the same prompt."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The draft's model, such as H3 PTD Patch's model."),
                io.String.Input("filename_prefix", default="draft",
                                tooltip="Name of the state file, numbered: `draft` = draft_00001_.safetensors."),
            ],
            outputs=[io.Model.Output(display_name="model", tooltip="The model, recording when it samples.")],
        )

    @classmethod
    def execute(cls, model, filename_prefix="draft") -> io.NodeOutput:
        """Attach the recorder."""
        import comfy.patcher_extension

        recorder = h3_draft_state.Recorder(str(filename_prefix), NODE_NAME)
        patched = model.clone()
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, h3_draft_state.KEY,
                                     recorder.wrapper)
        patched.set_model_sampler_post_cfg_function(recorder.hook)
        return io.NodeOutput(patched)
