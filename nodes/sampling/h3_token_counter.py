"""Count the tokens of a MiniMax H3 run."""

from __future__ import annotations

from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker

from ...modules import log
from ...modules.sampling import h3_tokens as tokens

logger = log.get_logger("nodes.h3_token_counter")

NODE_NAME = "H3 Token Counter"

#: Shown on a node reading the negative output while no negative prompt is wired in.
UNWIRED = "wire a negative prompt into H3 Token Counter to pass it on"


class H3TokenCounter(io.ComfyNode):
    """Count the sequence MiniMax H3 samples and hand its model, prompts and latent on."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3TokenCounter",
            display_name=NODE_NAME,
            search_aliases=[
                "WASH3TokenCounter", NODE_NAME,
                "token count",
                "sequence length",
                "minimax h3",
                "h3 image",
                "vram",
                "memory",
            ],
            category="WAS Suite/Sampling",
            description=(
                "Count the tokens a MiniMax H3 run attends over before it samples, split into "
                "text, keyframes, references, sound and video, with the memory one copy of them "
                "takes. It sits before the sampler and hands the model, prompts and latent on, "
                "then shows the tokens in use at every step and the memory a pass took."
            ),
            is_output_node=True,
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="The MiniMax H3 or H3 Image model, after any LoRA or patch.",
                ),
                io.Conditioning.Input(
                    "positive",
                    tooltip=(
                        "The positive prompt the sampler takes. Its text, keyframes and "
                        "references are all counted."
                    ),
                ),
                io.Latent.Input(
                    "latent",
                    tooltip=(
                        "The latent the sampler takes: MiniMax H3's video and sound pair, or an "
                        "H3 Image latent."
                    ),
                ),
                io.Conditioning.Input(
                    "negative",
                    optional=True,
                    tooltip=(
                        "The negative prompt, counted as a pass of its own. Unwired = the "
                        "positive prompt alone."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(
                    display_name="model",
                    tooltip=(
                        "The same model, reporting to this node while it samples. Connect it to "
                        "the sampler or guider."
                    ),
                ),
                io.Conditioning.Output(
                    display_name="positive",
                    tooltip="The positive prompt, unchanged.",
                ),
                io.Latent.Output(
                    display_name="latent",
                    tooltip="The latent, unchanged.",
                ),
                io.Conditioning.Output(
                    display_name="negative",
                    tooltip="The negative prompt, unchanged. Blocked while none is wired in.",
                ),
                io.Int.Output(
                    display_name="tokens",
                    tooltip="Tokens in the longest pass, positive or negative.",
                ),
                io.String.Output(
                    display_name="breakdown",
                    tooltip=(
                        "The count as text, one line per part: total, text, references, sound, "
                        "video and the size of one copy."
                    ),
                ),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model, positive, latent, negative=None) -> io.NodeOutput:
        """Count the run, publish the count and hand everything on.

        Args:
            model: The MiniMax H3 model.
            positive: The positive prompt.
            latent: The latent the sampler takes.
            negative: The negative prompt, or None.

        Returns:
            The reporting model, the positive prompt, the latent and the negative prompt as
            given, the tokens of the longest pass and the breakdown as text.

        Raises:
            ValueError: The latent is not an H3 latent, a prompt is empty, or the model is not
                a MiniMax H3 model.
        """
        counted = tokens.count(latent, positive)
        longest = tokens.largest(counted)
        meter = tokens.Meter(
            node_id=cls.hidden.unique_id,
            planned=longest,
            width=tokens.width_of(model),
            positive=longest.total,
            entries=len(counted),
        )
        if negative is not None:
            against = tokens.largest(tokens.count(latent, negative))
            meter.negative = against.total
            if against.total > longest.total:
                meter.planned = against
        patched = tokens.apply(model, meter)
        tokens.publish(meter)
        logger.info(
            "%s: %d tokens, %s a copy", NODE_NAME, meter.planned.total,
            tokens.readable(meter.width.of(meter.planned.total)),
        )
        return io.NodeOutput(
            patched, positive, latent,
            negative if negative is not None else ExecutionBlocker(UNWIRED),
            meter.planned.total, tokens.breakdown(meter),
        )
