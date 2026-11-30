"""Join separately encoded sections of a MiniMax H3 prompt."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.latent import h3_parts

NODE_NAME = "Conditioning Stem Join"


class ConditioningStemJoin(io.ComfyNode):
    """Add one encoded prompt section after another."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASConditioningStemJoin",
            display_name=NODE_NAME,
            search_aliases=[
                "WASConditioningStemJoin", NODE_NAME,
                "conditioning concat",
                "prompt sections",
                "prompt parts",
                "minimax h3",
                "ref2va",
            ],
            category="WAS Suite/Conditioning/Stems",
            description=(
                "Build a MiniMax H3 prompt from sections encoded on their own, such as a subject, a "
                "scene and a soundscape, by adding one after another. A section encoded once is "
                "reused across prompts without encoding it again. Chain one node per section, in "
                "the order the prompt reads."
            ),
            inputs=[
                io.Conditioning.Input(
                    "conditioning",
                    tooltip=(
                        "The prompt so far: the first section, from the MiniMax H3 encode node "
                        "that carries the references and makes the latent, Load "
                        "Conditioning Stem or another Conditioning Stem Join."
                    ),
                ),
                io.Conditioning.Input(
                    "section",
                    tooltip=(
                        "The section that reads next, such as `overall_soundscape: ...` encoded "
                        "by CLIP Text Encode, or a stem from Load Conditioning Stem."
                    ),
                ),
            ],
            outputs=[
                io.Conditioning.Output(
                    display_name="conditioning",
                    tooltip="Both sections as one prompt, for the next join, a guider or a sampler.",
                ),
                io.String.Output(
                    display_name="report",
                    tooltip="Tokens in each side and in the joined prompt, as `1840 + 96 = 1936 tokens`.",
                ),
            ],
        )

    @classmethod
    def execute(cls, conditioning, section) -> io.NodeOutput:
        """Join the two.

        Raises:
            ValueError: Either is empty, or they come from different text encoders.
        """
        joined = h3_parts.join(conditioning, section)
        report = (f"{h3_parts.tokens(conditioning)} + {h3_parts.tokens(section)} = "
                  f"{h3_parts.tokens(joined)} tokens")
        return io.NodeOutput(joined, report)
