"""An A and B mixer for procedural looks."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralMixer(io.ComfyNode):
    """One look turned into another."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralMixer",
            display_name="Procedural Mixer",
            search_aliases=["WASProceduralMixer", "Procedural Mixer", "a/b", "crossfade", "transition", "wipe", "switch"],
            category="WAS Suite/Procedural/Flow",
            description=(
                "Turn look A into look B with one control: dissolve, wipe through any picture or noise, or switch. "
                "Drive it from a curve, a cue or a beat; the side that does not show is not worked out."
            ),
            inputs=[
                io.MultiType.Input("a", [FIELD, io.Image, io.Mask], tooltip="Shown while `amount` is 0."),
                io.MultiType.Input("b", [FIELD, io.Image, io.Mask], tooltip="Shown while `amount` is 1."),
                io.MultiType.Input(
                    io.Float.Input("amount", default=0.0, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Where between them it stands: `0` = A; `0.5` = halfway; `1` = B. Takes a field, such as Procedural Cue or a Timeline knob."),
                io.Combo.Input("way", options=["dissolve", "wipe", "cut"], default="dissolve",
                               tooltip="`dissolve` = one fades into the other; `wipe` = B spreads in where `mask` is brightest first, or from the left; `cut` = a switch at 0.5."),
                io.Float.Input("softness", default=0.2, min=0.0, max=1.0, step=0.01,
                               tooltip="Edge of a wipe: `0` = hard; `0.2` = soft; `1` = almost a dissolve."),
                io.MultiType.Input("mask", [FIELD, io.Mask, io.Image], optional=True,
                                   tooltip="Where B may show. For a wipe, the order it arrives in: noise dissolves in patches, depth sweeps near to far; unwired = left to right."),
            ],
            outputs=[FIELD.Output(display_name="field", tooltip="The mix, of the same kind as what was wired.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, a, b, amount=0.0, way="dissolve", softness=0.2, mask=None) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.timeline import crossfade

        keep(cls, a=a, b=b, amount=amount, way=way, softness=softness, mask=mask)
        return io.NodeOutput(crossfade(core.as_field(a), core.as_field(b), core.as_field(amount),
                                       None if mask is None else core.as_field(mask), way, softness))
