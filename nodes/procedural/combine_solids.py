"""Two solids joined, cut or overlapped."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralCombineSolids(io.ComfyNode):
    """Two distance fields as one."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralCombineSolids",
            display_name="Procedural Combine Solids",
            search_aliases=["WASProceduralCombineSolids", "Procedural Combine Solids", "boolean", "union", "subtract", "intersect", "metaballs", "smooth union", "melt"],
            category="WAS Suite/Procedural/Space",
            description=(
                "Join two solids, cut one out of the other or keep where they meet, with an edge that can melt from "
                "sharp to liquid. The distance from Procedural Shape Field, overlapped with a slab, makes solid 3D "
                "letters."
            ),
            inputs=[
                io.MultiType.Input("a", [FIELD],
                                   tooltip="The first solid: Procedural Solid, Shape Field `distance`, noise or a formula."),
                io.MultiType.Input("b", [FIELD],
                                   tooltip="The second solid."),
                io.Combo.Input("how", options=["join", "cut", "overlap"], default="join",
                               tooltip="`join` = both; `cut` = the first with the second taken out; `overlap` = only where both are."),
                io.MultiType.Input(
                    io.Float.Input("softness", default=0.0, min=0.0, max=100.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights they melt together over: `0` = a hard crease; `0.2` = liquid. Takes a field."),
            ],
            outputs=[
                FIELD.Output(display_name="solid", tooltip="The two as one solid."),
                FIELD.Output(display_name="share", tooltip="0 on the first and 1 on the second, melting between, to paint each differently."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, a, b, how="join", softness=0.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.space import joined

        keep(cls, a=a, b=b, softness=softness)
        return io.NodeOutput(*joined(a, b, how, core.as_field(softness)))
