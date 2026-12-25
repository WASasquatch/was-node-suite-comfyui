"""How loud a song is, as procedural fields."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import BEATS, FIELD


class ProceduralLoudness(io.ComfyNode):
    """Bass, middle, treble and the shape of a song."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralLoudness",
            display_name="Procedural Loudness",
            search_aliases=["WASProceduralLoudness", "Procedural Loudness", "audio reactive", "bass", "treble", "volume", "energy"],
            category="WAS Suite/Procedural/Sound",
            description=(
                "Drive any control from how loud a song is, whole or by bass, middle and treble, and from where it "
                "stands in its bar and its sections."
            ),
            inputs=[
                BEATS.Input("beats", tooltip="A song from Audio Beat Map."),
                io.MultiType.Input(
                    io.Float.Input("amount", default=1.0, min=-1000.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="How far every level rises: `0` = off; `1` = as heard; `2` = doubled. Wire one knob or Float into several blocks to turn them up together, or a mask to limit where."),
                io.MultiType.Input(
                    io.Float.Input("rest", default=0.0, min=-1000.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="What silence answers, as `0`, for every level. Takes a field."),
                io.Float.Input("smooth", default=0.15, min=0.0, max=10.0, step=0.01,
                               tooltip="Seconds a level takes to fall: `0` = twitchy; `0.15` = lively; `1` = gentle."),
                io.MultiType.Input(
                    io.Float.Input("delay", default=0.0, min=-60.0, max=60.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Seconds each place hears it late: `0` = together. Wire Position's `x` to draw the last moments along the canvas."),
                io.Float.Input("start", default=0.0, min=0.0, max=36000.0, step=0.1,
                               tooltip="Where in the song the clip begins, in seconds: `0` = the start of the beat map."),
            ],
            outputs=[
                FIELD.Output(display_name="loudness", tooltip="The whole song's level, 0 to 1."),
                FIELD.Output(display_name="low", tooltip="Bass, 0 to 1."),
                FIELD.Output(display_name="mid", tooltip="Voices and most instruments, 0 to 1."),
                FIELD.Output(display_name="high", tooltip="Cymbals and breath, 0 to 1."),
                FIELD.Output(display_name="bar", tooltip="0 at the start of each bar, rising to 1 at its end."),
                FIELD.Output(display_name="section", tooltip="A steady value for each part of the song, the same when a chorus returns."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, beats, amount=1.0, rest=0.0, smooth=0.15, delay=0.0, start=0.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, sound

        keep(cls, beats=beats, amount=amount, rest=rest, smooth=smooth, delay=delay, start=start)
        made = sound.levels(beats, core.as_field(delay), start, smooth)
        ends = core.as_field(amount), core.as_field(rest)
        return io.NodeOutput(*(sound.scaled(made[name], *ends) for name in ("loudness", "low", "mid", "high")),
                             made["bar"], made["section"])
