"""The pitches of a sound spread along a procedural field."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralSpectrum(io.ComfyNode):
    """How loud each pitch is, laid out over any field."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralSpectrum",
            display_name="Procedural Spectrum",
            search_aliases=["WASProceduralSpectrum", "Procedural Spectrum", "equalizer", "visualizer", "fft", "frequency", "audio reactive"],
            category="WAS Suite/Procedural/Sound",
            description=(
                "Spread the pitches of a sound along any field, low to high: across the canvas for bars, round a "
                "centre for a ring, or over a crowd of points so each answers its own note."
            ),
            inputs=[
                io.Audio.Input("audio", tooltip="The sound."),
                io.MultiType.Input("across", [FIELD, io.Image, io.Mask],
                                   tooltip="Which pitch each place reads: 0 the lowest, 1 the highest, such as Position's `angle` or Attribute's `random`."),
                io.MultiType.Input(
                    io.Float.Input("amount", default=1.0, min=-1000.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="How far the level rises: `0` = off; `1` = as heard; `2` = doubled. Wire one knob or Float into several blocks to turn them up together, or a mask to limit where."),
                io.MultiType.Input(
                    io.Float.Input("rest", default=0.0, min=-1000.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="What a silent pitch answers, as `0`. Takes a field."),
                io.Int.Input("bands", default=64, min=2, max=512, tooltip="Pitches told apart: `16` = broad; `64` = bars; `256` = a fine curve."),
                io.Float.Input("low", default=40.0, min=10.0, max=20000.0, step=10.0, tooltip="The lowest pitch in hertz, as `40` for deep bass."),
                io.Float.Input("high", default=12000.0, min=20.0, max=24000.0, step=100.0, tooltip="The highest pitch in hertz, as `12000`."),
                io.Float.Input("smooth", default=0.2, min=0.0, max=10.0, step=0.01, tooltip="Seconds a pitch takes to fall: `0` = twitchy; `0.2` = lively; `1` = trails."),
                io.MultiType.Input(
                    io.Float.Input("delay", default=0.0, min=-60.0, max=60.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Seconds each place hears it late: `0` = together. Wire a distance and the sound travels outward."),
                io.Float.Input("start", default=0.0, min=0.0, max=36000.0, step=0.1, tooltip="Where in the sound the clip begins, in seconds, as `0`."),
            ],
            outputs=[FIELD.Output(display_name="level", tooltip="How loud that pitch is there, 0 to 1.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, audio, across, amount=1.0, rest=0.0, bands=64, low=40.0, high=12000.0, smooth=0.2, delay=0.0, start=0.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.media.beats import mono
        from ...modules.procedural import core, sound

        keep(cls, audio=audio, across=across, amount=amount, rest=rest, bands=bands, low=low, high=high, smooth=smooth, delay=delay,
             start=start)
        if high <= low:
            raise ValueError(f"Procedural Spectrum was given a highest pitch of {high:g} Hz and a lowest of {low:g} Hz. "
                             f"Raise `high` above `low`")
        samples, rate = mono(audio)
        level = sound.spectrum(samples, rate, core.as_field(across), core.as_field(delay), start, bands, low, high,
                               smooth)
        return io.NodeOutput(sound.scaled(level, core.as_field(amount), core.as_field(rest)))
