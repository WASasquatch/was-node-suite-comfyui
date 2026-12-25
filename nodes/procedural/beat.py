"""The beats and drum hits of a song as procedural fields."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import BEAT_KEYS, BEATS, FIELD


class ProceduralBeat(io.ComfyNode):
    """A pulse on every kick, snare, beat or chosen key."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralBeat",
            display_name="Procedural Beat",
            search_aliases=["WASProceduralBeat", "Procedural Beat", "audio reactive", "music", "kick", "drums", "beat sync"],
            category="WAS Suite/Procedural/Sound",
            description=(
                "Drive any control from a song's beats or drum hits. Wire a distance into `delay` and every hit "
                "spreads across the picture as a ripple."
            ),
            inputs=[
                io.MultiType.Input("beats", [BEATS, BEAT_KEYS], tooltip="A song from Audio Beat Map, or the moments chosen by Beat Keys."),
                io.Combo.Input(
                    "listen", options=["beats", "downbeats", "kick", "snare", "hi-hat", "percussion", "notes"], default="kick",
                    tooltip="What sets it off: `beats` = the steady count; `downbeats` = the first of each bar; `kick`, `snare`, `hi-hat` = the drums. Beat Keys ignore it."),
                io.MultiType.Input(
                    io.Float.Input("amount", default=1.0, min=-1000.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="How far `pulse` jumps on a hit: `0` = off; `1` = as heard; `2` = doubled. Wire one knob or Float into several blocks to turn them up together, or a mask to limit where."),
                io.MultiType.Input(
                    io.Float.Input("rest", default=0.0, min=-1000.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="What `pulse` answers between hits: `0` = nothing; `0.3` = never fully gone. Takes a field."),
                io.Float.Input("fall", default=0.35, min=0.01, max=30.0, step=0.01,
                               tooltip="Seconds `pulse` takes to die away: `0.1` = a flash; `0.35` = a punch; `2` = a swell."),
                io.MultiType.Input(
                    io.Float.Input("delay", default=0.0, min=-60.0, max=60.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Seconds each place hears it late: `0` = together. Wire Position's `distance` for ripples, or Attribute's `random` for a loose crowd."),
                io.Float.Input("sensitivity", default=0.0, min=0.0, max=1.0, step=0.01,
                               tooltip="Softest hit heard: `0` = all; `0.5` = only the hard ones."),
                io.Float.Input("start", default=0.0, min=0.0, max=36000.0, step=0.1,
                               tooltip="Where in the song the clip begins, in seconds: `0` = the start of the beat map."),
            ],
            outputs=[
                FIELD.Output(display_name="pulse", tooltip="Jumps by `amount` on a hit, less for a soft one, then falls back to `rest`."),
                FIELD.Output(display_name="since", tooltip="Seconds since the last hit, for rings that grow from it."),
                FIELD.Output(display_name="phase", tooltip="0 at each hit, rising to 1 at the next, for moves that land on time."),
                FIELD.Output(display_name="count", tooltip="Hits so far, to turn, step or change colour on each."),
                FIELD.Output(display_name="strength", tooltip="How hard the last hit was, 0 to 1."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, beats, listen="kick", amount=1.0, rest=0.0, fall=0.35, delay=0.0, sensitivity=0.0,
                start=0.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, sound

        keep(cls, beats=beats, listen=listen, amount=amount, rest=rest, fall=fall, delay=delay,
             sensitivity=sensitivity, start=start)
        made = sound.beat(beats, listen, fall, core.as_field(delay), start, sensitivity)
        pulse = sound.scaled(made["pulse"], core.as_field(amount), core.as_field(rest))
        return io.NodeOutput(pulse, made["since"], made["phase"], made["count"], made["strength"])
