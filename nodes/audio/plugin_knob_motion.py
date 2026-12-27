"""A plug-in's knob moved in time with the music."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.audio.plugins import motion
from ...modules.audio.synth.notes import STEPS
from ...modules.compat.types import NOTES, PLUGIN_MOTIONS

REQUIRES = "plugins"


class PluginKnobMotion(io.ComfyNode):
    """A wobble, steps, a ramp or an envelope for one knob."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASPluginKnobMotion",
            display_name="Plugin Knob Motion",
            search_aliases=["WASPluginKnobMotion", "Plugin Knob Motion", "automation", "lfo", "wobble", "dubstep wobble", "filter sweep",
                            "modulation", "envelope follower", "sidechain"],
            category="WAS Suite/Audio/Plugin",
            description=(
                "Move one knob of a plugin in time with the music: a wobble whose speed changes from beat to beat, steps, a slow ramp, "
                "or a rise and fall on every note. Chain several to move several knobs."
            ),
            inputs=[
                io.String.Input("knob", default="Cutoff",
                                tooltip="The knob by its name on the plugin, as `A Filter 1 Cutoff`. Part of a name is enough where only one knob holds it."),
                io.Combo.Input("mode", options=list(motion.MODES), default="wobble",
                               tooltip="`wobble` = back and forth at the speeds in `pattern`; `steps` = jumps between the places in it; `ramp` = once from `low` to `high`; `on every note` = up and down on each note."),
                io.String.Input("pattern", default="1/4 1/8 1/8t 1/16", multiline=True,
                                tooltip="For a `wobble`, its speed at each step: `1/4 1/8 1/8t 1/16`, `t` a triplet, `d` dotted, `.` a rest, `-` carry on. For `steps`, places such as `0.2 0.9 0.5`. It goes round until the end."),
                io.Combo.Input("step", options=list(STEPS), default="1/2",
                               tooltip="How long each word of the pattern lasts: `1/2` = two beats; `1/4` = one; `1/16` = a quarter of one."),
                io.Combo.Input("shape", options=list(motion.SHAPES), default="sine",
                               tooltip="How a `wobble` moves: `sine` = round; `saw down` = opens at once and closes, for plucks; `square` = open and shut."),
                io.Float.Input("low", default=0.15, min=0.0, max=1.0, step=0.01, tooltip="Where the knob rests: `0` = all the way down; `0.15` = nearly closed."),
                io.Float.Input("high", default=0.6, min=0.0, max=1.0, step=0.01, tooltip="Where it goes: `0.6` = well open; `1` = all the way up. Below `low` it moves the other way."),
                io.Float.Input("bpm", default=140.0, min=20.0, max=400.0, step=0.1, round=0.001,
                               tooltip="Beats a minute: `140` = dubstep and trap; `174` = drum and bass. The tempo of the notes is used where they are wired."),
                io.Float.Input("duration", default=16.0, min=0.01, max=1000.0, step=0.01, round=0.0001,
                               tooltip="Seconds it moves for, after which the knob stays: `16` = nine bars at 140. The length of the notes is used where they are wired."),
                io.Float.Input("attack", default=0.01, min=0.0, max=20.0, step=0.005, round=0.0001,
                               tooltip="Seconds each note takes to rise, `on every note`: `0.01` = at once; `0.3` = a swell."),
                io.Float.Input("release", default=0.3, min=0.001, max=20.0, step=0.005, round=0.0001,
                               tooltip="Seconds each note takes to fall, `on every note`: `0.1` = a blip; `0.3` = a pump; `2` = slow."),
                NOTES.Input("notes", optional=True,
                            tooltip="Notes whose tempo and length it takes, and which set it off `on every note`, such as a kick from Synth Drum Pattern."),
                PLUGIN_MOTIONS.Input("motions", optional=True, tooltip="Knobs already moving, from another Plugin Knob Motion."),
            ],
            outputs=[
                PLUGIN_MOTIONS.Output(display_name="motions", tooltip="Every knob moving so far, for Synth Plugin, Audio Plugin or the next Plugin Knob Motion."),
            ],
        )

    @classmethod
    def execute(cls, knob="Cutoff", mode="wobble", pattern="1/4 1/8 1/8t 1/16", step="1/2", shape="sine", low=0.15, high=0.6, bpm=140.0,
                duration=16.0, attack=0.01, release=0.3, notes=None, motions=None) -> io.NodeOutput:
        """Work out how the knob moves.

        Raises:
            ValueError: The pattern could not be read, or ``knob`` is empty.
        """
        from comfy_api.latest import ui

        if not str(knob).strip():
            raise ValueError("name the knob to move, as it is written on the plugin's node")
        if notes is not None:
            bpm, duration = notes.bpm, notes.seconds
        made = (*(motions or ()), (str(knob).strip()[:200], *motion.curve(mode, pattern, step, shape, low, high, bpm, duration, attack, release, notes)))
        return io.NodeOutput(made, ui=ui.PreviewImage(motion.picture(made), cls=cls))
