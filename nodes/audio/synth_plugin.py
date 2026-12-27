"""Notes played by an installed VST3 or CLAP instrument."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.audio import clip
from ...modules.audio.synth import serve
from ...modules.compat.types import NOTES, PLUGIN_MOTIONS
from ...modules.interface.audio_sides import figures, panel_ui

REQUIRES = "plugins"

#: What the menu says when no plug-in was found.
NOTHING = "no audio plugins found"


def options(instrument: bool) -> list[str]:
    """The menu's entries, or ``[NOTHING]`` when there are none."""
    from ...modules.audio.plugins import catalogue

    return catalogue.labels(instrument) or [NOTHING]


class SynthPlugin(io.ComfyNode):
    """Play notes on an instrument plug-in."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSynthPlugin",
            display_name="Synth Plugin",
            search_aliases=["WASSynthPlugin", "Synth Plugin", "vst", "vst3", "vsti", "clap", "virtual instrument", "software synth", "surge",
                            "vital", "serum", "dubstep", "plugin host"],
            category="WAS Suite/Audio/Plugin",
            description=(
                "Play notes on a VST3 or CLAP instrument installed on this machine, with its own sounds and knobs on the node."
            ),
            is_output_node=True,
            inputs=[
                NOTES.Input("notes", tooltip="What is played, from Synth Notes, MIDI Load or Synth Notes from Beats. Their tempo drives the plugin's own rhythms."),
                io.Combo.Input("plugin", options=options(True),
                               tooltip="An instrument installed on this machine, as `Surge XT (VST3)`. docs/AUDIO_PLUGINS.md lists the folders that are looked in."),
                io.String.Input("preset", default="",
                                tooltip="One of the plugin's own sounds by name, as `Basses/Sub 1`, picked from the list on the node. Empty = the sound it starts with. A .vstpreset or .fxp file in ComfyUI's input folder works too."),
                io.String.Input("knobs", default="", advanced=True,
                                tooltip="The knobs turned on the node, as `{\"12\": 0.5}`: each knob's number and its place from 0 to 1. The panel writes this. Empty = every knob as the preset has it."),
                PLUGIN_MOTIONS.Input("motions", optional=True, tooltip="Knobs that move by themselves, from Plugin Knob Motion."),
                io.Float.Input("tail", default=2.0, min=0.0, max=60.0, step=0.1, round=0.001,
                               tooltip="Seconds it is left to ring on after the last beat: `0` = stops on the beat; `2` = natural; `10` = a long echo."),
                io.Float.Input("volume_db", default=0.0, min=-60.0, max=24.0, step=0.1, round=0.01,
                               tooltip="Decibels added: `0` = as the plugin plays it; `-6` = half as loud. The whole is turned down where it would pass full level."),
                io.Combo.Input("sample_rate", options=["48000", "44100", "96000"], default="48000", advanced=True,
                               tooltip="Samples a second: `48000` = video; `44100` = music."),
            ],
            outputs=[
                io.Audio.Output(display_name="audio", tooltip="What the plugin played, in stereo."),
                io.Float.Output(display_name="duration", tooltip="Seconds the sound lasts."),
            ],
        )

    @classmethod
    def execute(cls, notes, plugin, preset="", knobs="", motions=None, tail=2.0, volume_db=0.0, sample_rate="48000") -> io.NodeOutput:
        """Play the notes.

        Raises:
            PluginError: The plug-in is not installed, is no instrument, or failed.
        """
        from ...modules.audio.plugins import service

        rate = int(sample_rate)
        sound, facts = service.played(plugin, preset, knobs, rate, notes.bpm, notes.seconds + tail, score=notes, moves=motions or (),
                                      step=serve.sharing())
        wave, level = serve.finished(sound, volume_db)
        return io.NodeOutput(clip.make(wave, rate), clip.duration(wave, rate),
                             ui=panel_ui([("out", wave, rate)], {"out": figures(wave, rate), "plugin": {**facts, **level}}))
