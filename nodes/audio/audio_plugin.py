"""Sound put through an installed VST3 or CLAP effect."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.audio import clip
from ...modules.audio.synth import serve
from ...modules.compat.types import PLUGIN_MOTIONS
from ...modules.interface.audio_sides import before_after

REQUIRES = "plugins"

#: What the menu says when no plug-in was found.
NOTHING = "no audio plugins found"


def options(instrument: bool) -> list[str]:
    """The menu's entries, or ``[NOTHING]`` when there are none."""
    from ...modules.audio.plugins import catalogue

    return catalogue.labels(instrument) or [NOTHING]


class AudioPlugin(io.ComfyNode):
    """Run a clip through an effect plug-in."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASAudioPlugin",
            display_name="Audio Plugin",
            search_aliases=["WASAudioPlugin", "Audio Plugin", "vst", "vst3", "clap", "vst effect", "plugin host", "mastering", "ott",
                            "audio effect"],
            category="WAS Suite/Audio/Plugin",
            description=(
                "Put a clip through a VST3 or CLAP effect installed on this machine, with its own knobs on the node and the clip "
                "before and after."
            ),
            is_output_node=True,
            inputs=[
                io.Audio.Input("audio", tooltip="The clip to change."),
                io.Combo.Input("plugin", options=options(False),
                               tooltip="An effect installed on this machine, as `Surge XT Effects (VST3)`. docs/AUDIO_PLUGINS.md lists the folders that are looked in."),
                io.String.Input("preset", default="",
                                tooltip="One of the plugin's own sounds by name, as `Basses/Sub 1`, picked from the list on the node. Empty = the sound it starts with. A .vstpreset or .fxp file in ComfyUI's input folder works too."),
                io.String.Input("knobs", default="", advanced=True,
                                tooltip="The knobs turned on the node, as `{\"12\": 0.5}`: each knob's number and its place from 0 to 1. The panel writes this. Empty = every knob as the preset has it."),
                PLUGIN_MOTIONS.Input("motions", optional=True, tooltip="Knobs that move by themselves, from Plugin Knob Motion."),
                io.Float.Input("bpm", default=120.0, min=20.0, max=400.0, step=0.1, round=0.001,
                               tooltip="Beats a minute the plugin's own rhythms follow, such as an echo in time: `120` = two beats a second."),
                io.Float.Input("tail", default=0.0, min=0.0, max=60.0, step=0.1, round=0.001,
                               tooltip="Seconds added for it to ring on: `0` = as long as the clip; `3` = room for a reverb to die away."),
                io.Float.Input("mix", default=1.0, min=0.0, max=1.0, step=0.01,
                               tooltip="How much of the plugin is heard: `0` = the clip unchanged; `0.5` = half and half; `1` = the plugin alone."),
                io.Float.Input("output_db", default=0.0, min=-60.0, max=24.0, step=0.1, round=0.01,
                               tooltip="Decibels added to the result: `0` = as the plugin answers; `-6` = half as loud."),
            ],
            outputs=[io.Audio.Output(display_name="audio", tooltip="The changed clip, in stereo.")],
        )

    @classmethod
    def execute(cls, audio, plugin, preset="", knobs="", motions=None, bpm=120.0, tail=0.0, mix=1.0, output_db=0.0) -> io.NodeOutput:
        """Run every clip of the batch through the plug-in.

        Raises:
            PluginError: The plug-in is not installed, is no effect, or failed.
        """
        import torch

        from ...modules.audio.plugins import service

        before, rate = clip.waveform_of(audio), clip.rate_of(audio)
        dry = clip.with_channels(before, 2)
        added = clip.samples_at(tail, rate)
        clip.check_size(int(dry.shape[0]), 2, int(dry.shape[2]) + added, "tail")
        dry = torch.nn.functional.pad(dry, (0, added))
        made, facts = [], {}
        for each in dry:
            sound, facts = service.played(plugin, preset, knobs, rate, bpm, each.shape[-1] / rate, sound=each, moves=motions or (),
                                          step=serve.sharing())
            made.append(sound[:, :each.shape[-1]])
        after = (dry * (1 - mix) + torch.stack(made) * mix) * 10 ** (output_db / 20)
        return io.NodeOutput(clip.make(after, rate), ui=before_after(before, rate, after, rate, {"plugin": facts}))
