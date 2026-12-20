"""A song's beat map: beats, downbeats, meter, tempo, drum hits, sections and loudness, for timing a video to it."""

from __future__ import annotations

from comfy_api.latest import io, ui

from ...modules.compat.types import BEATS
from ...modules.media import beats as beat_analysis


class AudioBeats(io.ComfyNode):
    """Map a song's beats, drum hits and sections at a video frame rate."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASAudioBeats",
            display_name="Audio Beat Map",
            search_aliases=[
                "WASAudioBeats",
                "Audio Beat Map",
                "Audio Beats",
                "beat detection",
                "beat this",
                "downbeat",
                "tempo",
                "bpm",
                "drum hits",
                "kick snare hi-hat",
                "song sections",
                "audio reactive",
                "music video",
                "osu",
            ],
            category="WAS Suite/Animation",
            description=(
                "Map a song for keying a video to it: its beats and bar lines, meter and tempo, kick, snare "
                "and hi-hat hits, note starts, and the sections it moves through, with its drops. Feed the "
                "map to Beat Keys to pick the moments a video lands on. The strip shows sections, loudness, "
                "beats, bar lines and one lane per drum."
            ),
            inputs=[
                io.Audio.Input("audio", tooltip="The song, from Load Audio."),
                io.Float.Input(
                    "fps",
                    default=24.0,
                    min=1.0,
                    max=240.0,
                    step=0.001,
                    tooltip="Video frames per second, as `24` for MiniMax H3 or `16` for Wan.",
                ),
                io.Int.Input(
                    "beats_per_bar",
                    default=0,
                    min=0,
                    max=16,
                    tooltip=(
                        "Beats in one bar: `0` = default, counted from the bar lines found; `4` for most "
                        "music; `3` for a waltz."
                    ),
                ),
                io.Float.Input(
                    "start",
                    default=0.0,
                    min=0.0,
                    max=86400.0,
                    step=0.01,
                    tooltip="Seconds into the song the video starts at, as `0.0` or `31.5`.",
                ),
                io.Float.Input(
                    "length",
                    default=0.0,
                    min=0.0,
                    max=86400.0,
                    step=0.01,
                    tooltip="Seconds of song the video covers, as `48.0`, or `0.0` for the rest.",
                ),
                io.Combo.Input(
                    "tracker",
                    options=list(beat_analysis.TRACKERS),
                    default=beat_analysis.TRACKERS[0],
                    tooltip=(
                        "What finds the beats and bar lines: `beat this` = default, the Beat This! network, "
                        "an 80 MB download; `beat this small` = its 8 MB model; `spectral flux` = no download, "
                        "a fixed tempo, bar lines guessed from the bass."
                    ),
                ),
                io.Combo.Input(
                    "octave",
                    options=list(beat_analysis.OCTAVES),
                    default=beat_analysis.OCTAVES[0],
                    tooltip=(
                        "`one tempo` = default, stretches heard at half or double the song's main tempo are "
                        "brought to it, bar lines kept; `as tracked` = the beats exactly as the tracker "
                        "found them."
                    ),
                ),
                io.Float.Input(
                    "sensitivity",
                    default=1.0,
                    min=0.25,
                    max=4.0,
                    step=0.05,
                    tooltip="Drum hits found: `1.0` = default; `2.0` = quieter hits too; `0.5` = only the hardest.",
                ),
            ],
            outputs=[
                BEATS.Output(
                    display_name="beats",
                    tooltip="The beat map: beats, bar lines, tempo, drum hits, sections and per-frame curves.",
                ),
                io.Audio.Output(
                    display_name="audio",
                    tooltip="The stretch analysed, from start for length seconds.",
                ),
                io.Float.Output(display_name="tempo", tooltip="Beats per minute."),
                io.Float.Output(
                    display_name="bar_seconds",
                    tooltip="Seconds in one bar, for lining segment lengths up with bars.",
                ),
                io.Int.Output(display_name="beat_count", tooltip="Beats found."),
                io.Image.Output(display_name="plot", tooltip="The strip drawn on the node."),
                io.String.Output(
                    display_name="report",
                    tooltip="Tempo, meter, counts of beats, bars and each drum, and the sections.",
                ),
                io.String.Output(
                    display_name="brief",
                    tooltip=(
                        "The music as text for a language model: tempo, bar starts, sections, drops and "
                        "the strongest hits, in seconds."
                    ),
                ),
                io.Int.Output(display_name="beats_per_bar", tooltip="Beats in one bar, as found or as set."),
            ],
        )

    @classmethod
    def execute(cls, audio, fps, beats_per_bar, start, length, tracker=beat_analysis.TRACKERS[0],
                octave=beat_analysis.OCTAVES[0], sensitivity=1.0) -> io.NodeOutput:
        """Cut the song to the video's stretch and map it.

        Raises:
            ValueError: The stretch holds no audio.
        """
        stretch = beat_analysis.trimmed(audio, start, length)
        if stretch["waveform"].shape[-1] < stretch["sample_rate"]:
            raise ValueError(
                f"Audio Beat Map has less than a second of audio from {start}s. Lower start, or raise length"
            )
        result = beat_analysis.analyse(stretch, float(fps), int(beats_per_bar), tracker, float(sensitivity),
                                       octave)
        picture = beat_analysis.plot(result)
        counts = ", ".join(f"{len(result.hits.get(kind, []))} {kind}" for kind in beat_analysis.HIT_KINDS)
        parts = "; ".join(f"{s.start:.1f}s {s.label} {s.level}" + (" drop" if s.drop else "")
                          for s in result.sections)
        tempos = ", ".join(f"{bpm:.1f} from {t:.1f}s" for t, bpm in result.tempo_map) or f"{result.tempo:.2f}"
        report = (
            f"{result.tracker}: {result.tempo:.2f} BPM ({tempos}), {result.beats_per_bar} beats to a bar, "
            f"{len(result.times)} beats and {len(result.downbeats)} bars over {result.duration:.2f}s; hits: {counts}; "
            f"sections: {parts}"
        )
        return io.NodeOutput(
            result, stretch, float(result.tempo), float(result.bar_seconds), len(result.times), picture, report,
            beat_analysis.brief(result), int(result.beats_per_bar), ui=ui.PreviewImage(picture, cls=cls),
        )
