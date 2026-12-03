"""Assemble a MiniMax H3 advertising prompt from a JSON shot plan."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.interface import run_result
from ...modules.prompt import h3_ad_spot

NODE_NAME = "MiniMax H3 Ad Spot Prompt"


class H3AdSpotPrompt(io.ComfyNode):
    """Build the H3 prompt for an ad spot from a planner's JSON sections."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3AdSpotPrompt",
            display_name=NODE_NAME,
            search_aliases=["WASH3AdSpotPrompt", NODE_NAME, "ad spot", "advert prompt", "commercial prompt",
                            "product video prompt", "h3 prompt from json"],
            category="WAS Suite/Text",
            description=(
                "Assemble a MiniMax H3 prompt for a short ad from a JSON shot plan, as the MiniMax H3 Ad Spot "
                "Planner system prompt has a vision model write: the right alignment line for one frame or two, "
                "the three fields H3 reads, each beat on its seconds, and the spoken line tagged and timed to its words."
            ),
            is_output_node=True,
            inputs=[
                io.String.Input("plan", force_input=True,
                                tooltip="The shot as JSON, as `{\"opening\": ..., \"beats\": [...], \"speech\": {...}}`, from JSON Validate."),
                io.Float.Input("seconds", default=5.0, min=1.0, max=120.0, step=0.01,
                               tooltip="The spot's length in seconds: `8` = beats and the spoken line are kept inside 8.00, "
                               "and the two-frame alignment line names it."),
                io.Boolean.Input("two_frames", default=False,
                                 tooltip="Whether a last frame is wired: `true` = the first-and-last-frame alignment line; "
                                 "`false` = the first-frame line."),
                io.String.Input("spoken_line", default="", multiline=True, optional=True,
                                tooltip="The words to speak, used in place of the plan's: empty = the plan's line, or none."),
                io.String.Input("voice", default="", optional=True,
                                tooltip="The voice, used in place of the plan's: `a calm, warm female narrator`; empty = the plan's."),
                io.String.Input("language", default="", optional=True,
                                tooltip="The spoken line's language in English, used in place of the plan's: `English`, "
                                "`Mandarin`; empty = the plan's."),
                io.Boolean.Input("plan_line", default=True, optional=True,
                                 tooltip="With spoken_line empty: `true` = the plan's own line is spoken; `false` = nobody "
                                 "speaks, whatever the plan wrote."),
                io.Float.Input("end_hold", default=0.0, min=0.0, max=30.0, step=0.01, optional=True,
                               tooltip="Seconds at the end kept for an end card laid over the picture: `2` = beats and "
                               "the spoken line finish 2 seconds early and the ending is held to the last frame; "
                               "`0` = none."),
            ],
            outputs=[
                io.String.Output(display_name="prompt", tooltip="The finished MiniMax H3 prompt."),
                io.String.Output(display_name="motion", tooltip="The plan's beats, one a line with its seconds."),
                io.String.Output(display_name="captions",
                                 tooltip="The spoken line as SubRip text on the seconds the prompt gives it, for Video "
                                 "Subtitles' subtitle_text. Empty when no one speaks."),
            ],
        )

    @classmethod
    def execute(cls, plan, seconds=5.0, two_frames=False, spoken_line="", voice="", language="",
                plan_line=True, end_hold=0.0) -> io.NodeOutput:
        """Read the shot JSON and assemble the prompt.

        Raises:
            ValueError: The shot JSON is not an object, or it has no beats.
        """
        try:
            parsed = h3_ad_spot.parse_plan(plan)
        except ValueError as error:
            raise ValueError(f"{NODE_NAME} could not read its plan ({error}). Wire the planner's answer "
                             f"through JSON Validate with repair on.") from error
        try:
            prompt = h3_ad_spot.assemble(parsed, float(seconds), bool(two_frames), spoken_line, voice, language,
                                         bool(plan_line), float(end_hold or 0.0))
        except ValueError as error:
            raise ValueError(f"{NODE_NAME}: {error}. Run the planner again, or check its system prompt.") from error
        speech = parsed.get("speech") if isinstance(parsed.get("speech"), dict) else {}
        beats = h3_ad_spot.beats_of(parsed, h3_ad_spot.action_seconds(seconds, end_hold))
        motion = "\n".join(f"{start:.2f}-{end:.2f} s: {action}" for start, end, action in beats) \
            or str(parsed.get("motion", ""))
        run_result.publish(
            summary=f"{'two frames' if two_frames else 'one frame'}, {float(seconds):.2f} s, "
                    f"{len(beats)} beat{'' if len(beats) == 1 else 's'}, "
                    f"{'speech' if '<d>' in prompt else 'no speech'}",
            facts={"beats": motion[:600], "speaker": str(speech.get("speaker", "none"))},
            bodies=run_result.body("prompt", prompt),
        )
        return io.NodeOutput(prompt, motion, h3_ad_spot.captions(parsed, float(seconds), spoken_line, bool(plan_line),
                                                                     float(end_hold or 0.0), voice))
