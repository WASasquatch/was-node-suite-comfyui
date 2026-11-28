"""Tidy a MAGI-2 prompt into its trained shape and check it."""

from __future__ import annotations

from comfy_api.latest import io

from ....modules import log
from ....modules.interface import run_result
from ....modules.prompt import magi2_prompt

logger = log.get_logger("nodes.text.parse")

#: The node's name in messages.
NODE = "MAGI-2 Check Prompt"


class MAGI2CheckPrompt(io.ComfyNode):
    """Format repair and consistency check for a MAGI-2 structured prompt."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMAGI2CheckPrompt",
            display_name=NODE,
            search_aliases=[
                "WASMAGI2CheckPrompt", NODE,
                "magi-2",
                "magi 2",
                "sand.ai",
                "video prompt check",
                "prompt lint",
                "prompt format",
            ],
            category="WAS Suite/Text/Parse",
            is_output_node=True,
            description=(
                "Put a MAGI-2 prompt from a language model into the exact shape MAGI-2 was trained "
                "on, and check that its shots, sounds, lines and references agree. Spacing, wrapped "
                "lines, empty keys and code fences are repaired; gaps in the timeline and undefined "
                "names are listed on the panel."
            ),
            inputs=[
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    placeholder="# global_caption\n\ncore_caption:A 12-second ...",
                    tooltip=(
                        "The prompt to check, such as the answer written under the built-in "
                        "MAGI-2 Prompt Writer or MAGI-2 Chinese Translation, opening `# "
                        "global_caption`."
                    ),
                ),
                io.Float.Input(
                    "duration",
                    default=0.0,
                    min=0.0,
                    max=30.0,
                    step=1.0,
                    tooltip=(
                        "Seconds the clip is generated at, as `12`: the shots must end there. "
                        "`0` = accept the prompt's own length."
                    ),
                ),
                io.Combo.Input(
                    "language",
                    options=magi2_prompt.LANGUAGES,
                    default=magi2_prompt.LANGUAGES[0],
                    tooltip=(
                        "`any` = default, no language check; `Chinese` or `English` = warn when "
                        "a descriptive field is in the other language, as an untranslated line."
                    ),
                ),
                io.Boolean.Input(
                    "stop_if_invalid",
                    default=False,
                    tooltip=(
                        "false = default, the tidied prompt is passed on with valid `false`; "
                        "true = a prompt with errors stops the run, naming the first."
                    ),
                ),
                io.String.Input(
                    "english_prompt",
                    optional=True,
                    force_input=True,
                    tooltip=(
                        "For a translation: the English prompt it came from, opening `# "
                        "global_caption`. Its headings, names, times, spoken lines and on-screen "
                        "text must be unchanged."
                    ),
                ),
            ],
            outputs=[
                io.String.Output(
                    display_name="prompt",
                    tooltip="The prompt in the trained shape, its wording unchanged, to send to MAGI-2 with the enhancer off.",
                ),
                io.Boolean.Output(
                    display_name="valid",
                    tooltip="true when no error was found. Warnings leave it true.",
                ),
                io.String.Output(
                    display_name="report",
                    tooltip=(
                        "Every error and warning, one a line, as `error shot_02_coin: It starts "
                        "at 5s and leaves a gap`, for a language model to fix in another turn."
                    ),
                ),
                io.Float.Output(
                    display_name="duration",
                    tooltip="Seconds the prompt's shots end at, as `12.0`, for the generation's duration.",
                ),
            ],
        )

    @classmethod
    def execute(cls, prompt, duration=0.0, language=magi2_prompt.LANGUAGES[0],
                stop_if_invalid=False, english_prompt=None) -> io.NodeOutput:
        """Tidy and check the prompt.

        Raises:
            ValueError: The prompt has an error and ``stop_if_invalid`` is on.
        """
        text = "" if prompt is None else str(prompt)
        found = magi2_prompt.check(text, float(duration or 0.0), str(english_prompt or ""), language)
        errors = [p for p in found.problems if p.level == magi2_prompt.ERROR]
        warnings = len(found.problems) - len(errors)
        report = "\n".join(f"{p.level} {p.where}: {p.text}" for p in found.problems)
        if errors:
            summary = f"{len(errors)} error{'' if len(errors) == 1 else 's'}, {warnings} warning{'' if warnings == 1 else 's'}."
            status = run_result.ERROR
        elif warnings:
            summary = f"Usable, with {warnings} warning{'' if warnings == 1 else 's'}."
            status = run_result.WARNING
        else:
            summary = "No problems found."
            status = run_result.OK
        summary = f"{found.shots} shot{'' if found.shots == 1 else 's'}, {found.duration:g} s. {summary}"
        try:
            if run_result.watching():
                run_result.publish(
                    status=status,
                    summary=summary,
                    counts={"characters": len(found.prompt), "shots": found.shots,
                            "errors": len(errors), "warnings": warnings},
                    facts={"tidied": "; ".join(found.changes) or "nothing to tidy"},
                    items=[{"text": f"{p.where}: {p.text}", "note": p.level}
                           for p in found.problems[: run_result.MAX_ITEMS]],
                    items_total=len(found.problems),
                    bodies=[run_result.body("prompt", found.prompt)] if found.prompt else None,
                )
        except Exception as error:
            logger.debug("%s did not report its run (%s)", NODE, error)
        logger.info("%s: %s", NODE, summary)
        if errors and stop_if_invalid:
            first = errors[0]
            raise ValueError(
                f"{NODE}: {first.where}: {first.text} Fix the prompt, or turn stop_if_invalid off "
                "to pass it on with valid false.")
        return io.NodeOutput(found.prompt, not errors, report, float(found.duration))
