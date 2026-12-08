"""Holding a run, or pausing sampling, until a graphics card has cooled to around its idle temperature.

Temperatures are degrees Celsius and times are seconds.
"""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log
from ...modules.gpu import resolve, temperature
from ...modules.gpu.thermal import Announcer, Guard, ceiling_for, cool_down, note

logger = log.get_logger("nodes.utility")

#: The key the node's run output carries its readings under.
UI_KEY = "was_gpu_wait"

#: Highest driver index the gpu input offers.
MAX_GPU = 15

#: Longest wait the node offers.
MAX_WAIT = 7200.0

#: Hottest idle temperature the node takes.
MAX_TEMPERATURE = 110

#: Inputs the wait and the sampling hook share, after their own first input.
COOLING_INPUTS = [
    io.Int.Input(
        "idle_temperature",
        default=0,
        min=0,
        max=MAX_TEMPERATURE,
        tooltip=(
            "0 = work it out: the coolest reading since ComfyUI started, else wherever the "
            "cooling curve levels off; 45 = cool to 45 C. Wire GPU Probe's temperature from the "
            "start of a run to cool back to where the card began."
        ),
    ),
    io.Float.Input(
        "threshold",
        default=3.0,
        min=0.0,
        max=30.0,
        step=0.5,
        tooltip=(
            "Degrees above idle_temperature that count as cool. 0 = the exact figure, which "
            "can take minutes for the last degree; 3 = within 3 C; 10 = a quick breather."
        ),
    ),
]

#: The card picker both nodes carry.
GPU_INPUTS = [io.Int.Input(
    "gpu",
    default=-1,
    min=-1,
    max=MAX_GPU,
    tooltip=(
        "-1 = the card ComfyUI computes on; 0, 1, ... = that card, numbered as nvidia-smi "
        "numbers them."
    ),
)]


def panel_of(outcome, workflow: str) -> dict:
    """The readings a finished wait hands its panel.

    Args:
        outcome: What :func:`modules.gpu.thermal.cool_down` answered.
        workflow: The id of the workflow the run was queued from.

    Returns:
        A mapping the panel draws.
    """
    return {
        "workflow": workflow,
        "kind": "wait",
        "label": outcome.card.label,
        "name": outcome.card.name,
        "start": outcome.start,
        "temperature": outcome.end,
        "target": outcome.target,
        "threshold": outcome.threshold,
        "auto": outcome.auto,
        "elapsed": round(outcome.waited, 2),
        "reason": outcome.reason,
        "samples": [int(degrees) for _, degrees in outcome.samples[-600:]],
    }


class GPUThermalWait(io.ComfyNode):
    """Hold a run until a graphics card has cooled, then pass its input on unchanged."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        template = io.MatchType.Template("gpu_thermal_wait_passthrough")
        return io.Schema(
            node_id="WASGPUThermalWait",
            display_name="GPU Thermal Wait",
            search_aliases=[
                "WASGPUThermalWait",
                "GPU Thermal Wait",
                "cool down",
                "gpu temperature",
                "thermal",
                "overheat",
                "wait",
            ],
            category="WAS Suite/Utilities/GPU",
            description=(
                "Hold a run until the graphics card has cooled to around its idle temperature, "
                "then hand whatever is wired in straight back out. Put it between long renders "
                "or batches so each starts cool; the panel traces the temperature as it falls."
            ),
            inputs=[
                io.MatchType.Input(
                    "passthrough",
                    template=template,
                    optional=True,
                    tooltip=(
                        "Anything: an image, a latent, a model. It comes back out unchanged once "
                        "the card is cool, so whatever is wired after it waits. Unwired, the "
                        "node needs always_run."
                    ),
                ),
                *COOLING_INPUTS,
                io.Float.Input(
                    "max_wait",
                    default=600.0,
                    min=0.0,
                    max=MAX_WAIT,
                    step=10.0,
                    tooltip=(
                        "Seconds to give up after and carry on: 0 = no limit; 600 = ten "
                        "minutes. A card that cannot reach idle_temperature, in a hot room or "
                        "busy with another program, stops here."
                    ),
                ),
                *GPU_INPUTS,
                io.Boolean.Input(
                    "always_run",
                    default=False,
                    optional=True,
                    tooltip=(
                        "`false` = wait only when something upstream ran, since a graph coming "
                        "from cache has not heated the card; `true` = wait on every prompt, "
                        "rerunning everything after passthrough."
                    ),
                ),
            ],
            outputs=[
                io.MatchType.Output(
                    template=template,
                    display_name="passthrough",
                    tooltip=(
                        "The value that came in, unchanged, on a socket carrying its type. Empty "
                        "when nothing was wired into passthrough."
                    ),
                ),
                io.Float.Output(
                    display_name="waited",
                    tooltip="Seconds spent waiting, as 84.3. 0 when the card was already cool.",
                ),
                io.Int.Output(
                    display_name="temperature",
                    tooltip="Degrees Celsius when the wait ended, as 44. 0 where no sensor answers.",
                ),
                io.Int.Output(
                    display_name="idle_temperature",
                    tooltip=(
                        "The temperature waited for, as given or as worked out, as 42. 0 where no "
                        "sensor answers."
                    ),
                ),
            ],
            is_output_node=True,
        )

    @classmethod
    def fingerprint_inputs(cls, always_run=False, **kwargs) -> float | bool:
        """Whether the wait is held out of the cache.

        Args:
            always_run: Whether every prompt waits again.
            **kwargs: Every other input, none of which decides this.

        Returns:
            ``NaN``, which never equals itself, or ``False`` to follow what is upstream.
        """
        return float("NaN") if always_run else False

    @classmethod
    def execute(
        cls,
        passthrough=None,
        idle_temperature=0,
        threshold=3.0,
        max_wait=600.0,
        gpu=-1,
        always_run=False,
    ) -> io.NodeOutput:
        """Wait for the card to cool, then answer what arrived and what the wait did.

        Args:
            passthrough: Any value, handed back unchanged.
            idle_temperature: Degrees to cool to, or ``0`` to work it out.
            threshold: Degrees above the idle temperature that count as cool.
            max_wait: Seconds to give up after; ``0`` is no limit.
            gpu: The driver's index, or ``-1`` for ComfyUI's card.
            always_run: Read by :meth:`fingerprint_inputs`, not by the wait.

        Returns:
            The value that came in, the seconds waited, the end temperature, the target, and
            the readings for the node's panel.

        Raises:
            InterruptProcessingException: The run was cancelled during the wait.
        """
        from ...modules.interface.channel import executing_workflow_id

        card = resolve(gpu)
        outcome = cool_down(
            card,
            idle=int(idle_temperature or 0),
            threshold=float(threshold),
            max_wait=float(max_wait),
            announce=Announcer("wait", card),
        )
        if outcome.reason == "no sensor":
            logger.warning(
                "GPU Thermal Wait: %s reports no temperature, so the run carries on without "
                "waiting. Pick another card with gpu, or check the graphics driver is installed.",
                card.label,
            )
        elif outcome.reason == "timed out":
            logger.warning("GPU Thermal Wait gave up after max_wait: %s", outcome.report())
        else:
            logger.info("GPU Thermal Wait: %s", outcome.report())
        return io.NodeOutput(
            passthrough,
            float(outcome.waited),
            int(outcome.end or 0),
            int(outcome.target or 0),
            ui={UI_KEY: [panel_of(outcome, executing_workflow_id() or "")]},
        )


#: The key the wrappers are filed under on the model.
WRAPPER_KEY = "was_gpu_thermal_guard"


def _sample_wrapper(guard: Guard):
    """An outer sampling wrapper that starts the guard's count for each run and closes it after."""

    def wrapper(executor, *args, **kwargs):
        from ...modules.interface.channel import executing_client_id

        guard.pauses, guard.paused, guard.hottest, guard.began, guard.last = 0, 0.0, None, None, 0.0
        guard.trace = []
        if guard.announce is not None:
            guard.announce.client = executing_client_id() or guard.announce.client
        try:
            return executor(*args, **kwargs)
        finally:
            if guard.announce is not None and guard.trace:
                guard.announce(
                    "finished", temperature=guard.trace[-1][1], target=guard.idle or None,
                    threshold=guard.threshold, elapsed=round(guard.trace[-1][0], 2),
                    samples=[int(d) for _, d in guard.trace], ceiling=guard.ceiling,
                    pauses=guard.pauses, paused=round(guard.paused, 2), hottest=guard.hottest,
                )

    return wrapper


class GPUThermalWaitModelHook(io.ComfyNode):
    """Pause sampling while the graphics card is too hot, and resume once it has cooled."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASGPUThermalWaitModelHook",
            display_name="GPU Thermal Wait Model Hook",
            search_aliases=[
                "WASGPUThermalWaitModelHook",
                "GPU Thermal Wait Model Hook",
                "thermal guard",
                "pause sampling",
                "gpu temperature",
                "overheat",
                "cool down",
            ],
            category="WAS Suite/Utilities/GPU",
            description=(
                "Hand back the model with a temperature watch on it: whenever the graphics card "
                "reaches max_temperature during sampling, the step waits until the card has "
                "cooled to around its idle temperature, then sampling carries on. For long "
                "videos and batches on a card that runs hot; the panel traces each pause."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="The model to sample with. It comes back with the watch on it and is otherwise unchanged.",
                ),
                io.Int.Input(
                    "max_temperature",
                    default=0,
                    min=0,
                    max=MAX_TEMPERATURE,
                    tooltip=(
                        "0 = 3 C under the temperature the card holds itself to (84 C on most "
                        "cards, so 81 C), or 83 C where it reports none; 75 = pause at 75 C. Lower "
                        "is quieter and pauses more."
                    ),
                ),
                *COOLING_INPUTS,
                io.Float.Input(
                    "max_pause",
                    default=600.0,
                    min=0.0,
                    max=MAX_WAIT,
                    step=10.0,
                    tooltip=(
                        "Seconds one pause lasts at most before sampling carries on regardless: "
                        "0 = no limit; 600 = ten minutes."
                    ),
                ),
                *GPU_INPUTS,
            ],
            outputs=[
                io.Model.Output(
                    display_name="model",
                    tooltip=(
                        "The model with the watch on it. Wire it to the sampler; the card is read "
                        "at most once a second, which costs nothing measurable per step."
                    ),
                ),
            ],
            hidden=[io.Hidden.unique_id],
            is_output_node=True,
        )

    @classmethod
    def execute(
        cls,
        model,
        max_temperature=0,
        idle_temperature=0,
        threshold=3.0,
        max_pause=600.0,
        gpu=-1,
    ) -> io.NodeOutput:
        """Put the watch on a copy of the model.

        Args:
            model: The model to sample with.
            max_temperature: Degrees sampling pauses at, or ``0`` for the card's own limit.
            idle_temperature: Degrees sampling resumes at, or ``0`` to work it out.
            threshold: Degrees above the idle temperature that count as cool.
            max_pause: Seconds one pause lasts at most; ``0`` is no limit.
            gpu: The driver's index, or ``-1`` for ComfyUI's card.

        Returns:
            The watched model, and the settings for the node's panel.
        """
        import comfy.patcher_extension

        from ...modules.interface.channel import executing_workflow_id

        card = resolve(gpu)
        ceiling = ceiling_for(card, int(max_temperature or 0))
        reading = temperature(card)
        note(card, reading)
        if reading is None:
            logger.warning(
                "GPU Thermal Wait Model Hook: %s reports no temperature, so sampling will not "
                "be paused. Pick another card with gpu, or check the graphics driver is installed.",
                card.label,
            )
        guard = Guard(
            card, ceiling, int(idle_temperature or 0), float(threshold), float(max_pause),
            Announcer("guard", card, node_id=cls.hidden.unique_id if cls.hidden else None),
        )
        patched = model.clone()
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, WRAPPER_KEY, _sample_wrapper(guard),
        )
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, WRAPPER_KEY, guard)
        panel = {
            "workflow": executing_workflow_id() or "",
            "kind": "guard",
            "label": card.label,
            "name": card.name,
            "temperature": reading,
            "ceiling": ceiling,
            "target": int(idle_temperature or 0) or None,
            "threshold": float(threshold),
            "phase": "armed" if reading is not None else "no sensor",
        }
        return io.NodeOutput(patched, ui={UI_KEY: [panel]})
