"""What a graphics card and ComfyUI's loaded models look like at one point in a run.

Memory figures on sockets are gigabytes; temperatures are degrees Celsius.
"""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log
from ...modules.gpu import resolve, snapshot
from ...modules.gpu.thermal import note

logger = log.get_logger("nodes.utility")

#: Bytes in one gigabyte.
GIGABYTE = 1024 ** 3

#: The key the node's run output carries its readings under.
UI_KEY = "was_gpu_wait"

#: Highest driver index the gpu input offers.
MAX_GPU = 15


def gigabytes(value) -> float:
    """Bytes as gigabytes rounded to three decimals, 0.0 for nothing readable."""
    try:
        return round(float(value) / GIGABYTE, 3)
    except (TypeError, ValueError):
        return 0.0


def _figure(value, unit: str, missing: str = "unknown") -> str:
    """A reading with its unit, or ``missing``."""
    return missing if value is None else f"{value}{unit}"


def report(readings: dict) -> str:
    """The readings written out as lines, for a text socket.

    Args:
        readings: What :func:`modules.gpu.snapshot` answered.

    Returns:
        The card, its sensors, its memory and each loaded model on a line of its own.
    """
    card, memory, models = readings["card"], readings["memory"], readings["models"]
    driver = f", driver {card['driver']}" if card.get("driver") else ""
    device = f" ({card['device']})" if card.get("device") else ""
    lines = [f"{card['label']} {card['name']}{device}{driver}"]
    slowdown = f" (target {card['target']} C)" if card.get("target") else ""
    power = "unknown"
    if card.get("power") is not None:
        limit = f" of {card['power_limit']} W" if card.get("power_limit") else " W"
        power = f"{card['power']}{limit}"
    lines.append(
        f"temperature {_figure(card.get('temperature'), ' C')}{slowdown}, load "
        f"{_figure(card.get('utilization'), ' %')}, power {power}, fan {_figure(card.get('fan'), ' %')}"
    )
    if card.get("clock") is not None:
        state = f", P{card['pstate']}" if card.get("pstate") is not None else ""
        lines.append(
            f"clocks {card['clock']} MHz graphics, {_figure(card.get('memory_clock'), ' MHz')} memory{state}"
        )
    if card.get("throttle"):
        lines.append("held back by " + ", ".join(card["throttle"]))
    if memory.get("total"):
        torch_part = ""
        if memory.get("held") is not None:
            torch_part = (
                f"; ComfyUI holds {gigabytes(memory['held']):.2f} GB, "
                f"{gigabytes(memory['weights']):.2f} GB of it model weights"
            )
        lines.append(
            f"memory {gigabytes(memory['used']):.2f} of {gigabytes(memory['total']):.2f} GB used, "
            f"{gigabytes(memory['free']):.2f} GB free{torch_part}"
        )
    lines.append(f"models loaded: {len(models)}")
    for model in models:
        lines.append(
            f"  {model['name']} ({model['kind']}) {gigabytes(model['size']):.2f} GB, "
            f"{gigabytes(model['loaded']):.2f} GB on {model['device'] or 'its device'}"
        )
    return "\n".join(lines)


class GPUProbe(io.ComfyNode):
    """Read a graphics card's name, temperature, memory and loaded models."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASGPUProbe",
            display_name="GPU Probe",
            search_aliases=[
                "WASGPUProbe",
                "GPU Probe",
                "gpu stats",
                "gpu temperature",
                "vram",
                "nvidia-smi",
                "loaded models",
                "graphics card",
            ],
            category="WAS Suite/Utilities/GPU",
            description=(
                "Read a graphics card at this point in the run: its name and index, temperature, "
                "load, power, clocks, memory in use and the models ComfyUI holds loaded with their "
                "sizes. Wire after to take the reading once a stage has finished; it reads fresh "
                "on every queue."
            ),
            inputs=[
                io.AnyType.Input(
                    "after",
                    optional=True,
                    tooltip=(
                        "Anything: an image, a latent, a model. The reading waits for it, so "
                        "wiring a sampler's latent here reads the card once sampling is done. "
                        "Leave it unwired to read when the run starts."
                    ),
                ),
                io.Int.Input(
                    "gpu",
                    default=-1,
                    min=-1,
                    max=MAX_GPU,
                    tooltip=(
                        "-1 = the card ComfyUI computes on; 0, 1, ... = that card, numbered as "
                        "nvidia-smi numbers them. A card ComfyUI does not use reports no loaded "
                        "models."
                    ),
                ),
            ],
            outputs=[
                io.String.Output(
                    display_name="name",
                    tooltip="The card's product name, as NVIDIA GeForce RTX 4090.",
                ),
                io.Int.Output(
                    display_name="index",
                    tooltip=(
                        "The card's number as nvidia-smi and CUDA_VISIBLE_DEVICES count it, as 0. "
                        "-1 where no driver answers."
                    ),
                ),
                io.Int.Output(
                    display_name="temperature",
                    tooltip=(
                        "Degrees Celsius on the graphics die, as 41. Wire it into GPU Thermal "
                        "Wait's idle_temperature from a probe at the start of a run to cool back "
                        "to where the card began. 0 where no sensor answers."
                    ),
                ),
                io.Float.Output(
                    display_name="vram_used",
                    tooltip=(
                        "Gigabytes in use on the card by every program, ComfyUI included, as "
                        "18.42."
                    ),
                ),
                io.Float.Output(
                    display_name="vram_total",
                    tooltip="Gigabytes the card holds, as 23.99.",
                ),
                io.Float.Output(
                    display_name="vram_allocated",
                    tooltip=(
                        "Gigabytes ComfyUI holds on the card right now, its loaded model weights "
                        "included, as 11.90. vram_used minus this is cache, other programs and "
                        "the driver."
                    ),
                ),
                io.String.Output(
                    display_name="report",
                    tooltip=(
                        "Every reading as lines of text, one line per loaded model at the end. "
                        "Drawn on the node; wire it to Display Any or Text Save to keep it."
                    ),
                ),
            ],
            is_output_node=True,
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs) -> float:
        """NaN never equals itself, so the card is read again on every prompt."""
        return float("NaN")

    @classmethod
    def execute(cls, after=None, gpu=-1) -> io.NodeOutput:
        """Read the card and answer every figure.

        Args:
            after: Any value, read only so the probe waits for it.
            gpu: The driver's index, or ``-1`` for ComfyUI's card.

        Returns:
            The name, index, temperature, memory figures and report, and the readings for the
            node's panel.
        """
        from ...modules.interface.channel import executing_workflow_id

        card = resolve(gpu)
        readings = snapshot(card)
        note(card, readings["card"]["temperature"])
        memory = readings["memory"]
        text = report(readings)
        logger.debug("%s", text)
        panel = {"workflow": executing_workflow_id() or "", "kind": "probe", **readings}
        return io.NodeOutput(
            card.name,
            card.index if card.index is not None else -1,
            int(readings["card"]["temperature"] or 0),
            gigabytes(memory["used"]),
            gigabytes(memory["total"]),
            gigabytes(memory["held"]),
            text,
            ui={UI_KEY: [panel]},
        )
