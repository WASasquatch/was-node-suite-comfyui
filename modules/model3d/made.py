"""What the nodes that build a model share: its material, its size and its answer."""

from __future__ import annotations

__all__ = ["answer", "grown", "named", "surface", "working_run"]

import torch

from .scene import Material, Model3D

#: Length a part name is cut to.
NAME = 60


def named(text, spare: str) -> str:
    """A part name typed on a node, or ``spare`` where nothing is."""
    return str(text or "").strip()[:NAME] or spare


def surface(name: str, color: str, roughness: float, metal: float) -> Material:
    """One plain material.

    Args:
        name: What it is called.
        color: A written colour, such as ``#c0a060``.
        roughness: 0 for a mirror, 1 for chalk.
        metal: 0 for anything but metal, 1 for bare metal.

    Raises:
        ValueError: The colour cannot be read.
    """
    from ..mesh.bake import srgb_to_linear
    from ..procedural.fields import parse_colors

    code = parse_colors(color)[0][1]
    linear = srgb_to_linear(torch.tensor(code[:3])).tolist()
    return Material(name=name, base_color=(*linear, code[3]), roughness=float(roughness), metallic=float(metal),
                    alpha_mode="BLEND" if code[3] < 1 else "OPAQUE")


def grown(places, height: float):
    """Places made as many metres tall as ``height``, or left alone at 0."""
    tall = float(places[:, 1].amax() - places[:, 1].amin()) if len(places) else 0.0
    return places * (float(height) / tall) if height > 0 and tall > 0 else places


def working_run(aspect: float = 1.0, rows: int = 512):
    """A run that reads procedural shapes and fields for a model, with somewhere to stop it."""
    from comfy.model_management import get_torch_device, throw_exception_if_processing_interrupted

    from ..procedural.core import Run

    run = Run(max(1, round(rows * aspect)), rows, 1, 24.0, get_torch_device())
    run.halt = throw_exception_if_processing_interrupted
    return run


def answer(cls, model: Model3D, title: str, said: str, seconds: float, lines=(), before=None, counts=None, facts=None, bodies=None):
    """A built model as a node's three outputs, its figures shown on the node.

    Args:
        cls: The node's class.
        model: The model.
        title: The node's name.
        said: One line saying what was made.
        seconds: How long it took.
        lines: More lines for the report.
        before: The figures of the model it was made from.
        counts: The node's own numbers.
        facts: The node's own words.
        bodies: Texts for the node's own interface.
    """
    from comfy_api.latest import io

    from . import inputs, report

    report.publish(model, said, before=before, counts={**(counts or {}), "seconds": round(seconds, 2)}, facts=facts, bodies=bodies)
    text = "\n".join([f"{title}: {said}, in {seconds:.2f} s", *(f"  {line}" for line in lines)])
    hidden = cls.hidden
    wanted = inputs.mesh_wanted(getattr(hidden, "prompt", None), getattr(hidden, "unique_id", None))
    return io.NodeOutput(*inputs.node_output(model, mesh=wanted), text)
