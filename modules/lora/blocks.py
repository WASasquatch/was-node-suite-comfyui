"""Per-block LoRA weights: which block a weight key belongs to, and the factor a row gives it.

Rules read ``blocks.0-9=0;blocks.40=1.5;final_layer=0``. Later rules win; an unnamed block keeps 1.
"""

from __future__ import annotations

import re

__all__ = ["MAX_WEIGHT", "block_of", "factor", "groups_of", "parse"]

#: Largest weight a rule may give.
MAX_WEIGHT = 2.0

#: Most rules one row's text holds.
MAX_RULES = 512

#: Prefixes trainers and loaders put before a model's own names.
PREFIXES = ("was_h3.", "model.diffusion_model.", "diffusion_model.", "base_model.model.", "transformer.",
            "lycoris_", "lora_unet_", "lora_te_")

#: H3 Diffusers group names and the transformer's own names for them.
RENAMED_GROUPS = {"transformer_blocks": "blocks", "token_refiner.refiner_blocks": "token_refiner.blocks"}

#: One rule: a group, an optional index or range, and a weight.
RULE = re.compile(r"^\s*([A-Za-z_][\w.]*?)(?:\.(\d+)(?:-(\d+))?)?\s*=\s*(-?\d+(?:\.\d+)?)\s*$")


def block_of(key: str, h3: bool = False) -> tuple[str, int | None]:
    """The block a weight or LoRA key belongs to.

    Args:
        key: A model weight key or a LoRA tensor key, with or without a trainer's prefix.
        h3: Read Diffusers names as MiniMax H3's own.

    Returns:
        ``(group, index)``: the path before the first number and that number, as
        ``("blocks", 12)``, or the first name and None where no number comes before the layer.
    """
    name = str(key)
    underscored = name.startswith(("lora_unet_", "lycoris_", "lora_te_"))
    stripped = True
    while stripped:
        stripped = False
        for prefix in PREFIXES:
            if name.startswith(prefix):
                name = name[len(prefix):]
                stripped = True
    parts = name.split("_") if underscored else name.split(".")
    for place, part in enumerate(parts):
        if part.isdigit() and place > 0:
            group = ("_" if underscored else ".").join(parts[:place])
            if h3:
                group = RENAMED_GROUPS.get(group, group)
            return group, int(part)
    return parts[0], None


def parse(text: str) -> list[tuple[str, int | None, int | None, float]]:
    """A row's block rules, in order.

    Args:
        text: Rules separated by ``;``, or empty.

    Returns:
        ``(group, first, last, weight)`` per rule, ``first`` and ``last`` None for a whole group.
        A malformed rule is skipped; weights are held to 0 to :data:`MAX_WEIGHT`.
    """
    rules = []
    for item in str(text or "").split(";")[:MAX_RULES]:
        match = RULE.match(item)
        if match is None:
            continue
        group, first, last, weight = match.groups()
        low = int(first) if first is not None else None
        high = int(last) if last is not None else low
        if low is not None and high is not None and high < low:
            low, high = high, low
        rules.append((group, low, high, min(max(float(weight), 0.0), MAX_WEIGHT)))
    return rules


def factor(rules: list, key: str) -> float:
    """The weight a row's rules give one model weight key.

    Args:
        rules: Rules from :func:`parse`.
        key: The model weight key.

    Returns:
        The last matching rule's weight, or 1 where no rule matches.
    """
    if not rules:
        return 1.0
    group, index = block_of(key)
    found = 1.0
    for name, low, high, weight in rules:
        if name != group:
            continue
        if low is None or (index is not None and low <= index <= high):
            found = weight
    return found


def groups_of(keys, h3: bool = False) -> list[dict]:
    """The blocks a set of keys touches, for an editor to offer.

    Args:
        keys: Weight or LoRA tensor keys.
        h3: Read Diffusers names as MiniMax H3's own.

    Returns:
        ``{"group", "indices"}`` per group in first-seen order, ``indices`` a sorted list, or
        None for a group with no number.
    """
    found: dict[str, set | None] = {}
    for key in keys:
        group, index = block_of(key, h3)
        if index is None:
            found.setdefault(group, None)
        else:
            held = found.get(group)
            if held is None:
                found[group] = {index}
            else:
                held.add(index)
    return [{"group": group, "indices": sorted(held) if held is not None else None}
            for group, held in found.items()]
