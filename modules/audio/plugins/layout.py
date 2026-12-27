"""The pages and modules a plug-in's knobs are laid out in, read from the groups and names it gives them."""

from __future__ import annotations

import re
from collections import Counter

__all__ = ["laid"]

#: Knobs that make a module: with a number in its name, and without.
NUMBERED, SHARED = 2, 3

#: Words of a name a module may take.
WORDS = 3

#: The page knobs without a group stand on.
MAIN = "Main"


def _banks(groups: list[str]) -> set[str]:
    """First words that stand before the same group names, such as the two halves of a synthesizer."""
    split = [group.split(" ", 1) for group in groups if " " in group]
    after = Counter(rest for _, rest in split)
    shared = [first for first, rest in split if after[rest] > 1]
    return {first for first, many in Counter(shared).items() if many >= 2 and len(first) <= 8}


def _modules(names: list[list[str]]) -> list[str]:
    """The module each name belongs to, ``""`` for none."""
    made = [""] * len(names)
    numbered = Counter()
    for words in names:
        for count in range(1, min(len(words), WORDS + 1)):
            if any(letter.isdigit() for letter in words[count - 1]):
                numbered[" ".join(words[:count])] += 1
                break
    for index, words in enumerate(names):
        for count in range(1, min(len(words), WORDS + 1)):
            title = " ".join(words[:count])
            if any(letter.isdigit() for letter in words[count - 1]):
                made[index] = title if numbered[title] >= NUMBERED else ""
                break
    for count in range(WORDS, 0, -1):
        shared = Counter(" ".join(words[:count]) for index, words in enumerate(names) if not made[index] and len(words) > count)
        for index, words in enumerate(names):
            title = " ".join(words[:count])
            if not made[index] and len(words) > count and shared[title] >= SHARED:
                made[index] = title
    return made


def laid(knobs: list[dict]) -> list[dict]:
    """Where every knob stands.

    Args:
        knobs: Knobs with their ``id``, ``name`` and ``group``.

    Returns:
        Pages in the plug-in's order, each ``{"title", "bank", "modules"}``, a module ``{"title", "knobs"}`` with a list of ``[id, label]``.
    """
    groups = list(dict.fromkeys(str(knob["group"]) for knob in knobs))
    banks, pages = _banks(groups), []
    for group in groups:
        first, _, rest = group.partition(" ")
        bank, title = (first, rest) if rest and first in banks else ("", group or MAIN)
        mine = [knob for knob in knobs if str(knob["group"]) == group]
        names = [re.sub(r"\s+", " ", str(knob["name"])).strip().split(" ") for knob in mine]
        if bank and all(len(words) > 1 and words[0] == bank for words in names):
            names = [words[1:] for words in names]
        modules: dict[str, list] = {}
        for knob, words, module in zip(mine, names, _modules(names)):
            label = " ".join(words[len(module.split(" ")):]) if module else " ".join(words)
            modules.setdefault(module, []).append([knob["id"], label])
        pages.append({"title": title, "bank": bank, "modules": [{"title": module, "knobs": held} for module, held in modules.items()]})
    # A page of one knob joins the first that has none of its own bank.
    if len(pages) > 2:
        small = [page for page in pages if not page["bank"] and sum(len(module["knobs"]) for module in page["modules"]) == 1]
        home = next((page for page in pages if not page["bank"] and page not in small), None)
        for page in small if home else ():
            home["modules"].append({"title": "" if page["title"] in (MAIN, "Root") else page["title"], "knobs": page["modules"][0]["knobs"]})
            pages.remove(page)
    return pages
