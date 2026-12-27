"""Audio plug-ins opened, set and played for the nodes and their panels."""

from __future__ import annotations

import json
import math

import numpy as np
import torch

from ... import config
from . import catalogue, layout
from .holder import PLAYING, PluginError, borrowed

__all__ = ["GROUP", "MAX_KNOBS", "PluginError", "chosen", "opened", "played", "settings", "shown", "typed"]

#: The feature group plug-ins stand behind.
GROUP = "features.plugins"

#: Knobs one node may set, points one moving knob may have, and letters its settings may run to.
MAX_KNOBS, MAX_POINTS, MAX_SETTINGS = 2000, 1_000_100, 400_000

#: Surveys of one open plug-in kept.
MAX_SURVEYS = 8

#: Notes handed to a plug-in at once, and seconds one may play for.
MAX_NOTES, MAX_SECONDS = 20_000, 1800.0


def chosen(key: str) -> catalogue.Entry:
    """The plug-in a menu entry names.

    Raises:
        PluginError: Plug-ins are off, or it is not installed.
    """
    if not config.group_enabled(GROUP):
        raise PluginError("audio plug-ins are off. Set `features.plugins: true` in config.yaml and restart ComfyUI")
    entry = catalogue.find(str(key))
    if entry is None:
        raise PluginError(f"'{str(key)[:120]}' is not installed on this machine. Install it as VST3 or CLAP, then refresh the node "
                          "definitions. docs/AUDIO_PLUGINS.md lists the folders that are looked in")
    return entry


def settings(text) -> dict[int, float]:
    """A node's knobs from the text its panel keeps, as knob id to value, 0 to 1.

    Raises:
        PluginError: The text is not what a panel writes.
    """
    text = str(text or "").strip()
    if not text:
        return {}
    try:
        if len(text) > MAX_SETTINGS:
            raise ValueError
        read = json.loads(text)
        read = {int(knob): float(value) for knob, value in read.items()}
        if len(read) > MAX_KNOBS or not all(math.isfinite(value) and 0 <= knob < 2 ** 32 for knob, value in read.items()):
            raise ValueError
    except (ValueError, TypeError, AttributeError, OverflowError):
        raise PluginError("the `knobs` text could not be read. It is written by the node's own panel, as "
                          "`{\"12\": 0.5}`: a knob's number and its place from 0 to 1. Clear it to start again") from None
    return {knob: min(1.0, max(0.0, value)) for knob, value in read.items()}


def _loaded(helper, entry, preset: str) -> dict:
    """The knobs of a plug-in with a preset taken up, ``""`` for none."""
    preset = str(preset or "").strip()
    if getattr(helper, "preset", "") != preset:
        helper.stood = None
        data = catalogue.preset_file(entry, preset) if preset else b""
        try:
            helper.info["knobs"] = helper.ask({"op": "load"}, data)[0]["knobs"]
        except BaseException:
            helper.close()
            raise
    helper.preset = preset
    return helper.info


def _surveyed(helper, turned: dict[int, float]) -> list[dict]:
    """The knobs with what each is, kept while the same ones are turned."""
    kept = helper.__dict__.setdefault("surveys", {})
    name = (helper.preset, tuple(sorted(turned.items())))
    if name not in kept:
        while len(kept) >= MAX_SURVEYS:
            kept.pop(next(iter(kept)))
        kept[name] = helper.ask({"op": "survey", "knobs": {str(knob): value for knob, value in turned.items()}})[0]["knobs"]
        helper.dials = {knob["id"] for knob in kept[name] if knob["look"] == "dial"}
        helper.stood = helper.stands = _stands(helper, turned)
        helper.named = kept[name]
    return kept[name]


def _stands(helper, turned: dict[int, float]) -> tuple:
    """What the names and texts of a plug-in's knobs hang on: its preset, and the choices made."""
    dials = getattr(helper, "dials", ())
    return helper.preset, tuple(sorted((knob, value) for knob, value in turned.items() if knob not in dials))


def _ready(helper, entry, preset: str, turned: dict[int, float]) -> None:
    """Have a plug-in write what it does for one node, whichever node it answered last."""
    _loaded(helper, entry, preset)
    if getattr(helper, "stood", None) != _stands(helper, turned):
        helper.__dict__.get("surveys", {}).pop((helper.preset, tuple(sorted(turned.items()))), None)
        _surveyed(helper, turned)


def _named(helper, turned: dict[int, float]) -> list[dict]:
    """The knobs by the names they go by with a node's choices made."""
    if getattr(helper, "stands", None) != _stands(helper, turned):
        return _surveyed(helper, turned)
    return helper.named


def opened(key: str, preset: str = "", knobs: str = "", wait: float = -1) -> dict:
    """What a panel draws: the plug-in, its knobs, where each stands and the presets that lie with it.

    Args:
        key: The plug-in's menu entry.
        preset: A preset's name, or empty.
        knobs: The text a node's panel keeps, whose knobs are set first.
        wait: Seconds to wait where it is playing, or ``-1`` for as long as it takes.

    Raises:
        PluginError: It could not be opened.
    """
    entry, turned = chosen(key), settings(knobs)
    with borrowed(entry, wait) as helper:
        info = _loaded(helper, entry, preset)
        catalogue.learned(entry, info["classes"])
        about, held = info["about"], _surveyed(helper, turned)
        named = catalogue.Entry(entry.key, about["name"] or entry.name, entry.sort, entry.path, about["id"], about["instrument"], about["vendor"])
        return {"name": about["name"], "vendor": about["vendor"], "version": about["version"], "instrument": about["instrument"],
                "knobs": held, "pages": layout.laid(held), "presets": catalogue.presets(named)}


def shown(key: str, knob: int, values: list[float], preset: str = "", knobs: str = "", wait: float = -1) -> list[str]:
    """What a plug-in writes for some values of one knob, with a node's preset and knobs."""
    entry, turned = chosen(key), settings(knobs)
    with borrowed(entry, wait) as helper:
        _ready(helper, entry, preset, turned)
        return helper.ask({"op": "text", "knob": int(knob), "values": [float(value) for value in values]})[0]["text"]


def typed(key: str, knob: int, words: str, preset: str = "", knobs: str = "", wait: float = -1) -> dict:
    """Where a plug-in puts a value a person typed, as ``{"at", "text"}``, ``at`` ``None`` where it cannot read it."""
    entry, turned = chosen(key), settings(knobs)
    with borrowed(entry, wait) as helper:
        _ready(helper, entry, preset, turned)
        answer = helper.ask({"op": "place", "knob": int(knob), "words": str(words)})[0]
        return {"at": answer["at"], "text": answer["text"]}


def named_knob(knobs: list[dict], name: str) -> int:
    """The number of the knob a person named, exactly or by the only one that holds the words.

    Raises:
        PluginError: None or several do.
    """
    wanted = " ".join(str(name).lower().split())
    if wanted.isdigit() and any(knob["id"] == int(wanted) for knob in knobs):
        return int(wanted)
    exact = [knob for knob in knobs if knob["name"].lower() == wanted]
    found = exact or [knob for knob in knobs if wanted and wanted in f"{knob['group']} {knob['name']}".lower()]
    if len(found) != 1:
        offered = ", ".join(knob["name"] for knob in (found or knobs)[:12])
        raise PluginError(f"{'several knobs hold' if found else 'no knob is called'} '{str(name)[:60]}'. "
                          f"{'They are' if found else 'Some there are'}: {offered}")
    return found[0]["id"]


def played(key: str, preset: str, knobs, rate: int, tempo: float, seconds: float, sound=None, score=None, moves=(), step=None):
    """Sound put through a plug-in, or notes played by one.

    Args:
        key: The plug-in's menu entry.
        preset: A preset's name, or empty.
        knobs: The text a node's panel keeps.
        rate: Samples a second.
        tempo: Beats a minute, which the plug-in's own rhythms follow.
        seconds: How long the answer is.
        sound: ``(2, samples)`` to change, or ``None``.
        score: Notes to play, or ``None``.
        moves: ``(knob name, seconds, values)`` of knobs that move by themselves.
        step: Called with the share done.

    Returns:
        ``((2, samples), facts)``.

    Raises:
        PluginError: The plug-in failed, or a knob could not be found.
    """
    entry, turned = chosen(key), settings(knobs)
    if not 0 < seconds <= MAX_SECONDS:
        raise PluginError(f"this would play for {seconds / 60:.0f} minutes, and {MAX_SECONDS / 60:.0f} is the most")
    notes = []
    if score is not None:
        if len(score.notes) > MAX_NOTES:
            raise PluginError(f"there are {len(score.notes):,} notes, and {MAX_NOTES:,} is the most")
        beat = score.beat
        notes = [[round(note.start * beat * rate), round((note.start + note.length) * beat * rate), max(0, min(127, round(note.pitch))),
                  round(note.strength, 4)] for note in score.notes]
    asked = {"op": "play", "rate": int(rate), "tempo": float(tempo), "samples": max(1, round(seconds * rate)), "notes": notes,
             "knobs": {str(knob): value for knob, value in turned.items()}}
    data = b""
    if sound is not None:
        data = np.ascontiguousarray(sound.to(torch.float32).cpu().numpy()).tobytes()
    with borrowed(entry) as helper:
        info = _loaded(helper, entry, preset)
        catalogue.learned(entry, info["classes"])
        about = info["about"]
        if score is not None and not about["instrument"]:
            raise PluginError(f"{about['name']} changes sound and plays no notes. Use it in Audio Plugin")
        if score is None and about["instrument"]:
            raise PluginError(f"{about['name']} is an instrument. Use it in Synth Plugin, with notes")
        moving, listed = {}, _named(helper, turned) if moves else ()
        for name, times, values in moves:
            if len(times) > MAX_POINTS:
                raise PluginError(f"the movement of '{str(name)[:60]}' has more than {MAX_POINTS:,} points")
            moving[str(named_knob(listed, name))] = [[float(when), min(1.0, max(0.0, float(value)))] for when, value in zip(times, values)]
        asked["moves"] = moving
        helper.stood = None
        answer, made = helper.ask(asked, data, PLAYING, step or (lambda share: None))
    out = torch.from_numpy(np.frombuffer(made, np.float32).reshape(2, -1).copy())
    if not bool(torch.isfinite(out).all()):
        raise PluginError(f"{about['name']} answered with numbers that are not sound. One of its knobs may be past what it can do")
    return out, {"name": about["name"], "vendor": about["vendor"], "latency": answer["latency"], "turned": len(turned), "moving": len(moving)}
