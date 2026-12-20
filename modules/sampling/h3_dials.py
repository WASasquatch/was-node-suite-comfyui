"""H3 Dials: steering directions for MiniMax H3 made from prompt pairs and added to every prompt token.

``post`` adds to the token refiner's output, ``pre`` to condition_proj's. Strengths follow beat keys, a curve or a mask.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np
import torch

from .. import deps, log

__all__ = ["BLENDS", "CURVES", "ENVELOPES", "DialEntry", "SEAMS", "apply", "block_count", "block_weights", "combine",
           "describe_entry", "dial_files", "dial_path", "drive_curve", "encode_mean", "is_dial", "load_dial", "make_dial",
           "make_picture_dial",
           "parse_pairs", "plot", "save_dial"]

logger = log.get_logger("sampling.h3_dials")

#: Where a dial is added: after the token refiner, or before it.
SEAMS = ("post", "pre")

#: The module each seam is filed under, and the key suffix a dial file stores it with.
TARGET = {"post": "token_refiner", "pre": "condition_proj"}
SUFFIX = {"post": "dials_shift", "pre": "diff_b"}

#: How a timed dial joins the dials before it: summed, laid over them, or held out of the constant sum.
BLENDS = ("add", "over", "hold")

#: Strength over the denoising steps for a dial with no drive: flat, gone by the midpoint, rising from the
#: midpoint, a triangle peaking midway, or a drawn curve.
ENVELOPES = ("constant", "early", "late", "bell", "manual")

#: Beat map curves a dial can follow.
CURVES = ("loudness", "onsets", "kick", "snare", "hi-hat", "notes", "beat", "downbeat", "low", "mid", "high")

#: Model family recorded in a dial file.
FAMILY = "MiniMax H3"

#: Frames per second of a MiniMax H3 clip, its audio latent rate, and pixel frames per latent frame.
FPS = 24.0
AUDIO_FPS = 40.0
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)

#: The transformer_options key holding a model's dials, the key of its model wrapper, and the key a call's
#: per-block prompt shifts ride under.
CHAIN_KEY = "was_h3_dials"
WRAPPER_KEY = "was_h3_dials"
BLOCKS_KEY = "was_h3_dials_blocks"

#: The model folder dials are read from, also the folder inside output and loras that holds them.
FOLDER = "dials"

#: Prompt pairs whose only difference is generic wording, for removing what every pair difference shares.
NUISANCE = (
    ("A cat on a chair.", "A cat on a chair, as shown in the picture."),
    ("A street at night.", "A street at night, clearly visible in this scene."),
    ("A woman walks home.", "A woman walks home, as described here in detail."),
    ("Two boats on a lake.", "Two boats on a lake, seen in the image."),
    ("An old man reads a book.", "An old man reads a book, in this particular shot."),
    ("A red car parks outside.", "A red car parks outside, exactly as it appears."),
    ("Rain falls on a roof.", "Rain falls on a roof, which the camera shows."),
    ("A dog runs on a beach.", "A dog runs on a beach, in the frame of the video."),
    ("A forest in the fog.", "A forest in the fog, rendered in this view."),
    ("A child laughs at a table.", "A child laughs at a table, as the scene depicts."),
    ("A train crosses a bridge.", "A train crosses a bridge, which we can see."),
    ("A lamp glows in a room.", "A lamp glows in a room, shown here on screen."),
)

#: Weighted words inside a prompt, ``(words:1.5)``.
WEIGHTED = re.compile(r"\(([^():]+):\s*(-?\d+(?:\.\d+)?)\)")


@dataclass
class Pair:
    """One prompt pair of a dial.

    Attributes:
        a: The prompt negative strength moves toward.
        b: The prompt positive strength moves toward.
        weight: How much the pair counts.
        hold: The hold group's name for a pair whose direction is removed, or None.
    """

    a: str
    b: str
    weight: float = 1.0
    hold: str | None = None


def parse_pairs(text: str, subjects: str = "") -> tuple[list[Pair], list[tuple[float, str]]]:
    """Pairs and prompt-set lines from a dial's text.

    Args:
        text: One pair per line as ``A ||| B``, ``A ||| B :: 2`` or ``! A ||| B`` / ``![group] A ||| B`` for a hold;
            ``+1 text`` / ``-1 text`` lines form two prompt sets; ``#`` starts a comment; ``{subject}`` expands.
        subjects: One subject per line, substituted for ``{subject}``.

    Returns:
        ``(pairs, sets)``: the pairs, and ``(sign weight, text)`` for each prompt-set line.

    Raises:
        ValueError: A line is neither a pair nor a set line, or nothing is left.
    """
    names = [s.strip() for s in (subjects or "").splitlines() if s.strip() and not s.strip().startswith("#")]
    pairs: list[Pair] = []
    sets: list[tuple[float, str]] = []
    for number, raw in enumerate((text or "").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        expanded = [line.replace("{subject}", s) for s in names] if "{subject}" in line and names else [line]
        for item in expanded:
            match = re.match(r"^([+-]\d+(?:\.\d+)?)\s+(.+)$", item)
            if match and "|||" not in item:
                sets.append((float(match.group(1)), match.group(2).strip()))
                continue
            hold = None
            if item.startswith("!"):
                group = re.match(r"^!\[([^\]]*)\]\s*", item)
                hold = group.group(1) if group else ""
                item = item[group.end():] if group else item[1:].strip()
            weight = 1.0
            if "::" in item:
                item, _, tail = item.rpartition("::")
                try:
                    weight = float(tail.strip())
                except ValueError as error:
                    raise ValueError(f"line {number}: the weight after `::` must be a number, as `:: 2`") from error
            if "|||" not in item:
                raise ValueError(f"line {number}: write a pair as `A ||| B`, or a prompt-set line as `+1 text`")
            a, b = (part.strip() for part in item.split("|||", 1))
            if not a or not b:
                raise ValueError(f"line {number}: both sides of `|||` need words")
            pairs.append(Pair(a, b, weight, hold))
    if not pairs and not sets:
        raise ValueError("the pairs hold no pair: write one per line as `A ||| B`, the two identical but for the quality")
    return pairs, sets


def _model_parts(model):
    """The H3 diffusion model of a ModelPatcher, refusing any other."""
    try:
        from comfy.ldm.minimax.model import MiniMaxH3Model
    except ImportError as error:
        raise ValueError("H3 Dials need a ComfyUI with MiniMax H3 support; update ComfyUI") from error
    if not hasattr(model, "get_model_object"):
        raise ValueError("H3 Dials take a MiniMax H3 model: connect the loader of the H3 transformer, after any LoRA")
    net = model.get_model_object("diffusion_model")
    if not isinstance(net, MiniMaxH3Model):
        raise ValueError("H3 Dials take a MiniMax H3 model: connect the loader of the H3 transformer, after any LoRA")
    return net


def _states(clip, text: str, images=None) -> torch.Tensor:
    """The text encoder's states for one prompt and its pictures, ``[L, text_dim]``."""
    tokens = clip.tokenize(text, images=list(images or []))
    cond = clip.encode_from_tokens_scheduled(tokens)
    return cond[0][0][0]


def _seam_mean(model, states: torch.Tensor, seam: str) -> torch.Tensor:
    """Encoder states carried to a seam and averaged over their tokens, float32 on the CPU."""
    import comfy.model_management

    net = _model_parts(model)
    device = comfy.model_management.get_torch_device()
    dtype = getattr(model.model, "manual_cast_dtype", None) or model.model.get_dtype()
    with torch.no_grad():
        x = net.condition_proj(states.to(device=device, dtype=dtype))
        if seam == "post":
            x = net.token_refiner(x)
        x = x.reshape(-1, x.shape[-1])
    return x.float().mean(dim=0).cpu()


def make_picture_dial(model, clip, pictures_a: torch.Tensor, pictures_b: torch.Tensor, framing: str, seam: str,
                      name: str = "", info: dict | None = None) -> tuple[dict, str]:
    """A dial from two groups of pictures under one framing line.

    Args:
        model: A loaded MiniMax H3 ModelPatcher.
        clip: The H3 text encoder.
        pictures_a: IMAGE ``[N, H, W, 3]``: what negative strength moves toward.
        pictures_b: IMAGE ``[M, H, W, 3]``: what positive strength moves toward.
        framing: The prompt every picture is read under.
        seam: An entry of :data:`SEAMS`.
        name: The dial's name.
        info: Labels and strengths stored as ``dial_info``.

    Returns:
        ``(dial, report)``.

    Raises:
        ValueError: A group is empty, or the model is not MiniMax H3.
    """
    if seam not in SEAMS:
        raise ValueError(f"seam {seam!r} is not one of {', '.join(SEAMS)}")
    if pictures_a is None or pictures_b is None or int(pictures_a.shape[0]) < 1 or int(pictures_b.shape[0]) < 1:
        raise ValueError("pictures_a and pictures_b each need at least one picture")
    means_a = [_seam_mean(model, _states(clip, framing, [pictures_a[i:i + 1]]), seam) for i in range(pictures_a.shape[0])]
    means_b = [_seam_mean(model, _states(clip, framing, [pictures_b[i:i + 1]]), seam) for i in range(pictures_b.shape[0])]
    vec = torch.stack(means_b).mean(dim=0) - torch.stack(means_a).mean(dim=0)
    if len(means_a) == len(means_b) and len(means_a) > 1:
        diffs = [b - a for a, b in zip(means_a, means_b)]
        agreement = f"{float(np.mean([torch.nn.functional.cosine_similarity(d, vec, dim=0).item() for d in diffs])):.3f}"
    else:
        agreement = "n/a"
    meta = {
        "name": name or "h3_picture_dial", "inject": "post_refiner" if seam == "post" else "pre_refiner",
        "model_family": FAMILY, "format": "WAS H3 Dials v1", "n_pairs": str(min(len(means_a), len(means_b))),
        "pair_agreement_cos": agreement, "debias_removed": "off", "source": "pictures",
        "pictures": json.dumps({"a": len(means_a), "b": len(means_b), "framing": framing[:500]}),
    }
    if info:
        meta["dial_info"] = json.dumps({"version": 2, **info})
    dial = {"vec": vec.float().cpu(), "target": TARGET[seam], "mode": seam, "meta": meta}
    report = (f"{meta['name']}: {seam} seam, {len(means_a)} picture(s) against {len(means_b)}; pair agreement "
              f"{agreement}{' (above 0.6 is a clean direction)' if agreement != 'n/a' else ' (groups of unequal size)'}; "
              f"size {float(vec.norm()):.1f}")
    return dial, report


def encode_mean(model, clip, text: str, seam: str) -> torch.Tensor:
    """A prompt's token mean at a seam, float32 on the CPU.

    Args:
        model: A loaded MiniMax H3 ModelPatcher.
        clip: The H3 text encoder.
        text: The prompt; ``(words:w)`` spans count ``w`` times what they add.
        seam: An entry of :data:`SEAMS`.

    Returns:
        A ``[hidden]`` tensor.
    """
    import comfy.model_management

    net = _model_parts(model)
    spans = list(WEIGHTED.finditer(text))
    plain = WEIGHTED.sub(lambda m: m.group(1), text)
    device = comfy.model_management.get_torch_device()
    dtype = getattr(model.model, "manual_cast_dtype", None) or model.model.get_dtype()

    def mean_of(prompt):
        states = _states(clip, prompt)
        with torch.no_grad():
            x = net.condition_proj(states.to(device=device, dtype=dtype))
            if seam == "post":
                x = net.token_refiner(x)
            x = x.reshape(-1, x.shape[-1])
        return x.float().mean(dim=0).cpu()

    full = mean_of(plain)
    for span in spans:
        weight = float(span.group(2))
        without = WEIGHTED.sub(lambda m: "" if m.start() == span.start() else m.group(1), text)
        without = re.sub(r"\s{2,}", " ", without).strip()
        full = full + (weight - 1.0) * (full - mean_of(without))
    return full


def _basis(directions: list[torch.Tensor]) -> list[torch.Tensor]:
    """An orthonormal float64 basis of the span of ``directions``."""
    basis = []
    for d in directions:
        d = d.double()
        for b in basis:
            d = d - (d @ b) * b
        norm = float(d.norm())
        if norm > 1e-8:
            basis.append(d / norm)
    return basis


def _project_out(vec: torch.Tensor, directions: list[torch.Tensor], dtype=torch.float32) -> torch.Tensor:
    """``vec``, one vector or one per row, with the span of ``directions`` removed."""
    out = vec.double()
    for b in _basis(directions):
        b = b.to(out.device)
        out = out - (out @ b).unsqueeze(-1) * b
    return out.to(dtype)


def make_dial(model, clip, text: str, subjects: str, seam: str, debias: bool, nuisance_dims: int,
              name: str = "", info: dict | None = None) -> tuple[dict, str]:
    """A dial from prompt pairs.

    Args:
        model: A loaded MiniMax H3 ModelPatcher.
        clip: The H3 text encoder.
        text: The pairs, as :func:`parse_pairs` reads them.
        subjects: Subjects for ``{subject}``.
        seam: An entry of :data:`SEAMS`.
        debias: Whether the directions every wording change shares are removed.
        nuisance_dims: How many of those directions are removed.
        name: The dial's name.
        info: Labels and strengths stored as ``dial_info``.

    Returns:
        ``(dial, report)``.

    Raises:
        ValueError: The pairs are malformed, or the model is not MiniMax H3.
    """
    if seam not in SEAMS:
        raise ValueError(f"seam {seam!r} is not one of {', '.join(SEAMS)}")
    pairs, sets = parse_pairs(text, subjects)
    cache: dict[str, torch.Tensor] = {}

    def enc(prompt):
        if prompt not in cache:
            cache[prompt] = encode_mean(model, clip, prompt, seam)
        return cache[prompt]

    steer = [p for p in pairs if p.hold is None]
    diffs = [(enc(p.b) - enc(p.a)) * p.weight for p in steer]
    total = sum(abs(p.weight) for p in steer)
    vec = sum(diffs) / total if diffs else None
    if sets:
        plus = [w * enc(t) for w, t in sets if w > 0]
        minus = [-w * enc(t) for w, t in sets if w < 0]
        wp = sum(w for w, _ in sets if w > 0)
        wm = sum(-w for w, _ in sets if w < 0)
        if not plus or not minus:
            raise ValueError("prompt sets need both `+` and `-` lines")
        side = sum(plus) / wp - sum(minus) / wm
        vec = side if vec is None else vec + side
    if vec is None:
        raise ValueError("every pair is a hold pair: add at least one `A ||| B` pair to steer")
    agreement = (float(np.mean([torch.nn.functional.cosine_similarity(d, vec, dim=0).item() for d in diffs]))
                 if len(diffs) > 1 else 1.0)
    before = float(vec.norm())
    removed = "off"
    if debias and nuisance_dims > 0:
        noise = torch.stack([enc(b) - enc(a) for a, b in NUISANCE])
        _, _, v = torch.linalg.svd(noise.double(), full_matrices=False)
        cleaned = _project_out(vec, [v[i].float() for i in range(min(int(nuisance_dims), v.shape[0]))])
        removed = f"{1.0 - float(cleaned.norm()) ** 2 / max(before ** 2, 1e-12):.3f}"
        vec = cleaned
    groups: dict[str, list[torch.Tensor]] = {}
    for p in pairs:
        if p.hold is not None:
            groups.setdefault(p.hold, []).append((enc(p.b) - enc(p.a)) * p.weight)
    if groups:
        vec = _project_out(vec, [sum(ds) / len(ds) for ds in groups.values()])
    meta = {
        "name": name or "h3_dial", "inject": "post_refiner" if seam == "post" else "pre_refiner",
        "model_family": FAMILY, "format": "WAS H3 Dials v1", "n_pairs": str(len(steer)),
        "pair_agreement_cos": f"{agreement:.3f}", "debias_removed": removed,
        "pairs": json.dumps([[p.a, p.b] for p in steer][:64]),
    }
    if info:
        meta["dial_info"] = json.dumps({"version": 2, **info})
    dial = {"vec": vec.float().cpu(), "target": TARGET[seam], "mode": seam, "meta": meta}
    report = (f"{meta['name']}: {seam} seam, {len(steer)} pair(s){f', {len(sets)} set line(s)' if sets else ''}, "
              f"{sum(len(v) for v in groups.values())} hold pair(s); pair agreement {agreement:.3f} "
              f"(above 0.6 is a clean direction); wording shift removed {removed}; size {float(vec.norm()):.1f}")
    return dial, report


def is_dial(value) -> bool:
    """Whether a value is a dial as H3 Load Dial, H3 Make Dial and H3 Combine Dials answer it."""
    return isinstance(value, dict) and isinstance(value.get("vec"), torch.Tensor) and value.get("mode") in SEAMS


def combine(a: dict, b: dict, weight_a: float, weight_b: float, orthogonalize: bool,
            name: str = "") -> tuple[dict, str]:
    """One dial from two: ``weight_a * a + weight_b * b``, optionally with b's direction taken out of a first.

    Raises:
        ValueError: A value is not a dial, or the two sit at different seams or have different widths.
    """
    if not (is_dial(a) and is_dial(b)):
        raise ValueError("dial_a and dial_b each take a dial from H3 Load Dial, H3 Make Dial or H3 Combine Dials")
    if a["mode"] != b["mode"]:
        raise ValueError(f"the dials sit at different seams ({a['mode']} and {b['mode']}); combine two of one seam")
    if a["vec"].numel() != b["vec"].numel():
        raise ValueError(f"the dials hold {a['vec'].numel()} and {b['vec'].numel()} values; they were made for "
                         f"different models")
    first = a["vec"].double()
    second = b["vec"].double()
    if orthogonalize:
        first = _project_out(first, [second], torch.float64)
    vec = float(weight_a) * first + float(weight_b) * second
    name_a = (a.get("meta") or {}).get("name", "a")
    name_b = (b.get("meta") or {}).get("name", "b")
    overlap = float(torch.nn.functional.cosine_similarity(a["vec"].double(), b["vec"].double(), dim=0))
    meta = {
        "name": name or f"{name_a}_{name_b}", "inject": "post_refiner" if a["mode"] == "post" else "pre_refiner",
        "model_family": FAMILY, "format": "WAS H3 Dials v1",
        "combined_from": json.dumps({"a": name_a, "b": name_b, "weight_a": float(weight_a),
                                     "weight_b": float(weight_b), "orthogonalize": bool(orthogonalize)}),
    }
    dial = {"vec": vec.float().cpu(), "target": a["target"], "mode": a["mode"], "meta": meta}
    report = (f"{meta['name']}: {weight_a:g} x {name_a} {'(with ' + name_b + ' taken out) ' if orthogonalize else ''}"
              f"+ {weight_b:g} x {name_b}; the two overlap {overlap:.3f} (cosine); size {float(vec.norm()):.1f}")
    return dial, report


def save_dial(dial: dict, path: str) -> None:
    """Write a dial file: one ``diffusion_model.<target>.<suffix>`` tensor and its metadata."""
    from safetensors.torch import save_file

    key = f"diffusion_model.{dial['target']}.{SUFFIX[dial['mode']]}"
    meta = {str(k): str(v) for k, v in (dial.get("meta") or {}).items()}
    save_file({key: dial["vec"].to(torch.bfloat16).contiguous()}, path, metadata=meta)


def load_dial(path: str) -> dict:
    """Read a dial file.

    Raises:
        ValueError: The file holds anything but one dial tensor, or a dial for another model family.
    """
    from safetensors import safe_open

    with safe_open(path, "pt") as handle:
        keys = list(handle.keys())
        if len(keys) != 1 or not keys[0].startswith("diffusion_model."):
            raise ValueError(f"{os.path.basename(path)} is not a dial file: it should hold one "
                             f"`diffusion_model.<module>.<dials_shift|diff_b>` tensor")
        vec = handle.get_tensor(keys[0]).float()
        meta = dict(handle.metadata() or {})
    target, suffix = keys[0][len("diffusion_model."):].rsplit(".", 1)
    mode = {v: k for k, v in SUFFIX.items()}.get(suffix)
    if mode is None:
        raise ValueError(f"{os.path.basename(path)}: `{suffix}` is not a dial key suffix")
    family = meta.get("model_family", FAMILY)
    if family != FAMILY:
        raise ValueError(f"{os.path.basename(path)} is a {family} dial; H3 Dials apply MiniMax H3 dials only")
    meta.setdefault("name", os.path.splitext(os.path.basename(path))[0])
    return {"vec": vec, "target": target, "mode": mode, "meta": meta}


#: Seconds a listing of the output folder's dials is reused, and the listing held.
LISTING_SECONDS = 5.0
_listing: tuple[float, tuple[str, ...]] = (0.0, ())


def _output_dials() -> list[str]:
    """``name [output]`` for each dial file in the output folder's dials folder, memoized briefly."""
    import time

    global _listing
    now = time.monotonic()
    if now < _listing[0]:
        return list(_listing[1])
    import folder_paths

    out = os.path.join(folder_paths.get_output_directory(), FOLDER)
    names = tuple(sorted(f"{n} [output]" for n in os.listdir(out) if n.endswith(".safetensors"))) \
        if os.path.isdir(out) else ()
    _listing = (now + LISTING_SECONDS, names)
    return list(names)


def _register_folder() -> bool:
    """Register the ``dials`` model folder: ``models/dials`` and the ``dials`` folder inside each loras folder."""
    try:
        import folder_paths
    except ImportError:
        return False
    from ..model import model_directories

    model_directories(FOLDER)
    known = {os.path.normcase(p) for p in folder_paths.get_folder_paths(FOLDER)}
    for root in folder_paths.get_folder_paths("loras"):
        inner = os.path.join(root, FOLDER)
        if os.path.normcase(inner) not in known and os.path.isdir(inner):
            folder_paths.add_model_folder_path(FOLDER, inner, is_default=False)
            known.add(os.path.normcase(inner))
    return True


def dial_files() -> list[str]:
    """Dial files in the dials folders, then ``... [output]`` for those in the output folder's dials folder."""
    names = []
    try:
        if _register_folder():
            import folder_paths

            for name in folder_paths.get_filename_list(FOLDER):
                name = name.replace("\\", "/")
                if name.lower().endswith(".safetensors") and not any(p.startswith("_") for p in name.split("/")):
                    names.append(name)
            names.sort()
        names += _output_dials()
    except Exception as error:
        logger.debug("dial files could not be listed: %s", error)
    return names


def dial_path(label: str) -> str:
    """The file a dial menu entry names, inside the dials folders or the output folder's dials folder.

    Raises:
        ValueError: The entry names no dial file there.
    """
    import folder_paths

    if label.endswith(" [output]"):
        from ..util import sandbox

        name = label[: -len(" [output]")]
        return str(sandbox.resolve_read_file(os.path.join(folder_paths.get_output_directory(), FOLDER), name))
    _register_folder()
    path = folder_paths.get_full_path(FOLDER, label)
    if not path:
        raise ValueError(f"no dial file `{label}` in ComfyUI/models/dials or a dials folder inside a loras folder; "
                         f"pick one from the menu")
    return path


@dataclass
class DialEntry:
    """One dial on a model.

    Attributes:
        vec: The direction, float32.
        mode: An entry of :data:`SEAMS`.
        name: The dial's name, for reports.
        strength: Multiplier on the direction.
        blend: An entry of :data:`BLENDS`.
        envelope: An entry of :data:`ENVELOPES`, for a dial with no drive.
        steps: Steps a timed dial is blended on, from the first; 0 for every step.
        curve: Strength per clip frame at 24 fps, 0 to 1, or None for no drive.
        mask: ``[N, H, W]`` per clip frame, or None.
        start_frame: The clip frame the sampled latent starts on.
        audio: ``follow`` or ``protect``: whether the sound follows the curve.
        positive_only: Whether only the positive branch is steered.
        group: Dials sharing a drive share one model call.
        envelope_points: The ``manual`` envelope's curve points on 0 to 255, or None for flat.
        blocks: Strength per transformer block, 0 to 2, or None for the plain prompt shift.
    """

    vec: torch.Tensor
    mode: str
    name: str
    strength: float
    blend: str = "add"
    envelope: str = "constant"
    steps: int = 6
    curve: np.ndarray | None = None
    mask: torch.Tensor | None = None
    start_frame: int = 0
    audio: str = "protect"
    positive_only: bool = False
    group: str = ""
    envelope_points: tuple | None = None
    blocks: tuple[float, ...] | None = None
    _cells: dict = field(default_factory=dict)

    @property
    def timed(self) -> bool:
        """Whether the dial follows a drive."""
        return self.curve is not None or self.mask is not None


def drive_curve(keys=None, beats=None, curve: str = "loudness") -> np.ndarray | None:
    """Strength per clip frame at 24 fps: beat keys' envelope as it is, else a beat map curve scaled to 0 to 1.

    Returns:
        The values, or None when neither keys nor beats is given.
    """
    if keys is not None:
        source, rate, scale = np.asarray(keys.envelope or [], dtype=np.float64), float(keys.fps), False
    elif beats is not None:
        if curve == "loudness":
            source = np.asarray(beats.energy or [], dtype=np.float64)
        elif curve == "onsets":
            source = np.asarray(beats.onset or [], dtype=np.float64)
        else:
            found = (beats.curves or {}).get(curve)
            if found is None:
                held = ", ".join(sorted((beats.curves or {}).keys())) or "none"
                raise ValueError(f"the beat map holds no `{curve}` curve (it holds: {held}); pick another curve, or "
                                 f"run Audio Beat Map again for the newer curves")
            source = np.asarray(found, dtype=np.float64)
        rate, scale = float(beats.fps), True
    else:
        return None
    if source.size == 0:
        return np.zeros(1, dtype=np.float32)
    frames = max(1, int(round(source.size / rate * FPS)))
    when = np.arange(frames) / FPS * rate
    out = np.interp(when, np.arange(source.size, dtype=np.float64), source)
    if scale:
        out = np.clip(out, 0.0, None)
        top = float(out.max())
        out = out / top if top > 0 else out
    return out.astype(np.float32)


def _latent_starts(total_latent: int) -> list[int]:
    """Pixel frame each latent frame starts at, and the clip's pixel length last."""
    starts = [0]
    for k in range(int(total_latent)):
        starts.append(starts[-1] + FRAME_PER_TOKEN[k % len(FRAME_PER_TOKEN)])
    return starts


def _envelope(kind: str, progress: float, points=None) -> float:
    """An envelope's gain at a share of the steps, 0 at the first model step and 1 at the last."""
    p = min(max(float(progress), 0.0), 1.0)
    if kind == "early":
        return max(0.0, 1.0 - 2.0 * p)
    if kind == "late":
        return max(0.0, 2.0 * p - 1.0)
    if kind == "bell":
        return 1.0 - abs(2.0 * p - 1.0)
    if kind == "manual":
        from ..lora import curve as lora_curve

        return float(lora_curve.share(points, p))
    return 1.0


def _position(transformer_options, sigma) -> tuple[int, float, int]:
    """This call's step, how far it sits toward the next step (0 to 1), and the run's model step count."""
    sigmas = transformer_options.get("sample_sigmas")
    if sigmas is None or len(sigmas) < 2:
        return 0, 0.0, 1
    s = float(sigma.flatten()[0])
    values = [float(v) for v in sigmas]
    count = len(values) - 1
    for k in range(count):
        if abs(s - values[k]) <= 1e-5 * max(1.0, abs(values[k])):
            return k, 0.0, count
    if s >= values[0]:
        return 0, 0.0, count
    for k in range(count):
        high, low = values[k], values[k + 1]
        if high > s > low:
            return k, (high - s) / (high - low), count
    return count - 1, 0.0, count


def _gain(entry: "DialEntry", step: int, frac: float, count: int) -> float:
    """A steady dial's envelope gain for a call between step ``step`` and the next."""

    def at(k):
        return _envelope(entry.envelope, k / (count - 1) if count > 1 else 0.0, entry.envelope_points)

    here = at(step)
    if frac <= 0.0 or step + 1 >= count:
        return here
    return here + (at(step + 1) - here) * frac


def _weights(entry: DialEntry, video, audio, transformer_options):
    """Per-element weights of a timed dial for this call: video ``[1, 1, T, H, W]``, audio shaped to broadcast."""
    tokens, high, wide = (int(s) for s in video.shape[2:5])
    window = transformer_options.get("context_window")
    index = list(getattr(window, "index_list", None) or ())
    total = int(getattr(window, "total_frames", 0) or 0) if index else tokens
    total = total or tokens
    index = index if len(index) == tokens else list(range(tokens))
    starts = _latent_starts(total)
    if entry.curve is not None:
        curve = entry.curve
        per = []
        for k in index:
            a, b = starts[k] + entry.start_frame, starts[k + 1] + entry.start_frame
            seg = curve[min(a, curve.size - 1):max(min(b, curve.size), min(a, curve.size - 1) + 1)]
            per.append(float(seg.mean()) if seg.size else float(curve[-1]))
        time_w = torch.tensor(per, dtype=torch.float32)[:, None, None]
    else:
        time_w = torch.ones((tokens, 1, 1), dtype=torch.float32)
    if entry.mask is not None:
        key = (total, high, wide)
        if key not in entry._cells:
            from ..latent import h3_pin

            entry._cells = {key: h3_pin.redraw_cells(entry.mask, entry.start_frame, total, high, wide)}
        space_w = entry._cells[key][index]
    else:
        space_w = torch.ones((tokens, 1, 1), dtype=torch.float32)
    video_w = (time_w * space_w)[None, None].to(device=video.device, dtype=video.dtype)
    audio_w = None
    if audio is not None:
        steps = int(audio.shape[-1])
        shape = (1,) * (audio.dim() - 1) + (steps,)
        if entry.audio == "follow" and entry.curve is not None:
            seconds = (np.arange(steps) / AUDIO_FPS) + entry.start_frame / FPS
            if len(index) != tokens or index[0] != 0:
                seconds = seconds + starts[index[0]] / FPS
            vals = np.interp(seconds * FPS, np.arange(entry.curve.size), entry.curve)
            audio_w = torch.tensor(vals, dtype=audio.dtype, device=audio.device).view(shape)
        elif entry.audio == "follow":
            # A dial driven by a mask alone steers the whole soundtrack.
            audio_w = torch.ones(shape, dtype=audio.dtype, device=audio.device)
        else:
            audio_w = torch.zeros(shape, dtype=audio.dtype, device=audio.device)
    return video_w, audio_w


def _shift(entries, scale_of, device) -> torch.Tensor | None:
    """The float64 prompt shift of the dials without block strengths, each scaled by ``scale_of(entry)``."""
    out = None
    for e in entries:
        s = float(e.strength) * float(scale_of(e))
        if s == 0.0 or e.mode != "post" or e.blocks is not None:
            continue
        add = e.vec.to(device=device, dtype=torch.float64) * s
        out = add if out is None else out + add
    return out


def _block_shift(entries, scale_of, device) -> torch.Tensor | None:
    """Per block, the float64 shift dials with block strengths add to the prompt rows, ``[blocks, width]``.

    Returns:
        Row ``i`` holds ``(w_i - w_(i-1))`` times each dial's strength, ``w_(-1)`` being 0; None for no such dial.
    """
    out = None
    for e in entries:
        s = float(e.strength) * float(scale_of(e))
        if s == 0.0 or e.mode != "post" or e.blocks is None:
            continue
        weights = torch.tensor(e.blocks, dtype=torch.float64, device=device)
        rise = torch.diff(weights, prepend=torch.zeros(1, dtype=torch.float64, device=device))
        add = rise[:, None] * (e.vec.to(device=device, dtype=torch.float64) * s)[None, :]
        out = add if out is None else out + add
    return out


class _BlockShift:
    """A block patch adding the call's per-block prompt shift to the prompt rows before the block runs."""

    def __init__(self, index: int, previous=None):
        self.index = int(index)
        self.previous = previous
        self.was_h3_dials = True

    def __call__(self, args, extra_args):
        rows = (args.get("transformer_options") or {}).get(BLOCKS_KEY)
        delta = rows.get(self.index) if rows else None
        if delta is not None:
            h = args["img"]
            for a, b, kind in args["layout"].segments:
                if kind == "text":
                    h[a:b].add_(delta)
        if self.previous is None:
            return extra_args["original_block"](args)
        return self.previous(args, extra_args)

    def to(self, device_or_dtype):
        """Pass a device or dtype move on to the replacement this one wraps."""
        if hasattr(self.previous, "to"):
            self.previous = self.previous.to(device_or_dtype)
        return self

    def models(self) -> list:
        """Whatever the wrapped replacement loads."""
        return self.previous.models() if hasattr(self.previous, "models") else []

    def cleanup(self):
        """Pass cleanup on to the wrapped replacement."""
        if hasattr(self.previous, "cleanup"):
            self.previous.cleanup()


def _after_refiner(refiner, state: dict):
    """A hook adding ``state['post']`` to the refiner's output, for a call that refines its own prompt."""

    def after(module, args, kwargs, out):
        if state["post"] is None:
            return None
        return out + state["post"].to(device=out.device, dtype=out.dtype)

    return refiner.register_forward_hook(after, with_kwargs=True)


def _streams(packed, shapes) -> list[torch.Tensor]:
    """The streams of a packed latent, video first, or the latent alone."""
    if shapes is not None and len(shapes) > 1:
        import comfy.utils

        return comfy.utils.unpack_latents(packed, shapes)
    return [packed]


def _wrapper(executor, x, sigma, c_concat, c_crossattn, control, transformer_options, **kwargs):
    """Run a model call with its steady dials, plus one call per driven group blended in by its weights."""
    every = [e for e in (transformer_options.get(CHAIN_KEY) or ()) if e.mode == "post"]
    chain = [e for e in every if e.blend != "hold"]
    holds = [e.vec for e in every if e.blend == "hold"]
    branch = transformer_options.get("cond_or_uncond") or [0]
    if not all(int(b) == 0 for b in branch):
        chain = [e for e in chain if not e.positive_only]
    step, frac, count = _position(transformer_options, sigma)
    steady = [e for e in chain if not e.timed]
    timed = [e for e in chain if e.timed and (e.steps <= 0 or step < e.steps)]
    base = getattr(executor, "class_obj", None)
    net = getattr(base, "diffusion_model", None)
    width = int(getattr(net, "hidden_size", -1))
    refined = c_crossattn is not None and int(c_crossattn.shape[-1]) == width
    dtype = c_crossattn.dtype if c_crossattn is not None else x.dtype
    device = x.device
    work = deps.float64_device()

    def scale(e):
        return _gain(e, step, frac, count)

    base_post = _shift(steady, scale, work)
    base_blocks = _block_shift(steady, scale, work)
    if holds:
        base_post = None if base_post is None else _project_out(base_post, holds, torch.float64)
        base_blocks = None if base_blocks is None else _project_out(base_blocks, holds, torch.float64)
    state = {"post": None}
    handles = [] if refined or net is None else [_after_refiner(net.token_refiner, state)]

    def run(post, blocks):
        options = transformer_options
        if blocks is not None:
            # Rows are moved to the model's device and dtype here, outside the forward's recorded allocations.
            keep = (blocks.abs().amax(dim=1) > 0).tolist()
            cast = blocks.to(device=device, dtype=dtype)
            options = dict(transformer_options)
            options[BLOCKS_KEY] = {i: cast[i] for i, on in enumerate(keep) if on}
        if refined:
            shifted = c_crossattn if post is None else c_crossattn + post.to(c_crossattn.device, c_crossattn.dtype)
            return executor(x, sigma, c_concat, shifted, control, options, **kwargs)
        state["post"] = post
        return executor(x, sigma, c_concat, c_crossattn, control, options, **kwargs)

    def plus(a, b):
        return b if a is None else (a if b is None else a + b)

    try:
        if not timed:
            return run(base_post, base_blocks)
        groups: dict[str, list[DialEntry]] = {}
        for e in timed:
            groups.setdefault(e.group, []).append(e)
        shapes = kwargs.get("latent_shapes")
        out0 = run(base_post, base_blocks)
        first = _streams(out0, shapes)
        acc = None
        for members in groups.values():
            video_w, audio_w = _weights(members[0], first[0], first[1] if len(first) > 1 else None,
                                        transformer_options)
            # A drive at zero on this call costs no model call.
            if not bool(video_w.any()) and (audio_w is None or not bool(audio_w.any())):
                continue
            post, blocks = _shift(members, lambda e: 1.0, work), _block_shift(members, lambda e: 1.0, work)
            if holds:
                post = None if post is None else _project_out(post, holds, torch.float64)
                blocks = None if blocks is None else _project_out(blocks, holds, torch.float64)
            got = _streams(run(plus(base_post, post), plus(base_blocks, blocks)), shapes)
            acc = [s.clone() for s in first] if acc is None else acc
            over = members[0].blend == "over"
            acc[0] = acc[0] + video_w * (got[0] - (acc[0] if over else first[0]))
            if audio_w is not None:
                acc[1] = acc[1] + audio_w * (got[1] - (acc[1] if over else first[1]))
        if acc is None:
            return out0
        if len(acc) > 1:
            import comfy.utils

            return comfy.utils.pack_latents(acc)[0]
        return acc[0]
    finally:
        for handle in handles:
            handle.remove()


def block_weights(text: str, count: int) -> tuple[float, ...] | None:
    """Strength per transformer block from rules such as ``blocks.0-24=1;blocks.25-49=0``.

    Args:
        text: Rules separated by ``;``, later rules winning, 0 to 2 each; empty for every block at 1.
        count: The model's block count.

    Returns:
        One weight per block, or None where every block is at 1.
    """
    from ..lora import blocks as lora_blocks

    rules = lora_blocks.parse(text)
    if not rules:
        return None
    weights = tuple(float(lora_blocks.factor(rules, f"blocks.{i}.attn")) for i in range(int(count)))
    return None if all(w == 1.0 for w in weights) else weights


def block_count(model) -> int:
    """How many transformer blocks an H3 model has."""
    return len(_model_parts(model).blocks)


def apply(model, entry: DialEntry):
    """A clone of an H3 model carrying one more dial.

    Raises:
        ValueError: The model is not MiniMax H3, the dial's size is not the model's, or a pre-seam dial is asked
            for something only a post-seam dial does.
    """
    import comfy.patcher_extension

    net = _model_parts(model)
    width = int(net.hidden_size)
    if int(entry.vec.numel()) != width:
        raise ValueError(f"the dial {entry.name} holds {entry.vec.numel()} values and this H3 model's prompt width is "
                         f"{width}; it was made for another model")
    if entry.mode == "pre" and (entry.timed or entry.blend == "hold" or entry.envelope != "constant"
                                or entry.blocks is not None):
        raise ValueError(
            f"{entry.name} is a pre-seam dial, which sets condition_proj's bias at one strength for the whole run: "
            f"it takes no keys, beats, mask, envelope, hold or block strengths. Make it with seam `post` to drive it"
        )
    if entry.timed and type(net).__name__ == "MiniMaxH3ImageModel":
        raise ValueError(f"{entry.name} follows keys, beats or a mask, and the MiniMax H3 image model makes one picture "
                         f"with no clip to follow; leave keys, beats and mask unwired to steer a picture")
    if entry.blocks is not None and len(entry.blocks) != len(net.blocks):
        raise ValueError(f"{entry.name} carries {len(entry.blocks)} block strengths and this model has "
                         f"{len(net.blocks)} blocks")
    patched = model.clone()
    if entry.mode == "pre":
        patched.add_patches({"diffusion_model.condition_proj.bias": ("diff", (entry.vec.clone(),))},
                            strength_patch=float(entry.strength))
    options = dict(patched.model_options.get("transformer_options", {}))
    options[CHAIN_KEY] = tuple(options.get(CHAIN_KEY, ())) + (entry,)
    patched.model_options["transformer_options"] = options
    if entry.blocks is not None:
        for index in range(len(net.blocks)):
            held = patched.model_options["transformer_options"].get("patches_replace", {}).get("dit", {})
            previous = held.get(("double_block", index))
            if getattr(previous, "was_h3_dials", False):
                continue
            patched.set_model_patch_replace(_BlockShift(index, previous), "dit", "double_block", index)
    patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, WRAPPER_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, WRAPPER_KEY, _wrapper)
    return patched


def _font(size: int):
    """PIL's own face at a pixel size, or its fixed bitmap face where that cannot scale."""
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _wrapped(draw, text: str, x: int, y: int, width: int, font) -> None:
    """Write text from a point, broken onto a second line where it runs past ``width``."""
    words, lines = text.split(), [""]
    for word in words:
        trial = f"{lines[-1]} {word}".strip()
        if draw.textlength(trial, font=font) > width and lines[-1] and len(lines) < 2:
            lines.append(word)
        else:
            lines[-1] = trial
    step = getattr(font, "size", 11) + 4
    for i, line in enumerate(lines):
        draw.text((x, y + i * step), line, fill=(230, 232, 238), font=font)


def _blocks_text(weights) -> str:
    """Block strengths as runs, as ``0-24 at 1, 25-49 at 0``."""
    runs, first = [], 0
    for i in range(1, len(weights) + 1):
        if i == len(weights) or weights[i] != weights[first]:
            span = f"{first}" if i - 1 == first else f"{first}-{i - 1}"
            runs.append(f"{span} at {weights[first]:g}")
            first = i
    return ", ".join(runs)


def plot(entry: DialEntry, width: int = 960, height: int = 300) -> torch.Tensor:
    """The dial's strength across its drive's frames, or across the steps for a steady dial.

    Args:
        entry: The dial.
        width: Picture width.
        height: Picture height.

    Returns:
        An IMAGE tensor ``[1, height, width, 3]``.
    """
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (width, height), (18, 20, 26))
    draw = ImageDraw.Draw(canvas, "RGBA")
    left, right, top, bottom = 14, width - 14, 44, height - 30
    title_font, label_font = _font(19), _font(15)
    strength = float(entry.strength)
    series: list[tuple[list[float], tuple, int, tuple | None]] = []
    marks: list[tuple[int, str, tuple]] = []
    labels: list[tuple[int, str]] = []
    count = 2
    if entry.blend == "hold":
        title = f"{entry.name}: held out of the other dials, strength unused"
    elif entry.timed:
        drive = entry.curve if entry.curve is not None else np.ones(1, dtype=np.float32)
        cover = None if entry.mask is None else entry.mask.float().mean(dim=(1, 2)).numpy()
        count = max(int(drive.size), 1 if cover is None else int(cover.size))
        if cover is not None and cover.size == 1:
            cover = np.full(count, float(cover[0]), dtype=np.float32)
        weight = np.array([float(drive[min(f, drive.size - 1)]) for f in range(count)], dtype=np.float32)
        if cover is not None:
            weight = weight * np.array([float(cover[min(f, cover.size - 1)]) for f in range(count)], dtype=np.float32)
            series.append((list(cover * strength), (110, 170, 236, 200), 1, None))
        series.append((list(weight * strength), (255, 196, 90), 2, (255, 196, 90, 60)))
        every = max(1, int(math.ceil(count / FPS / 12)))
        labels = [(int(second * FPS), f"{second}s") for second in range(0, int(count / FPS) + 1, every)]
        if entry.start_frame:
            marks.append((entry.start_frame, "clip start", (236, 120, 72)))
        steps = f"first {entry.steps} step(s)" if entry.steps > 0 else "every step"
        drives = (["curve"] if entry.curve is not None else []) + (["mask coverage (blue)"] if cover is not None else [])
        title = (f"{entry.name} at {strength:g}, following the {' and '.join(drives)}, {count} frames at 24 fps, "
                 f"{steps}, {entry.blend}")
    else:
        count = 64
        values = [strength * _envelope(entry.envelope, i / (count - 1), entry.envelope_points) for i in range(count)]
        series.append((values, (255, 196, 90), 2, (255, 196, 90, 60)))
        labels = [(0, "first step"), (count - 1, "last step")]
        title = f"{entry.name} at {strength:g}, {entry.envelope} over the steps, whole clip"
    if entry.blocks is not None:
        title += f"; blocks {_blocks_text(entry.blocks)}"
    every_value = [v for values, _, _, _ in series for v in values] + [0.0, strength]
    low, high = min(every_value), max(every_value)
    span = (high - low) or 1.0

    def y_of(value):
        return bottom - int((float(value) - low) / span * (bottom - top))

    def x_of(i):
        return left + int(i / max(1, count - 1) * (right - left))

    draw.line([(left, y_of(0.0)), (right, y_of(0.0))], fill=(80, 84, 96), width=1)
    for values, colour, line_width, fill in series:
        if len(values) == 1:
            values = values * count
        points = [(x_of(i * (count - 1) / max(1, len(values) - 1)), y_of(v)) for i, v in enumerate(values)]
        if fill is not None:
            draw.polygon([(points[0][0], y_of(0.0))] + points + [(points[-1][0], y_of(0.0))], fill=fill)
        draw.line(points, fill=colour, width=line_width)
    for frame, text in labels:
        x = x_of(frame)
        draw.line([(x, bottom), (x, bottom + 4)], fill=(120, 124, 136), width=1)
        draw.text((min(x + 2, right - 70), bottom + 7), text, fill=(150, 154, 166), font=label_font)
    for frame, text, colour in marks:
        x = x_of(frame)
        draw.line([(x, top), (x, bottom)], fill=colour, width=1)
        draw.text((x + 4, top), text, fill=colour, font=label_font)
    _wrapped(draw, title, left, 8, right - left, title_font)
    data = np.asarray(canvas, dtype=np.float32) / 255.0
    return torch.from_numpy(data)[None]


def describe_entry(entry: DialEntry, chain_length: int) -> str:
    """One line on a dial and the chain it joined."""
    if entry.blend == "hold":
        how = "held out of the other dials"
    elif entry.timed:
        parts = (["a curve"] if entry.curve is not None else []) + (["a mask"] if entry.mask is not None else [])
        drive = " and ".join(parts)
        how = (f"follows {drive} on the first {entry.steps} step(s)" if entry.steps > 0 else f"follows {drive}")
        how += f", {entry.blend}, sound {entry.audio}"
    else:
        how = f"{entry.envelope} over the steps"
    if entry.blocks is not None:
        how += f", blocks {_blocks_text(entry.blocks)}"
    return (f"{entry.name} ({entry.mode} seam, size {float(entry.vec.norm()):.1f}) at {entry.strength:g}: {how}; "
            f"{chain_length} dial(s) on this model")
