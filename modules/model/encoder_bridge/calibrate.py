"""Calibrating a bridge: both encoders read one prompt set, and a map is fitted per row kind.

Prompts run in chunks, target then source. Of every 25 prompts, two test the fit and two choose
its ridge strength.
"""

from __future__ import annotations

import math
import os
import random
import re
import time
from collections import Counter
from functools import lru_cache

import torch

from ... import log
from .encoders import (
    SUPPORTED_EXTRAS,
    TEXT,
    VISION,
    default_taps,
    describe,
    expanded,
    hidden_states,
    signature,
    single_encoder,
)
from .fit import Moments, measure, solve, special_bias
from .tokens import (
    PROBES,
    Vocabulary,
    build_tokenizer,
    emphasis,
    forced_alignment,
    hf_tokenizer,
    same_tokens,
    text_alignment,
    tokenizer_spec,
)

__all__ = [
    "CORPUS_DIR",
    "MAX_PROMPTS",
    "assemble",
    "calibrate",
    "corpus",
    "own_prompts",
]

logger = log.get_logger("model.encoder_bridge")

#: The prompt files shipped with the pack.
CORPUS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "encoder_bridge")

MAX_PROMPTS = 8000
MAX_TOKENS = 1024
CHUNK = 768
TARGET_BUDGET = 8192
SOURCE_BUDGET = 8192
HELD_ROWS = 12000
PREFIX_DEPTH = 32
PREFIX_SHARE = 0.05
PREFIX_KEEP = 8
SINK_COSINE = 0.98
MIN_SPECIAL = 16
MIN_ROWS = 2048
PICTURE_SIDES = (384, 512, 640, 768, 896, 1024)

#: Widest fit the GPU solves; a wider one is solved on the CPU.
GPU_SOLVE_WIDTH = 8192

#: Square float64 matrices of the fit's width the solve holds at once.
SOLVE_COPIES = 7

#: A picture row this many times its prompt's median picture row in size is left out of the fit.
OUTLIER_FACTOR = 8.0

_SENTENCE = re.compile(r"(?<=[.!?。！？])\s+")
_DIVIDER = re.compile(r"(?m)^\s*===\s*$")


@lru_cache(maxsize=1)
def corpus() -> dict:
    """The shipped prompts, file stem to prompts."""
    out = {}
    if os.path.isdir(CORPUS_DIR):
        for entry in sorted(os.listdir(CORPUS_DIR)):
            if entry.endswith(".txt"):
                with open(os.path.join(CORPUS_DIR, entry), encoding="utf-8") as handle:
                    text = handle.read()
                out[entry[:-4]] = [block.strip() for block in _DIVIDER.split(text) if block.strip()]
    return out


def own_prompts(text) -> list[str]:
    """Prompts from text: blocks between lines holding ``===``, or one per line without them."""
    text = str(text or "").replace("\r\n", "\n")
    if not text.strip():
        return []
    if _DIVIDER.search(text):
        return [block.strip() for block in _DIVIDER.split(text) if block.strip()]
    return [line.strip() for line in text.split("\n") if line.strip()]


def assemble(count: int, own=(), seed: int = 0) -> list[str]:
    """``count`` prompts: the given ones, the shipped ones, then new ones mixed from their sentences."""
    rng = random.Random(seed)
    shipped = corpus()
    pool = [prompt for prompts in shipped.values() for prompt in prompts]
    rng.shuffle(pool)
    prompts = list(own) + pool
    if count <= len(prompts):
        return prompts[:count]
    groups = []
    for stem, items in list(shipped.items()) + [("own", list(own))]:
        if not items:
            continue
        if stem == "tags":
            parts = [tag.strip() for item in items for tag in item.split(",") if tag.strip()]
            groups.append((", ", parts, 8, 30))
        else:
            parts = [s.strip() for item in items for s in _SENTENCE.split(item) if len(s.strip()) > 3]
            groups.append((" ", parts, 2, 6))
    weights = [len(parts) for _, parts, _, _ in groups]
    while len(prompts) < count and groups:
        joiner, parts, low, high = rng.choices(groups, weights=weights)[0]
        prompts.append(joiner.join(rng.sample(parts, min(len(parts), rng.randint(low, high)))))
    return prompts


def _role(index: int) -> str:
    phase = index % 25
    return "test" if phase < 2 else "val" if phase < 4 else "train"


def _batches(items, lengths, budget):
    """Index batches of equal-length-padded text streams within ``budget`` tokens, singles for pictures."""
    order = sorted(range(len(items)), key=lambda i: lengths[i])
    batch, longest = [], 0
    for index in order:
        if items[index]["picture"]:
            yield [index]
            continue
        size = lengths[index]
        if batch and max(longest, size) * (len(batch) + 1) > budget:
            yield batch
            batch, longest = [], 0
        batch.append(index)
        longest = max(longest, size)
    if batch:
        yield batch


def _padded(streams, pad):
    longest = max(len(stream) for stream in streams)
    return [list(stream) + [pad] * (longest - len(stream)) for stream in streams]


def _interrupted() -> None:
    import comfy.model_management as model_management

    model_management.throw_exception_if_processing_interrupted()


def _target_pass(clip, model, items, pad):
    """Each item's target rows ``[T, C]`` float32 on the CPU, from the target's own forward."""
    import comfy.model_management as model_management

    clip.load_model()
    device = clip.patcher.load_device
    model.set_clip_options({"execution_device": device})
    if clip.layer_idx is not None:
        model.set_clip_options({"layer": clip.layer_idx})
    rows = [None] * len(items)
    started, batches = time.monotonic(), 0
    try:
        with model_management.cuda_device_context(device), torch.inference_mode():
            lengths = [len(item["stream"]) for item in items]
            for batch in _batches(items, lengths, TARGET_BUDGET):
                _interrupted()
                batches += 1
                streams = [items[i]["stream"] for i in batch]
                out = model(streams if len(batch) == 1 else _padded(streams, pad))[0]
                for slot, index in enumerate(batch):
                    keep = out.shape[1] if items[index]["picture"] else lengths[index]
                    rows[index] = out[slot, :keep].float().cpu()
    finally:
        model.reset_clip_options()
    logger.info(
        "bridge calibration: target read %d prompts, %d tokens, in %d batches and %.0f s",
        len(items), sum(int(r.shape[0]) for r in rows if r is not None), batches, time.monotonic() - started,
    )
    return rows


def _source_pass(clip, model, items, taps, pad, consume):
    """Run the source over each item's stream and hand ``consume(index, features, info)`` its rows."""
    import comfy.model_management as model_management

    clip.load_model()
    device = clip.patcher.load_device
    lengths = [len(item["source"]) for item in items]
    started, batches = time.monotonic(), 0
    with model_management.cuda_device_context(device):
        for batch in _batches(items, lengths, SOURCE_BUDGET):
            _interrupted()
            batches += 1
            streams = [items[i]["source"] for i in batch]
            features, info = hidden_states(model, streams if len(batch) == 1 else _padded(streams, pad), taps, device)
            for slot, index in enumerate(batch):
                keep = features.shape[1] if items[index]["picture"] else lengths[index]
                consume(index, features[slot, :keep], info if items[index]["picture"] else [])
    logger.info(
        "bridge calibration: source read %d prompts, %d tokens, in %d batches and %.0f s",
        len(items), sum(lengths), batches, time.monotonic() - started,
    )
    return device


def _picture(image, rng):
    """One ``[1, H, W, 3]`` picture at a long side drawn from :data:`PICTURE_SIDES`."""
    import torch.nn.functional as F

    side = rng.choice(PICTURE_SIDES)
    height, width = int(image.shape[0]), int(image.shape[1])
    factor = side / max(height, width)
    size = (max(32, round(height * factor)), max(32, round(width * factor)))
    picture = image[..., :3].movedim(-1, 0).unsqueeze(0).float()
    picture = F.interpolate(picture, size=size, mode="bilinear", antialias=True, align_corners=False)
    return picture.squeeze(0).movedim(0, -1).unsqueeze(0).clamp(0, 1)


def _prefixes(streams):
    """Openings at least :data:`PREFIX_SHARE` of the streams share, longest form of each."""
    counts = Counter()
    for stream in streams:
        ints = []
        for entry in stream[:PREFIX_DEPTH]:
            if not isinstance(entry, int):
                break
            ints.append(entry)
            counts[tuple(ints)] += 1
    floor = max(4, math.ceil(PREFIX_SHARE * len(streams)))
    popular = [prefix for prefix, count in counts.items() if count >= floor]
    longest = [p for p in popular if not any(len(q) > len(p) and q[:len(p)] == p for q in popular)]
    longest.sort(key=lambda p: -counts[p])
    return longest[:PREFIX_KEEP]


def _accumulator_device(device):
    """``device`` where it carries float64, otherwise the CPU."""
    try:
        torch.zeros(1, dtype=torch.float64, device=device)
    except (RuntimeError, TypeError):
        return torch.device("cpu")
    return torch.device(device)


def _solve_device(width: int):
    """Where the float64 eigendecomposition runs: the GPU after freeing room, or the CPU."""
    import comfy.model_management as model_management

    device = model_management.get_torch_device()
    if device.type != "cuda" or int(width) > GPU_SOLVE_WIDTH:
        return torch.device("cpu")
    needed = int(width) * int(width) * 8 * SOLVE_COPIES
    model_management.free_memory(needed + model_management.extra_reserved_memory(), device)
    if model_management.get_free_memory(device) < needed:
        logger.info("bridge calibration: the fit is solved in system memory, the GPU has too little free")
        return torch.device("cpu")
    return device


def calibrate(source_clip, target_clip, prompts, pictures=None, layers: int = 4, picture_count: int = 0,
              progress=None, lexical: bool = True, speech_weight: float = 5.0,
              forced: bool = True) -> tuple[dict, dict, dict]:
    """Fit a bridge from ``source_clip`` into ``target_clip``.

    Args:
        source_clip: The encoder the bridge will run.
        target_clip: The encoder it answers as.
        prompts: Calibration prompts.
        pictures: ``[H, W, C]`` pictures for picture rows, any sizes, or ``None``.
        layers: Source layers read and joined.
        picture_count: Prompts calibrated with a picture.
        progress: ``progress(done, total)``, or ``None``.
        lexical: Also read the source's token embeddings.
        speech_weight: Times a row of spoken or quoted text counts in the text fit. 1 = as any row.
        forced: Encoders with different tokenizers are lined up one target token at a time.

    Returns:
        ``(header, tensors, notes)``: what :func:`~.files.save` writes, and what the run noticed.

    Raises:
        ValueError: An encoder or the target's tokenizer cannot be bridged, or too few rows were read.
    """
    started = time.monotonic()
    source_name, source_model = single_encoder(source_clip, "source")
    target_name, target_model = single_encoder(target_clip, "target")
    notes = {}

    spec = tokenizer_spec(target_clip.tokenizer)
    if not spec:
        raise ValueError("The target CLIP's tokenizer is not one of ComfyUI's text encoder tokenizers.")
    state = {k: v for k, v in target_clip.tokenizer.state_dict().items() if torch.is_tensor(v)}
    rebuilt = build_tokenizer(spec, state)
    for probe in PROBES:
        if rebuilt.tokenize_with_weights(probe) != target_clip.tokenizer.tokenize_with_weights(probe):
            raise ValueError("The target's tokenizer cannot be rebuilt exactly, so it cannot be bridged.")

    probe = target_clip.encode_from_tokens(target_clip.tokenize(PROBES[0]), return_dict=True)
    if probe.get("pooled_output") is not None:
        raise ValueError("The target hands on a pooled vector beside its rows, which a bridge does not rebuild.")
    extras = [key for key in probe if key not in ("cond", "pooled_output", "hooks")]
    unknown = [key for key in extras if key not in SUPPORTED_EXTRAS]
    if unknown:
        raise ValueError(f"The target hands on {', '.join(unknown)} beside its rows, which a bridge does not rebuild.")
    real_probe = probe["cond"][0].float().cpu()
    channels = int(real_probe.shape[-1])

    source_hf, target_hf = hf_tokenizer(source_clip.tokenizer), hf_tokenizer(target_clip.tokenizer)
    if source_hf is None or target_hf is None:
        raise ValueError("Both CLIPs need a tokenizer the bridge can read.")
    source_vocab, target_vocab = Vocabulary(source_hf), Vocabulary(target_hf)
    found = signature(source_model)
    shared = same_tokens(source_vocab, target_vocab) and found["vocab"] >= len(target_hf)
    inner_source = getattr(source_clip.tokenizer, source_clip.tokenizer.clip, None)
    start = None if shared else getattr(inner_source, "start_token", None)
    source_pad = source_model.special_tokens.get("pad", 0) or 0
    target_pad = target_model.special_tokens.get("pad", 0) or 0
    taps = default_taps(found["layers"], layers, lexical)
    align = forced_alignment if forced else text_alignment
    speech_weight = max(1.0, float(speech_weight))
    outliers = [0]

    rng = random.Random(0)
    items, skipped = [], 0
    picture_every = max(1, len(prompts) // picture_count) if (picture_count and pictures is not None and shared) else 0
    for index, text in enumerate(prompts):
        picture = None
        if picture_every and index % picture_every == 0 and sum(item["picture"] for item in items) < picture_count:
            picture = _picture(pictures[index // picture_every % len(pictures)], rng)
        try:
            chunks = rebuilt.tokenize_with_weights(text, images=[picture] if picture is not None else [])[target_name]
        except Exception:
            skipped += 1
            continue
        if len(chunks) != 1:
            skipped += 1
            continue
        stream = [entry[0] for entry in chunks[0]]
        ints = [entry for entry in stream if isinstance(entry, int)]
        if not ints or len(ints) > MAX_TOKENS:
            skipped += 1
            continue
        has_picture = len(ints) != len(stream)
        if picture is not None and not has_picture:
            notes["pictures"] = "the target takes no pictures, so only text was calibrated"
            picture_every = 0
        item = {"stream": stream, "picture": has_picture, "role": _role(index)}
        if shared:
            item["source"] = stream
        else:
            item["source"], item["index"] = align(ints, target_vocab, source_vocab, start, source_pad)
        items.append(item)
    if pictures is not None and not shared:
        notes["pictures"] = "the encoders differ in tokens, so pictures were not calibrated"
    if skipped:
        notes["skipped"] = f"{skipped} prompts too long or empty for the target were left out"
    if len(items) < 32:
        raise ValueError(f"Only {len(items)} prompts could be read by the target. Calibrate on 32 or more.")

    probe_stream = [entry[0] for entry in rebuilt.tokenize_with_weights(PROBES[0])[target_name][0]]
    neighbour = next(item for item in items if not item["picture"])
    pair = _target_pass(target_clip, target_model, [
        {"stream": neighbour["stream"], "picture": False}, {"stream": probe_stream, "picture": False},
    ], target_pad)
    batched = pair[1]
    drop_head = 0
    if batched.shape[0] != real_probe.shape[0]:
        drop_head = batched.shape[0] - real_probe.shape[0]
        if drop_head < 0:
            raise ValueError("The target adds rows its tokens do not account for, which a bridge does not follow.")
        batched = batched[drop_head:]
    agreement = float(torch.nn.functional.cosine_similarity(batched, real_probe, dim=1).min())
    if agreement < 0.999:
        raise ValueError("The target changes its rows after its encoder runs, in a way a bridge does not follow.")

    total = len(items) * 2 + 2
    done = 0
    text_moments, vision_moments = Moments(), Moments()
    held = {(role, group): {"x": [], "y": [], "lengths": [], "rows": 0, "speech": []}
            for role in ("val", "test") for group in (TEXT, VISION)}
    specials = {}
    prefixes, prefix_rows, sink = None, {}, None
    sink_rows = []

    for begin in range(0, len(items), CHUNK):
        chunk = items[begin:begin + CHUNK]
        targets = _target_pass(target_clip, target_model, chunk, target_pad)
        done += len(chunk)
        if progress:
            progress(done, total)
        if prefixes is None:
            prefixes = _prefixes([item["stream"] for item in chunk if not item["picture"]])
            for prefix in prefixes:
                for item, rows in zip(chunk, targets):
                    if tuple(item["stream"][:len(prefix)]) == prefix:
                        prefix_rows[prefix] = rows[:len(prefix)].clone()
                        break
            firsts = [rows[0] for item, rows in zip(chunk, targets)
                      if not any(tuple(item["stream"][:len(p)]) == p for p in prefixes)]
            if len(firsts) >= 16:
                stack = torch.stack(firsts)
                centre = stack.mean(0)
                if float(torch.nn.functional.cosine_similarity(stack, centre[None], dim=1).mean()) >= SINK_COSINE:
                    sink = centre
        pending = {TEXT: ([], [], []), VISION: ([], [], [])}

        def consume(slot, features, info, chunk=chunk, targets=targets, pending=pending):
            item, rows = chunk[slot], targets[slot]
            if item["picture"]:
                ids, vision = expanded(item["stream"], info, features.shape[0])
                if features.shape[0] != rows.shape[0]:
                    notes["mismatch"] = "some picture prompts expanded differently in the two encoders and were left out"
                    return
            else:
                if not shared:
                    features = features[torch.tensor(item["index"], device=features.device)]
                ids, vision = list(item["stream"]), torch.zeros(features.shape[0], dtype=torch.bool)
            keep = torch.ones(features.shape[0], dtype=torch.bool)
            under = any(tuple(item["stream"][:len(p)]) == p for p in prefixes)
            if sink is not None and not under:
                keep[0] = False
                if item["role"] == "train":
                    sink_rows.append(rows[0])
            if bool(vision.any()):
                size = rows.pow(2).mean(1).sqrt()
                large = vision & (size > OUTLIER_FACTOR * size[vision].median())
                outliers[0] += int(large.sum())
                keep &= ~large
            spoken = torch.tensor(emphasis(target_vocab.piece(t) if t >= 0 else b"" for t in ids), dtype=torch.bool)
            y = rows.to(features.device)
            for group, mask in ((TEXT, keep & ~vision), (VISION, keep & vision)):
                if not bool(mask.any()):
                    continue
                said = spoken[mask]
                mask = mask.to(features.device)
                whole, gy = features[mask], y[mask]
                gx = whole[:, -found["width"]:] if group == VISION else whole
                if item["role"] == "train":
                    pending[group][0].append(gx)
                    pending[group][1].append(gy)
                    pending[group][2].append(1.0 + (speech_weight - 1.0) * said.to(gx.device, torch.float32))
                else:
                    bucket = held[(item["role"], group)]
                    if bucket["rows"] < HELD_ROWS:
                        bucket["x"].append(whole.cpu())
                        bucket["y"].append(gy.cpu())
                        bucket["lengths"].append(int(gx.shape[0]))
                        bucket["speech"].append(said)
                        bucket["rows"] += int(gx.shape[0])
            if item["role"] == "train":
                for at, token in enumerate(ids):
                    if token >= 0 and token in target_vocab.special and bool(keep[at]):
                        entry = specials.setdefault(token, [0, 0, 0])
                        entry[0] += 1
                        entry[1] = entry[1] + features[at].double().cpu()
                        entry[2] = entry[2] + rows[at].double()
            for group, moments in ((TEXT, text_moments), (VISION, vision_moments)):
                xs, ys, ws = pending[group]
                if sum(int(x.shape[0]) for x in xs) >= 8192:
                    moments.add(torch.cat(xs), torch.cat(ys), torch.cat(ws) if group == TEXT and speech_weight > 1.0 else None)
                    xs.clear()
                    ys.clear()
                    ws.clear()

        device = _accumulator_device(source_clip.patcher.load_device)
        for moments in (text_moments, vision_moments):
            moments.to(device)
        device = _source_pass(source_clip, source_model, chunk, taps, source_pad, consume)
        for group, moments in ((TEXT, text_moments), (VISION, vision_moments)):
            xs, ys, ws = pending[group]
            if xs:
                moments.add(torch.cat(xs), torch.cat(ys), torch.cat(ws) if group == TEXT and speech_weight > 1.0 else None)
        for moments in (text_moments, vision_moments):
            moments.to("cpu")
        done += len(chunk)
        if progress:
            progress(done, total)

    if text_moments.n < MIN_ROWS:
        raise ValueError(f"Only {text_moments.n} text rows were read. Calibrate on more prompts.")
    width = found["width"] * len(taps)
    solve_device = _solve_device(width)

    def held_rows(role, group):
        bucket = held[(role, group)]
        if not bucket["x"]:
            return None, None, []
        return torch.cat(bucket["x"]), torch.cat(bucket["y"]), bucket["lengths"]

    fits, metrics = {}, {}
    for group, moments in ((TEXT, text_moments), (VISION, vision_moments)):
        if moments.n < MIN_ROWS:
            if group == VISION and moments.n:
                notes["pictures"] = f"only {moments.n} picture rows were read, so pictures use the text map"
            continue
        val_x, val_y, _ = held_rows("val", group)
        narrow = None if val_x is None else val_x[:, -found["width"]:] if group == VISION else val_x
        try:
            fit = solve(moments, narrow, val_y, solve_device)
        except torch.OutOfMemoryError:
            fit = solve(moments, narrow, val_y, torch.device("cpu"))
        moments.xx = moments.xy = None
        if group == VISION and TEXT in fits and val_x is not None:
            through_text = fits[TEXT].apply(val_x.to(device)).cpu()
            centre = val_y.mean(0)
            text_error = float(((through_text - val_y) ** 2).sum()) / max(float(((val_y - centre) ** 2).sum()), 1e-30)
            if text_error <= fit.validation_error:
                notes["pictures"] = "the text map matched picture rows more closely, so pictures use it"
                test_x, test_y, lengths = held_rows("test", group)
                if test_x is not None:
                    metrics[group] = measure(fits[TEXT], test_x.to(device), test_y, lengths)
                continue
        fits[group] = fit
        test_x, test_y, lengths = held_rows("test", group)
        if test_x is not None:
            test_x = test_x.to(device)
            metrics[group] = measure(fit, test_x, test_y, lengths)
            said = torch.cat(held[("test", group)]["speech"]) if held[("test", group)]["speech"] else None
            if group == TEXT and said is not None and int(said.sum()) >= 64:
                speech = measure(fit, test_x[said.to(test_x.device)], test_y[said], [int(said.sum())])
                metrics[group]["speech_centered"] = speech["centered"]
                metrics[group]["speech_r2"] = speech["r2"]
                metrics[group]["speech_rows"] = speech["rows"]
            half = fit.weight.half()
            parity = measure(fit, test_x, fit.apply(test_x).cpu(), lengths, weight=half.float())
            fit.store_half = parity["cosine"] > 0.99999
        else:
            fit.store_half = True
        if progress:
            done += 1
            progress(done, total)

    tensors = {}
    for group, fit in fits.items():
        tensors[f"{group}.weight"] = fit.weight.half() if fit.store_half else fit.weight
        tensors[f"{group}.mean_x"] = fit.mean_x
        tensors[f"{group}.inv_std_x"] = fit.inv_std_x
        tensors[f"{group}.mean_y"] = fit.mean_y
        tensors[f"{group}.scale"] = torch.tensor([fit.scale], dtype=torch.float32)
    kept = [(token, entry) for token, entry in sorted(specials.items()) if entry[0] >= MIN_SPECIAL]
    if kept:
        tensors["special.ids"] = torch.tensor([token for token, _ in kept], dtype=torch.int64)
        tensors["special.bias"] = torch.stack([special_bias(fits[TEXT], e[0], e[1], e[2]) for _, e in kept])
    for slot, prefix in enumerate(p for p in prefixes if p in prefix_rows):
        tensors[f"prefix.{slot}.ids"] = torch.tensor(prefix, dtype=torch.int64)
        tensors[f"prefix.{slot}.rows"] = prefix_rows[prefix].float()
    if sink is not None:
        tensors["sink.row"] = (torch.stack(sink_rows).mean(0) if sink_rows else sink).float()
    for key, value in state.items():
        tensors[f"tokenizer.{key}"] = value

    label = spec.rsplit(".", 1)[-1].removesuffix("Tokenizer") or target_name
    header = {
        "format": 1,
        "alignment": "shared" if shared else "forced" if forced else "text",
        "speech_weight": speech_weight,
        "outliers": outliers[0],
        "taps": taps,
        "source": {**found, "start": start, "label": describe(found)},
        "target": {
            "tokenizer": spec, "name": target_name, "width": channels, "pad": int(target_pad),
            "extras": extras, "drop_head": int(drop_head), "label": label,
        },
        "fit": {group: {"alpha": f.alpha, "scale": round(f.scale, 5), "rows": f.rows,
                        "validation_error": round(f.validation_error, 5)} for group, f in fits.items()},
        "metrics": {group: {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()}
                    for group, m in metrics.items()},
        "prompts": len(items),
        "pictures": sum(item["picture"] for item in items),
        "prefixes": len([p for p in prefixes if p in prefix_rows]),
        "sink": sink is not None,
        "specials": len(kept),
        "seconds": round(time.monotonic() - started, 1),
    }
    return header, tensors, notes
