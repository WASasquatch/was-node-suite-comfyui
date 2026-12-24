"""MiniMax H3 guides held at their own size, laid over a target of another size."""

from __future__ import annotations

import copy

import torch

from .. import log

__all__ = ["KEY", "MARK", "NATIVE", "PLANE", "Staging", "blocks", "check", "guide_plane", "native_layout", "patched",
           "placement_frames"]

logger = log.get_logger("latent.h3_native_guides")

#: The name the wrapper is filed under on a model.
KEY = "was_h3_native_guides"

#: The key a staged guide's keyframe entries carry.
MARK = "was_draft_guide"

#: Payload key set on calls whose guides keep their own size.
NATIVE = "was_native_guides"

#: Keyframe key holding the positions of a guide cut to a tile.
PLANE = "was_guide_plane"

#: Latent rows and frames in one chunk. The first row of a chunk holds one frame.
CHUNK_ROWS = 5
CHUNK_FRAMES = 17

#: Frames each latent row of a chunk holds.
ROW_FRAMES = (1, 4, 4, 4, 4)

#: Frame of a chunk the second set of placement guides sits on.
STAGGER = 9

#: Segment kinds carrying picture rows and sound rows.
PICTURE = ("cond", "ref_img", "video")
SOUND = ("cond_audio", "ref_audio", "audio")


def check(guide, target, node: str) -> None:
    """Raise when a guide clip cannot lie over a target.

    Args:
        guide: The guide's video latent ``[B, C, T, H, W]``.
        target: The new run's video latent.
        node: The name errors carry.
    """
    if guide.ndim != 5 or guide.shape[1] != target.shape[1]:
        raise ValueError(f"{node}: the draft is not a MiniMax H3 video latent. Take it from H3 Load Draft State.")
    if guide.shape[2] < target.shape[2]:
        raise ValueError(f"{node}: the draft holds {guide.shape[2]} latent rows and the new run {target.shape[2]}. "
                         "Give both the same length.")
    height, width, tall, wide = (*guide.shape[-2:], *target.shape[-2:])
    if abs(height * wide - width * tall) > max(wide, tall):
        raise ValueError(f"{node}: the draft is {width * 16}x{height * 16} and the new run {wide * 16}x{tall * 16}. "
                         "Give both the same aspect ratio.")
    if height % 2 or width % 2:
        raise ValueError(f"{node}: the draft is {width * 16}x{height * 16}. Both sides must be multiples of 32.")


def blocks(guide, rows: int, whole: bool, every: int = 1) -> list:
    """Keyframe entries pinning a clip at its own size.

    Args:
        guide: The clip's video latent.
        rows: Latent rows of the new run.
        whole: Pin the whole clip rather than single frames.
        every: Chunks between single frames.

    Returns:
        ``minimax_keyframes`` entries.
    """
    if whole:
        return [{"resolved_frame_index": 0, "latent": guide[:1, :, :rows].clone()}]
    return [{"resolved_frame_index": CHUNK_FRAMES * (row // CHUNK_ROWS), "latent": guide[:1, :, row:row + 1].clone()}
            for row in range(0, rows, CHUNK_ROWS * max(1, int(every)))]


def guide_plane(core, height: int, width: int, target: tuple):
    """Positions of a guide's patches, each centred on the target area it covers."""
    grid, _ = core._frame_grid(height, width)
    step = [32.0 * 2.0 / (size[0] * size[1]) ** 0.5 for size in ((height, width), target)]
    return grid + (step[0] - step[1]) / 2.0


def native_layout(core, layout, keyframes, target: tuple):
    """A packed layout whose picture guides keep their own size.

    Args:
        core: ComfyUI's MiniMax H3 model module.
        layout: The packed layout built with every guide at the target's size.
        keyframes: The payload's keyframes, in order; one with :data:`PLANE` sits at those positions.
        target: ``(height, width)`` of the target latent, padded to whole patches.

    Returns:
        The corrected copy.
    """
    pictures = iter([(k["latent"], k.get(PLANE)) for k in keyframes if k.get("latent") is not None])
    position, segments, spots, updates = [], [], {"p": [], "s": []}, {"p": [], "s": []}
    start = 0
    for a, b, kind in layout.segments:
        place = layout.position_ids[a:b]
        if kind == "cond":
            latent, plane = next(pictures)
            if plane is None and tuple(latent.shape[-2:]) != target:
                plane = guide_plane(core, *latent.shape[-2:], target)
            if plane is not None:
                place = core._video_grid(latent.shape[2], plane, float(place[0, 0]))
        count = place.shape[0]
        position.append(place)
        segments.append((start, start + count, kind))
        stream = "p" if kind in PICTURE else "s" if kind in SOUND else None
        if stream:
            spots[stream].append(torch.arange(start, start + count))
            updates[stream].append(torch.full((count,), kind in ("video", "audio"), dtype=torch.bool))
        start += count
    out = copy.copy(layout)
    out.seq_len = start
    out.position_ids = torch.cat(position)
    out.segments = segments
    out.img_pos, out.img_update = torch.cat(spots["p"]), torch.cat(updates["p"])
    if spots["s"]:
        out.audio_pos, out.audio_update = torch.cat(spots["s"]), torch.cat(updates["s"])
    return out


def placement_frames(frames: int, rows: int) -> tuple:
    """Pixel frames of the two staggered sets of placement guides.

    Args:
        frames: Pixel frames of the run.
        rows: Latent rows of the run.

    Returns:
        ``(first, second)``: chunk starts with the last frame, and frames midway between them.
    """
    starts = [CHUNK_FRAMES * k for k in range((rows + CHUNK_ROWS - 1) // CHUNK_ROWS)]
    # A start this near the end repeats the last frame's guide.
    first = [f for f in starts if f < frames - ROW_FRAMES[1] - 1 or f == 0] + [frames - 1]
    second = [f + STAGGER for f in starts if f + STAGGER < frames]
    return first, second or first


class Staging:
    """Which guides each noise level uses: the draft's own size first, then enlarged frames for placement."""

    def __init__(self, native: list, native_strength: float, first: list, second: list | None, switch: float):
        """
        Args:
            native: Keyframe entries at the draft's own size.
            native_strength: Conditioning level of the native guides, ``0`` to ``0.999``.
            first: Keyframe entries at the run's size.
            second: A staggered set, or ``None`` for one model call per step.
            switch: The noise level at and under which the enlarged guides take over.
        """
        self.native, self.native_strength = native, float(native_strength)
        self.first, self.second, self.switch = first, second, float(switch)

    def sets(self, sigma: float) -> list:
        """``(name, entries, level)`` of each model call at a noise level; ``None`` keeps the payload's level."""
        if sigma > self.switch:
            return [("native", self.native, self.native_strength)]
        return [("first", self.first, None)] + ([("second", self.second, None)] if self.second else [])

    def shares(self, rows: int):
        """Each latent row's share of the first set's result: nothing on its guides, all of it on the second's."""
        lengths = torch.tensor([ROW_FRAMES[k % CHUNK_ROWS] for k in range(rows)], dtype=torch.float32)
        middle = lengths.cumsum(0) - lengths / 2.0 - 0.5

        def nearest(entries):
            at = torch.tensor([float(k["resolved_frame_index"]) for k in entries])
            return (middle[:, None] - at[None]).abs().amin(1)

        one, two = nearest(self.first) ** 2, nearest(self.second) ** 2
        return one / (one + two).clamp(min=1e-6)


def _labelled(args: tuple, name: str) -> tuple:
    """A call's arguments with its conditioning ids marked, so step caches keep each guide set apart."""
    options = args[3] if len(args) > 3 else None
    if not isinstance(options, dict) or not options.get("uuids"):
        return args
    return (*args[:3], {**options, "uuids": [f"{uuid}:{name}" for uuid in options["uuids"]]}, *args[4:])


class _Guides:
    """Rebuilds the packed layout of calls holding a guide of another size, and stages a draft's guides."""

    def __init__(self, staging: Staging | None = None):
        self.staging = staging
        self.built: dict = {}

    def _call(self, core, executor, args, kwargs, payload, keyframes):
        """One model call on ``keyframes``, each at its own size."""
        video, audio = args[0][0], args[0][1]
        target = tuple((int(n) + 1) // 2 * 2 for n in video.shape[-2:])
        shape = (int(args[2].shape[1]), int(video.shape[2]), *target, int(audio.shape[-1]))
        mark = (shape, tuple(id(k.get("latent")) for k in keyframes), id(payload.get("refs")))
        if mark not in self.built:
            if len(self.built) >= 8:
                self.built.clear()
            plain = core.PackedLayout(*shape, keyframes=keyframes, refs=payload.get("refs"))
            self.built[mark] = (native_layout(core, plain, keyframes, target), list(keyframes))
            logger.info("H3 native guides: %d guide(s), %d tokens.", len(keyframes), self.built[mark][0].seq_len)
        payload = dict(payload)
        payload["layout"] = self.built[mark][0]
        payload[NATIVE] = True
        return executor(*args, **{**kwargs, "minimax_payload": payload})

    def __call__(self, executor, *args, **kwargs):
        """Run the model on the guides this noise level uses."""
        import comfy.ldm.minimax.model as core

        payload = kwargs.get("minimax_payload") or {}
        streams = args[0] if isinstance(args[0], (list, tuple)) else list(getattr(args[0], "tensors", ()))
        keyframes = list(payload.get("keyframes") or ())
        if len(streams) < 2 or streams[0].ndim != 5 or not keyframes:
            return executor(*args, **kwargs)
        args = (streams, *args[1:])
        marked = self.staging is not None and any(MARK in k for k in keyframes)
        if not marked:
            target = tuple((int(n) + 1) // 2 * 2 for n in streams[0].shape[-2:])
            if all(k.get("latent") is None or tuple(k["latent"].shape[-2:]) == target for k in keyframes):
                return executor(*args, **kwargs)
            return self._call(core, executor, args, kwargs, payload, keyframes)

        own = [k for k in keyframes if MARK not in k]
        references = [r["latent"] for r in payload.get("refs") or () if "latent" in r]
        sigma = float(args[1].flatten()[0]) / 1000.0
        results = []
        for name, entries, level in self.staging.sets(sigma):
            chosen = own + entries
            call = dict(payload)
            call["keyframes"] = chosen
            call["cond_video_latents"] = [k["latent"] for k in chosen if k.get("latent") is not None] + references
            if level is not None:
                call["visual_cond_noise_aug"] = level
            # A model call may write to its inputs.
            fresh = ([s.clone() for s in streams], *args[1:]) if len(results) or self.staging.second else args
            results.append(self._call(core, executor, _labelled(fresh, name), kwargs, call, chosen))
        if len(results) == 1:
            return results[0]
        one, two = results
        share = self.staging.shares(int(one[0].shape[2])).to(one[0])[None, None, :, None, None]
        return [one[0] * share + two[0] * (1.0 - share), (one[1] + two[1]) / 2.0, *one[2:]]


def patched(model, staging: Staging | None = None):
    """A clone of a model that accepts guides of any size with the target's aspect ratio.

    Args:
        model: A MiniMax H3 model patcher.
        staging: The guides each noise level uses in place of entries carrying :data:`MARK`.

    Returns:
        The patched clone.
    """
    import comfy.patcher_extension

    kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    clone = model.clone()
    clone.remove_wrappers_with_key(kind, KEY)
    clone.add_wrapper_with_key(kind, KEY, _Guides(staging))
    # Outermost, so a step cache sees each guide set's model call on its own.
    wrappers = clone.wrappers[kind]
    clone.wrappers[kind] = {KEY: wrappers.pop(KEY), **wrappers}
    return clone
