"""LoRAs added to a model's layer outputs at run time, at a strength set per sampling step.

Factors are held in a module the model loads with it. A merged part adds only its step's change.
"""

from __future__ import annotations

import math
from typing import Any, Callable, NamedTuple

from .. import log
from . import blocks as lora_blocks
from . import curve as lora_curve
from . import schedule

__all__ = [
    "APPLY_MODES",
    "AXES",
    "BANK_KEY",
    "INJECTION_KEY",
    "Part",
    "Timeline",
    "WRAPPER_KEY",
    "attach",
    "fuse_merged",
    "merge_loss",
    "plan_parts",
]

logger = log.get_logger("lora.runtime")

#: How a node chooses between merging a LoRA part into its weight and adding it at run time.
APPLY_MODES = ("auto", "run time", "merged")

#: What a strength curve's progress counts: sampling steps, or the noise level of each step.
AXES = ("steps", "noise level")

#: The key the forward hooks are registered under on a model.
INJECTION_KEY = "was_lora_runtime"

#: The key the step reader is registered under on a model.
WRAPPER_KEY = "was_lora_runtime"

#: The key the module holding the factors is registered under as an additional model.
BANK_KEY = "was_lora_bank"

#: Share of a part's change a merge may round away before ``auto`` adds the part at run time.
MERGE_LOSS_LIMIT = 0.02

#: Rows of a weight read to estimate its norm.
NORM_ROWS = 256

#: Largest rank-wide temporary, in bytes, before a layer's tokens are taken in slices.
SLICE_BYTES = 256 << 20

#: Largest output-sized temporary, in bytes, an adapter without plain factors may make at once.
OTHER_SLICE_BYTES = 128 << 20

#: Explicit mantissa bits of the float types a weight may be stored in.
MANTISSA_BITS = {"float32": 23, "float16": 10, "bfloat16": 7}


class Part(NamedTuple):
    """One LoRA's patch on one weight.

    Attributes:
        row: The row's place in the node's list of applied rows.
        key: The weight's state dict key.
        offset: ``(dim, start, length)`` the patch lands on, or None for the whole weight.
        patch: The adapter or patch core loaded.
        function: Core's weight function on the key, or None.
        merged: Whether the patch is also merged into the weight at the row's first strength,
            so only the difference from it is added at run time.
        factor: The row's block weight on this key.
    """

    row: int
    key: str
    offset: tuple | None
    patch: Any
    function: Any
    merged: bool = False
    factor: float = 1.0


class Timeline:
    """Every applied row's strength at each step of a run.

    Attributes:
        weights: One weight list per row.
        strength: The list every row's weight is multiplied by.
        curves: One curve per row, or None for flat.
        axis: One of :data:`AXES`.
        node: The display name log lines are written against.
    """

    def __init__(self, weights: list[list[float]], strength: list[float], curves: list, axis: str,
                 node: str = "Power LoRA Loader"):
        self.weights = [[float(value) for value in listed] for listed in weights]
        self.strength = [float(value) for value in strength]
        self.curves = list(curves)
        self.axis = axis if axis in AXES else AXES[0]
        self.node = node
        self.told = None

    def first(self) -> list[float]:
        """Each row's strength at the first step of a run counted in steps."""
        return [listed[0] * self.strength[0] * lora_curve.share(shape, 0.0)
                for listed, shape in zip(self.weights, self.curves)]

    def steady(self, row: int) -> bool:
        """Whether a row keeps one strength through every run."""
        return (len(set(self.weights[row])) == 1 and len(set(self.strength)) == 1
                and self.curves[row] is None)

    def at(self, index: int, steps: int, levels: list[float], model_sampling) -> list[float]:
        """Each row's strength at one step.

        Args:
            index: The step, from 0.
            steps: Steps in the run.
            levels: The run's noise levels, one more than its steps.
            model_sampling: The model's sampling object, read on the noise level axis.

        Returns:
            One strength per row: its weight at the step, times the node's strength at the
            step, times its curve at the step's progress.
        """
        lengths = {len(values) for values in (self.strength, *self.weights) if len(values) > 1}
        if lengths - {steps} and self.told != steps:
            self.told = steps
            logger.info(
                "%s: a list of %s value(s) is stretched across %d sampling step(s)",
                self.node, " and ".join(str(length) for length in sorted(lengths - {steps})), steps,
            )
        if self.axis == AXES[1] and model_sampling is not None:
            progress = lora_curve.progress_of_sigma(model_sampling, levels[index])
        else:
            progress = index / (steps - 1) if steps > 1 else 0.0
        scale = schedule.strength_at(self.strength, index, steps)
        return [schedule.strength_at(listed, index, steps) * scale * lora_curve.share(shape, progress)
                for listed, shape in zip(self.weights, self.curves)]


def _mantissa_bits(dtype) -> int | None:
    """Explicit mantissa bits of a float dtype, or None for any other."""
    return MANTISSA_BITS.get(str(dtype).replace("torch.", ""))


def _is_quantized(weight) -> bool:
    """Whether a weight is held in a quantized form, where merging re-rounds the whole weight."""
    try:
        from comfy.quant_ops import QuantizedTensor
    except ImportError:
        QuantizedTensor = ()  # noqa: N806
    if QuantizedTensor and isinstance(weight, QuantizedTensor):
        return True
    return "float8" in str(getattr(weight, "dtype", "")) or "int" in str(getattr(weight, "dtype", ""))


def _low_rank(patch) -> tuple[Any, Any, float] | None:
    """``(up, down, scale)`` of a plain two-factor LoRA on a linear layer, or None for any other."""
    try:
        from comfy.weight_adapter.lora import LoRAAdapter
    except ImportError:
        return None
    if not isinstance(patch, LoRAAdapter):
        return None
    weights = patch.weights
    if len(weights) < 6 or weights[3] is not None or weights[4] is not None or weights[5] is not None:
        return None
    up, down, alpha = weights[0], weights[1], weights[2]
    if getattr(up, "ndim", 0) != 2 or getattr(down, "ndim", 0) != 2:
        return None
    rank = int(down.shape[0])
    scale = float(alpha) / rank if alpha is not None else 1.0
    return up, down, scale


def _bias_change(patch):
    """The vector of a ``("diff", (vector,))`` bias patch, or None for any other patch."""
    if isinstance(patch, tuple) and len(patch) == 2 and patch[0] == "diff" and patch[1]:
        value = patch[1][0]
        if getattr(value, "ndim", 0) == 1:
            return value
    return None


def _scales_linearly(patch) -> bool:
    """Whether an adapter's forward-time term is its strength times a fixed term."""
    try:
        from comfy.weight_adapter.loha import LoHaAdapter
        from comfy.weight_adapter.lokr import LoKrAdapter
        from comfy.weight_adapter.lora import LoRAAdapter
    except ImportError:
        return False
    weights = getattr(patch, "weights", None)
    if not isinstance(weights, (list, tuple)):
        return False
    if isinstance(patch, LoRAAdapter):
        return len(weights) > 5 and weights[4] is None and weights[5] is None
    if isinstance(patch, LoHaAdapter):
        return len(weights) > 7 and weights[7] is None
    if isinstance(patch, LoKrAdapter):
        return len(weights) > 8 and weights[8] is None
    return False


def _weight_norm(weight) -> float | None:
    """The Frobenius norm of a float weight, estimated from evenly spaced rows."""
    import torch

    if not torch.is_tensor(weight) or weight.ndim < 1 or not weight.is_floating_point():
        return None
    rows = int(weight.shape[0])
    if rows == 0:
        return None
    picked = torch.linspace(0, rows - 1, min(rows, NORM_ROWS)).round().long().unique()
    with torch.no_grad():
        sample = weight.detach().index_select(0, picked.to(weight.device)).float()
        return float(sample.norm()) * math.sqrt(rows / len(picked))


def merge_loss(weight, up, down, scale: float) -> float | None:
    """The share of a low-rank change that merging it into its weight is expected to round away.

    Args:
        weight: The weight, or the slice of it the change lands on.
        up: ``(out, rank)`` factor.
        down: ``(rank, in)`` factor.
        scale: The change's scale, strength included.

    Returns:
        The rounding error a merge adds, as a share of the change's own size, for a float weight;
        None for any other. Round to nearest leaves an error of a twelfth of a squared spacing
        per value, and a value's spacing is its size times two to the minus its mantissa bits.
    """
    bits = _mantissa_bits(getattr(weight, "dtype", None))
    if bits is None:
        return None
    norm = _weight_norm(weight)
    if not norm:
        return None
    u, d = up.float(), down.float()
    change = math.sqrt(max(float(((u.T @ u) * (d @ d.T)).sum()), 0.0)) * abs(scale)
    if change == 0.0:
        return 0.0
    spacing = 2.0 ** -(bits + 0.5)
    return spacing / math.sqrt(12.0) * norm / change


def plan_parts(model, loaded_rows: list[dict], timeline: Timeline, mode: str, rules: list | None = None):
    """Split every row's patches into what is merged and what runs at run time.

    Args:
        model: The ``ModelPatcher`` the rows apply to.
        loaded_rows: Per row, the ``{key: patch}`` core loaded for the model.
        timeline: The rows' strengths.
        mode: One of :data:`APPLY_MODES`.
        rules: Per row, its block rules from ``blocks.parse``, or None for none.

    Returns:
        ``(merged, factors, running, dropped, counts)``: ``merged`` is one ``{key: patch}`` per
        row to merge at the row's first strength times ``factors``, the same keys' block weights,
        ``running`` the :class:`Part` list that runs at run time, ``dropped`` per row the ``(key,
        change shape, weight shape)`` of parts that do not fit the model, and ``counts`` how many
        parts went each way and why. A part on a block weighted 0 is left out.
    """
    import comfy.utils

    from . import fit

    first = timeline.first()
    merged: list[dict] = [{} for _ in loaded_rows]
    factors: list[dict] = [{} for _ in loaded_rows]
    dropped: list[list] = [[] for _ in loaded_rows]
    running: list[Part] = []
    counts = {"merged": 0, "run time": 0, "quantized": 0, "rounding": 0, "left out": 0, "held": 0,
              "blocked": 0}
    weights_cache: dict[str, Any] = {}

    def weight_of(name):
        if name not in weights_cache:
            try:
                weights_cache[name] = comfy.utils.get_attr(model.model, name)
            except AttributeError:
                weights_cache[name] = None
        return weights_cache[name]

    for row, loaded in enumerate(loaded_rows):
        steady = timeline.steady(row)
        for key, patch in loaded.items():
            name, offset = (key, None) if isinstance(key, str) else (key[0], key[1])
            function = key[2] if not isinstance(key, str) and len(key) > 2 else None
            if isinstance(patch, tuple) and len(patch) == 2 and patch[0] == "config":
                merged[row][key] = patch
                factors[row][key] = 1.0
                continue
            weight_factor = lora_blocks.factor(rules[row], name) if rules and rules[row] else 1.0
            if weight_factor == 0.0:
                counts["blocked"] += 1
                continue
            if not fit.fits(model, name, patch, offset):
                counts["left out"] += 1
                dropped[row].append((name, fit._patch_shape(patch), fit._target_shape(model, name, offset)))
                continue
            if _bias_change(patch) is not None and name.endswith(".bias") and offset is None and function is None:
                merged[row][key] = patch
                factors[row][key] = weight_factor
                counts["merged"] += 1
                if not steady:
                    running.append(Part(row, name, None, patch, None, first[row] != 0.0, weight_factor))
                    if first[row] == 0.0:
                        del merged[row][key]
                continue
            weight = weight_of(name)
            module_path = name[: -len(".weight")] if name.endswith(".weight") else None
            can_run = (
                module_path is not None
                and function is None
                and (offset is None or offset[0] == 0)
                and weight is not None
                and _scales_linearly(patch)
            )
            if not can_run:
                if not steady:
                    counts["held"] += 1
                merged[row][key] = patch
                factors[row][key] = weight_factor
                continue
            if not steady and first[row] == 0.0:
                run = True
            elif mode == APPLY_MODES[2]:
                run = False
            elif mode == APPLY_MODES[1]:
                run = True
            elif _is_quantized(weight):
                run = True
                counts["quantized"] += 1
            else:
                factors_of = _low_rank(patch)
                run = False
                if factors_of is not None:
                    target = weight if offset is None else weight.narrow(0, offset[1], offset[2])
                    loss = merge_loss(target, factors_of[0], factors_of[1],
                                      factors_of[2] * (first[row] or 1.0) * weight_factor)
                    if loss is not None and loss > MERGE_LOSS_LIMIT:
                        run = True
                        counts["rounding"] += 1
            if run:
                counts["run time"] += 1
                running.append(Part(row, name, offset, patch, function, False, weight_factor))
                continue
            counts["merged"] += 1
            merged[row][key] = patch
            factors[row][key] = weight_factor
            if not steady:
                running.append(Part(row, name, offset, patch, None, True, weight_factor))
    return merged, factors, running, dropped, counts


def fuse_merged(merged: list[dict], first: list[float], factors: list[dict] | None = None
                ) -> tuple[list[dict], dict, int]:
    """Join the plain low-rank patches several rows merge into one weight into one patch.

    Args:
        merged: Per row, the ``{key: patch}`` it merges.
        first: Per row, the strength it merges at.
        factors: Per row, each key's block weight, or None for 1 throughout.

    Returns:
        ``(apart, joined, count)``: per row the patches left to merge at its own strength, the
        joined ``{key: patch}`` to merge at strength 1 with every row's strength folded in, and
        how many weights were joined.
    """
    import torch
    from comfy.weight_adapter.lora import LoRAAdapter

    by_key: dict[Any, list[tuple[int, Any]]] = {}
    for row, patches in enumerate(merged):
        for key, patch in patches.items():
            if first[row] != 0.0 and _low_rank(patch) is not None:
                by_key.setdefault(key, []).append((row, patch))
    apart = [dict(patches) for patches in merged]
    joined = {}
    for key, entries in by_key.items():
        if len(entries) < 2:
            continue
        ups, downs = [], []
        for row, patch in entries:
            up, down, scale = _low_rank(patch)
            weight = (factors[row].get(key, 1.0) if factors else 1.0)
            ups.append(up.float() * (scale * first[row] * weight))
            downs.append(down.float())
            del apart[row][key]
        dtype = entries[0][1].weights[0].dtype
        joined[key] = LoRAAdapter(
            set(), (torch.cat(ups, dim=1).to(dtype), torch.cat(downs, dim=0).to(dtype), None, None, None, None))
    return apart, joined, len(joined)


class _State:
    """The strength each row adds at run time on the current step.

    Attributes:
        timeline: The rows' strengths.
        model_sampling: The model's sampling object, for the noise level axis.
        first: Per row, the strength its merged parts were merged at.
        levels: Per row, its strength on the current step.
        version: Counts every change of ``levels``.
    """

    def __init__(self, timeline: Timeline, model_sampling):
        self.timeline = timeline
        self.model_sampling = model_sampling
        self.first = timeline.first()
        self.levels = list(self.first)
        self.version = 0

    def set_step(self, strengths: list[float]) -> None:
        """Take each row's strength for the step."""
        if strengths != self.levels:
            self.levels = list(strengths)
            self.version += 1

    def wrapper(self, executor, *args, **kwargs):
        """Read the step a model call belongs to, set each row's strength, then run the call.

        Args:
            executor: The next wrapper, or the model call itself.
            args: The model call's positional arguments: ``x``, ``t``, ``c_concat``,
                ``c_crossattn``, ``control``, ``transformer_options``.
            kwargs: The model call's keyword arguments.

        Returns:
            What the model call answers.
        """
        sigma = args[1] if len(args) > 1 else kwargs.get("t")
        options = args[5] if len(args) > 5 else kwargs.get("transformer_options")
        levels = (options or {}).get(schedule.RUN_SIGMAS)
        if levels is None:
            levels = (options or {}).get("sample_sigmas")
        found = schedule.step_of(sigma, levels) if sigma is not None else None
        if found is None:
            self.set_step(self.first)
        else:
            index, steps = found
            try:
                listed = [float(level) for level in levels.flatten().tolist()]
            except AttributeError:
                listed = [float(level) for level in levels]
            self.set_step(self.timeline.at(index, steps, listed, self.model_sampling))
        return executor(*args, **kwargs)


class _Group:
    """The plain low-rank parts on one slice of one layer, joined along the rank axis.

    Attributes:
        offset: ``(start, length)`` of the output columns the group adds into, or None for all.
        rows: Per rank column, the row it belongs to.
        scales: Per rank column, the factor's own scale.
        merged: Per rank column, whether its part is also merged into the weight.
        index: The group's number in the bank.
    """

    def __init__(self, offset, index: int):
        self.offset = offset
        self.index = index
        self.rows: list[int] = []
        self.scales: list[float] = []
        self.merged: list[bool] = []
        self.ups: list = []
        self.downs: list = []
        self.cached = None

    def add(self, row: int, up, down, scale: float, merged: bool) -> None:
        """Join one part's factors onto the group."""
        rank = int(down.shape[0])
        self.rows += [row] * rank
        self.scales += [scale] * rank
        self.merged += [merged] * rank
        self.ups.append(up)
        self.downs.append(down)

    def vector(self, state: _State, device, dtype):
        """Per rank column, the scale the step multiplies its column by, or None for all zero."""
        import torch

        tag = (state.version, device, dtype)
        if self.cached is not None and self.cached[0] == tag:
            return self.cached[1]
        values = [
            scale * (state.levels[row] - (state.first[row] if merged else 0.0))
            for row, scale, merged in zip(self.rows, self.scales, self.merged)
        ]
        vector = None if not any(values) else torch.tensor(values, dtype=dtype, device=device)
        self.cached = (tag, vector)
        return vector


class _Layer:
    """Every run-time part on one layer, added to its output by a forward hook.

    Attributes:
        module: The layer.
        groups: Its plain low-rank groups.
        others: ``(adapter, row, offset, merged, factor)`` for each adapter added through core's
            term, ``factor`` its block weight.
        biases: ``(vector, row, merged, factor)`` for each bias change, added at the step's
            strength times its block weight.
    """

    def __init__(self, module, state: _State, bank_ref: Callable):
        self.module = module
        self.state = state
        self.bank_ref = bank_ref
        self.groups: dict[Any, _Group] = {}
        self.others: list[tuple[Any, int, tuple | None, bool, float]] = []
        self.biases: list[tuple[Any, int, bool, float]] = []
        self.handle = None

    def inject(self) -> None:
        """Hook the layer, and have core run the layer's own forward even on fused paths."""
        if self.handle is not None:
            return
        held = getattr(self.module, "_was_lora_hooks", 0)
        if held == 0:
            self.module._was_lora_force = getattr(self.module, "comfy_force_forward", False)
        self.module._was_lora_hooks = held + 1
        self.module.comfy_force_forward = True
        self.handle = self.module.register_forward_hook(self.hook)

    def eject(self) -> None:
        """Unhook the layer."""
        if self.handle is None:
            return
        self.handle.remove()
        self.handle = None
        held = max(0, getattr(self.module, "_was_lora_hooks", 1) - 1)
        self.module._was_lora_hooks = held
        if held == 0:
            self.module.comfy_force_forward = getattr(self.module, "_was_lora_force", False)

    def hook(self, module, args, output):
        """Add every part at the step's strength into the layer's output.

        Args:
            module: The layer.
            args: The layer's positional inputs, the first being ``x``.
            output: What the layer answered.

        Returns:
            The output with every part added, or None to keep it as it was.
        """
        import torch

        if not args or not torch.is_tensor(output) or not torch.is_tensor(args[0]):
            return None
        x = args[0]
        result = output
        if result.requires_grad or not result.is_contiguous():
            result = result.contiguous().clone()
        if self.groups and x.shape[-1] > 0:
            bank = self.bank_ref()
            flat_x = x.reshape(-1, x.shape[-1])
            flat_out = result.view(-1, result.shape[-1])
            for group in self.groups.values():
                vector = group.vector(self.state, x.device, x.dtype)
                if vector is None:
                    continue
                down = getattr(bank, f"down_{group.index}")
                up = getattr(bank, f"up_{group.index}")
                if down.device != x.device or down.dtype != x.dtype:
                    down = down.to(device=x.device, dtype=x.dtype, non_blocking=True)
                    up = up.to(device=x.device, dtype=x.dtype, non_blocking=True)
                target = flat_out if group.offset is None else flat_out.narrow(1, group.offset[0], group.offset[1])
                tokens = flat_x.shape[0]
                step = max(1, SLICE_BYTES // max(1, int(down.shape[0]) * x.element_size()))
                for start in range(0, tokens, step):
                    stop = min(tokens, start + step)
                    hidden = torch.mm(flat_x[start:stop], down.t())
                    hidden.mul_(vector)
                    target[start:stop].addmm_(hidden, up.t())
        for vector, row, merged, weight in self.biases:
            level = (self.state.levels[row] - (self.state.first[row] if merged else 0.0)) * weight
            if level != 0.0:
                result.add_(vector.to(device=result.device, dtype=result.dtype), alpha=level)
        for adapter, row, offset, merged, weight in self.others:
            level = (self.state.levels[row] - (self.state.first[row] if merged else 0.0)) * weight
            if level == 0.0:
                continue
            adapter.multiplier = level
            result = _add_other(adapter, x, result, offset)
        return result


def _add_other(adapter, x, result, offset):
    """Add an adapter's forward-time term into an output, in token slices on a linear layer."""
    import torch

    axis = 1 if getattr(adapter, "is_conv", False) else result.ndim - 1
    if getattr(adapter, "is_conv", False) or x.ndim < 2:
        part = adapter.h(x, result)
        target = result if offset is None else result.narrow(axis, offset[1], offset[2])
        target.add_(part)
        return result
    flat_x = x.reshape(-1, x.shape[-1])
    flat_out = result.view(-1, result.shape[-1])
    width = flat_out.shape[-1] if offset is None else offset[2]
    step = max(1, OTHER_SLICE_BYTES // max(1, width * result.element_size() * 3))
    for start in range(0, flat_x.shape[0], step):
        stop = min(flat_x.shape[0], start + step)
        part = adapter.h(flat_x[start:stop], flat_out[start:stop])
        target = flat_out[start:stop]
        if offset is not None:
            target = target.narrow(1, offset[1], offset[2])
        target.add_(part.to(target.dtype))
        del part
    return result


def _shape_adapter(adapter, module) -> None:
    """Give an adapter the layer facts its forward-time term reads."""
    from comfy.weight_adapter.bypass import get_module_type_info

    info = get_module_type_info(module)
    adapter.is_conv = info["is_conv"]
    adapter.conv_dim = info["conv_dim"]
    adapter.kernel_size = info["kernel_size"]
    adapter.in_channels = info["in_channels"]
    adapter.out_channels = info["out_channels"]
    adapter.kw_dict = (
        {"stride": info["stride"], "padding": info["padding"], "dilation": info["dilation"],
         "groups": info["groups"]}
        if info["is_conv"] else {}
    )


def _compute_dtype(model):
    """The dtype the model computes in, or bfloat16 where it does not say."""
    import torch

    try:
        dtype = model.model.get_dtype_inference()
    except Exception:  # noqa: BLE001
        dtype = None
    return dtype if dtype in (torch.float32, torch.float16, torch.bfloat16) else torch.bfloat16


def attach(model, running: list[Part], timeline: Timeline, node: str = "Power LoRA Loader"):
    """A copy of a model whose run-time parts are added at each step's strength.

    Args:
        model: The model, with every merged part already patched in.
        running: The parts :func:`plan_parts` chose to run at run time, and the merged parts of
            rows whose strength changes during a run.
        timeline: The rows' strengths.
        node: The display name messages are written against.

    Returns:
        ``(model, layers, bytes)``: the copy, or ``model`` itself with nothing to run, the number
        of layers hooked, and the size of the factors it holds.

    Raises:
        RuntimeError: This ComfyUI has no forward-time LoRA support.
    """
    import comfy.model_management
    import comfy.model_patcher
    import comfy.utils
    import torch
    from comfy.patcher_extension import PatcherInjection, WrappersMP

    try:
        import comfy.weight_adapter.bypass  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            f"{node} adds LoRAs at run time through ComfyUI's forward-time LoRA support, which this "
            f"ComfyUI does not have. Update ComfyUI, or set apply_mode to merged with single strengths."
        ) from error

    if not running:
        return model, 0, 0
    try:
        model_sampling = model.get_model_object("model_sampling")
    except AttributeError:
        model_sampling = None
    state = _State(timeline, model_sampling)
    layers: dict[str, _Layer] = {}
    bank = torch.nn.Module()
    dtype = _compute_dtype(model)
    count = 0

    def bank_ref():
        return bank

    for part in running:
        path = part.key.rsplit(".", 1)[0]
        layer = layers.get(path)
        if layer is None:
            try:
                module = comfy.utils.get_attr(model.model, path)
            except AttributeError:
                continue
            layer = layers[path] = _Layer(module, state, bank_ref)
        merged = part.merged
        change = _bias_change(part.patch) if part.key.endswith(".bias") else None
        if change is not None:
            layer.biases.append((change, part.row, merged, part.factor))
            continue
        factors = _low_rank(part.patch)
        is_linear = getattr(getattr(layer.module, "weight", None), "ndim", 0) == 2
        if factors is not None and is_linear:
            up, down, scale = factors
            slot = None if part.offset is None else (int(part.offset[1]), int(part.offset[2]))
            group = layer.groups.get(slot)
            if group is None:
                group = layer.groups[slot] = _Group(slot, count)
                count += 1
            group.add(part.row, up, down, scale * part.factor, merged)
        else:
            _shape_adapter(part.patch, layer.module)
            layer.others.append((part.patch, part.row, part.offset, merged, part.factor))

    held = 0
    for layer in layers.values():
        for group in layer.groups.values():
            down = torch.cat([factor.to(dtype) for factor in group.downs], dim=0)
            up = torch.cat([factor.to(dtype) for factor in group.ups], dim=1)
            bank.register_parameter(f"down_{group.index}", torch.nn.Parameter(down, requires_grad=False))
            bank.register_parameter(f"up_{group.index}", torch.nn.Parameter(up, requires_grad=False))
            held += (down.numel() + up.numel()) * down.element_size()
            group.ups = group.downs = []
    layers = {path: layer for path, layer in layers.items() if layer.groups or layer.others or layer.biases}
    if not layers:
        return model, 0, 0

    patched = model.clone()
    every = list(layers.values())

    def inject(_patcher) -> None:
        for layer in every:
            layer.inject()

    def eject(_patcher) -> None:
        for layer in reversed(every):
            layer.eject()

    existing = patched.get_injections(INJECTION_KEY) or []
    patched.set_injections(INJECTION_KEY, [*existing, PatcherInjection(inject=inject, eject=eject)])
    patched.add_wrapper_with_key(WrappersMP.APPLY_MODEL, WRAPPER_KEY, state.wrapper)
    if held:
        holder = comfy.model_patcher.ModelPatcher(
            bank,
            load_device=comfy.model_management.get_torch_device(),
            offload_device=comfy.model_management.unet_offload_device(),
        )
        patched.set_additional_models(BANK_KEY, [*patched.get_additional_models_with_key(BANK_KEY), holder])
    return patched, len(every), held
