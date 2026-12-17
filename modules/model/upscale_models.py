"""Image upscale models: the SPAN-F network, loading upscale model files, and folding SPAN.

Loaded models are spandrel ``ImageModelDescriptor`` objects carrying a ComfyUI ``patcher``, the
``UPSCALE_MODEL`` every upscale node takes. Images are ``(batch, channels, height, width)`` in
``[0, 1]``.
"""

from __future__ import annotations

import math
import types

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["ARCH_ID", "ARCH_NAME", "SPANF", "fold", "load", "unfold"]

#: Id the SPAN-F architecture is detected under in the pack's own registry.
ARCH_ID = "was_spanf"

#: Name a SPAN-F model reports as its architecture.
ARCH_NAME = "SPAN-F"

#: Keys every SPAN-F checkpoint holds.
SPANF_KEYS = (
    "conv_near.weight",
    "block_1.c1_r.eval_conv.weight",
    "block_1.c3_r.eval_conv.weight",
    "conv_cat.weight",
    "conv_2.eval_conv.weight",
)

#: Module spandrel's SPAN architecture lives in, whose reparameterised convolutions fold.
SPAN_MODULE = "spandrel.architectures.SPAN"

#: Slope of the leaky ReLU a reparameterised convolution may end with.
RELU_SLOPE = 0.05


class _Conv(nn.Module):
    """A 3x3 convolution stored under ``eval_conv``."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.eval_conv = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.eval_conv(x)


class _Block(nn.Module):
    """Three convolutions with SiLU between them, gated by parameter-free attention when the width is kept."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.c1_r = _Conv(c_in, c_out)
        self.c2_r = _Conv(c_out, c_out)
        self.c3_r = _Conv(c_out, c_out)
        self.attends = c_in == c_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.c3_r(F.silu(self.c2_r(F.silu(self.c1_r(x)))))
        if not self.attends:
            return out
        return (out + x) * (torch.sigmoid(out) - 0.5)


class SPANF(nn.Module):
    """SPAN-F, the lighter SPAN, with its convolutions stored folded."""

    def __init__(
        self, *, in_channels: int = 3, feature_channels: int = 32, scale: int = 4, blocks: int = 5
    ) -> None:
        super().__init__()
        self.scale = int(scale)
        self.blocks = int(blocks)
        sub_pixels = in_channels * self.scale ** 2
        self.conv_near = nn.Conv2d(
            in_channels, sub_pixels, kernel_size=3, padding=1, groups=in_channels, bias=False
        )
        for index in range(1, self.blocks + 1):
            width_in = in_channels if index == 1 else feature_channels
            setattr(self, f"block_{index}", _Block(width_in, feature_channels))
        self.conv_cat = nn.Conv2d(feature_channels * 2 + sub_pixels, feature_channels, 1, bias=True)
        self.conv_2 = _Conv(feature_channels, sub_pixels)
        self.depth_to_space = nn.PixelShuffle(self.scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        near = self.conv_near(x)
        first = out = self.block_1(x)
        for index in range(2, self.blocks + 1):
            out = getattr(self, f"block_{index}")(out)
        out = self.conv_cat(torch.cat([near, out, first], 1))
        return self.depth_to_space(self.conv_2(out))


def _spanf_hyperparameters(state_dict) -> dict:
    """The SPAN-F shape a state dict holds.

    Returns:
        ``in_channels``, ``feature_channels``, ``scale`` and ``blocks``.

    Raises:
        ValueError: The convolution widths do not describe a whole scale factor.
    """
    first = state_dict["block_1.c1_r.eval_conv.weight"]
    in_channels, feature_channels = int(first.shape[1]), int(first.shape[0])
    sub_pixels = int(state_dict["conv_near.weight"].shape[0])
    scale = int(round(math.sqrt(sub_pixels / in_channels)))
    if scale < 1 or scale * scale * in_channels != sub_pixels:
        raise ValueError(
            f"this SPAN-F file widens {in_channels} channels to {sub_pixels}, which is no whole "
            f"scale factor"
        )
    blocks = 1
    while f"block_{blocks + 1}.c1_r.eval_conv.weight" in state_dict:
        blocks += 1
    return {
        "in_channels": in_channels,
        "feature_channels": feature_channels,
        "scale": scale,
        "blocks": blocks,
    }


def _registry():
    """A spandrel registry holding SPAN-F alone."""
    from spandrel import Architecture, ArchRegistry, ArchSupport, ImageModelDescriptor
    from spandrel.util import KeyCondition

    class SPANFArch(Architecture[SPANF]):
        """SPAN-F, detected by its folded convolutions and grouped input convolution."""

        def __init__(self) -> None:
            super().__init__(id=ARCH_ID, name=ARCH_NAME, detect=KeyCondition.has_all(*SPANF_KEYS))

        def load(self, state_dict):
            shape = _spanf_hyperparameters(state_dict)
            model = SPANF(**shape)
            return ImageModelDescriptor(
                model,
                state_dict,
                architecture=self,
                purpose="SR" if shape["scale"] > 1 else "Restoration",
                tags=[f"{shape['feature_channels']}nf", f"{shape['blocks']} blocks"],
                supports_half=True,
                supports_bfloat16=True,
                scale=shape["scale"],
                input_channels=shape["in_channels"],
                output_channels=shape["in_channels"],
            )

    registry = ArchRegistry()
    registry.add(ArchSupport.from_architecture(SPANFArch()))
    return registry


def _folded_forward(self, x: torch.Tensor) -> torch.Tensor:
    """A reparameterised convolution's forward pass with its weights already folded."""
    out = self.eval_conv(x)
    if getattr(self, "has_relu", False):
        out = F.leaky_relu(out, negative_slope=RELU_SLOPE)
    return out


def fold(model: nn.Module) -> list[nn.Module]:
    """Fold each of SPAN's reparameterised convolutions into its single 3x3 once, for every call after.

    Args:
        model: An upscale network, in the dtype its weights were loaded in.

    Returns:
        The convolutions folded by this call, for :func:`unfold`.
    """
    folded = []
    with torch.no_grad():
        for module in model.modules():
            if "forward" in vars(module) or module.training:
                continue
            if type(module).__name__ != "Conv3XC" or not type(module).__module__.startswith(SPAN_MODULE):
                continue
            module.update_params()
            module.forward = types.MethodType(_folded_forward, module)
            folded.append(module)
    return folded


def unfold(modules) -> None:
    """Return convolutions :func:`fold` folded to folding their weights on every call."""
    for module in modules:
        vars(module).pop("forward", None)


def load(path: str):
    """Load an upscale model file, SPAN-F included, with SPAN folded.

    Args:
        path: Full path of a ``.pth``, ``.pt``, ``.ckpt`` or ``.safetensors`` file.

    Returns:
        A spandrel ``ImageModelDescriptor`` carrying a ComfyUI ``patcher``.

    Raises:
        ValueError: The file holds no architecture spandrel or SPAN-F knows, or holds a model
            that is not a single-picture upscaler.
    """
    import os

    import comfy.model_management
    import comfy.model_patcher
    import comfy.utils
    from spandrel import ImageModelDescriptor, ModelLoader, UnsupportedModelError

    state_dict = comfy.utils.load_torch_file(path, safe_load=True)
    if "module.layers.0.residual_group.blocks.0.norm1.weight" in state_dict:
        state_dict = comfy.utils.state_dict_prefix_replace(state_dict, {"module.": ""})
    try:
        descriptor = ModelLoader().load_from_state_dict(state_dict)
    except UnsupportedModelError:
        try:
            descriptor = ModelLoader(registry=_registry()).load_from_state_dict(state_dict)
        except UnsupportedModelError:
            raise ValueError(
                f"{os.path.basename(path)} holds no upscale architecture this install knows. "
                f"Check that it is an image upscale model rather than a diffusion model or a LoRA."
            ) from None
    if not isinstance(descriptor, ImageModelDescriptor):
        raise ValueError(
            f"{os.path.basename(path)} is a {descriptor.architecture.name} model, which works on "
            f"a picture and a mask together rather than upscaling a picture."
        )
    descriptor.eval()
    fold(descriptor.model)

    options = {}
    try:
        import comfy.storage

        options["fast_disk"] = comfy.storage.state_dict_fast_disk(state_dict)
    except (ImportError, AttributeError):
        pass
    patcher = getattr(comfy.model_patcher, "CoreModelPatcher", comfy.model_patcher.ModelPatcher)
    descriptor.patcher = patcher(
        descriptor.model,
        load_device=comfy.model_management.get_torch_device(),
        offload_device=comfy.model_management.unet_offload_device(),
        **options,
    )
    return descriptor
