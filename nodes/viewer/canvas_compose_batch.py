"""Combining image batches of different sizes into one, on a transparent canvas."""

from __future__ import annotations

import functools

from comfy_api.latest import io

from ...modules import log
from ...modules.image import fit
from ...modules.image.batching import IMAGE_SLOTS, MAX_SLOTS, frames, image_slot_template
from ...modules.interface import size_report
from ...modules.util.slots import connected_in_order

REQUIRES = "viewer"

logger = log.get_logger("nodes.viewer")

#: Size of the transparent stand-in returned when no slot is fed.
EMPTY_SIZE = 64

#: Mask slot ids, each the transparency of the image slot with the same letter.
MASK_SLOTS = (
    "masks_a", "masks_b", "masks_c", "masks_d", "masks_e", "masks_f", "masks_g",
    "masks_h", "masks_i", "masks_j", "masks_k", "masks_l", "masks_m", "masks_n",
    "masks_o", "masks_p", "masks_q", "masks_r", "masks_s", "masks_t", "masks_u",
    "masks_v", "masks_w", "masks_x", "masks_y", "masks_z",
)

#: Colour channels in an IMAGE that carries no alpha.
RGB = 3


def _mask_planes(mask, slot: str):
    """One mask input as ``(batch, height, width)`` planes.

    Args:
        mask: A ``MASK`` tensor, ``(batch, height, width)``, ``(batch, 1, height, width)`` or a
            single ``(height, width)``.
        slot: Socket id the mask arrived on, named in the refusal.

    Returns:
        The mask with a batch axis.

    Raises:
        ValueError: The tensor is none of those shapes, or holds no plane.
    """
    shape = tuple(int(axis) for axis in getattr(mask, "shape", ()))
    if len(shape) == 2:
        return mask.unsqueeze(0)
    if len(shape) == 3 and shape[0] > 0:
        return mask
    if len(shape) == 4 and shape[0] > 0 and shape[1] == 1:
        return mask[:, 0]
    described = f"shaped {shape}" if shape else "not a tensor at all"
    raise ValueError(
        f"CV Canvas Compose Batch: {slot} did not arrive as a mask. A MASK is (batch, height, "
        f"width), (batch, 1, height, width) or a single (height, width) plane, and this one is "
        f"{described}. Feed it the "
        f"mask output of the node that loaded the image, such as Load Image."
    )


def _with_alpha(frame, planes, index: int):
    """One frame in colour, its alpha taken from a mask where one is wired.

    Args:
        frame: A ``(1, height, width, channels)`` image.
        planes: The slot's mask as ``(batch, height, width)``, white where transparent, or
            None to keep the frame's own alpha.
        index: The frame's place in its slot, which picks the plane, cycling.

    Returns:
        A ``(1, height, width, 4)`` frame where a mask is wired. Otherwise the frame itself,
        or a 3 channel copy of a grey one.
    """
    import torch

    channels = int(frame.shape[-1])
    colour = frame[..., :RGB] if channels >= RGB else frame[..., :1].expand(-1, -1, -1, RGB)
    if planes is None:
        return frame if channels >= RGB else colour
    height, width = int(frame.shape[1]), int(frame.shape[2])
    plane = planes[index % int(planes.shape[0])].to(device=frame.device, dtype=torch.float32)
    if tuple(plane.shape) != (height, width):
        plane = torch.nn.functional.interpolate(
            plane[None, None], size=(height, width), mode="bilinear", align_corners=False
        )[0, 0]
    alpha = (1.0 - plane).clamp(0.0, 1.0).to(dtype=frame.dtype)
    return torch.cat((colour, alpha[None, :, :, None]), dim=-1)


class WASCanvasComposeBatch(io.ComfyNode):
    """Join any number of image batches into one, padding every image to the largest."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASCanvasComposeBatch",
            display_name="CV Canvas Compose Batch",
            search_aliases=[
                "WASCanvasComposeBatch",
                "CV Canvas Compose Batch",
                "canvas compose",
                "combine batches",
                "pad images",
            ],
            category="WAS Suite/View",
            description=(
                "Join any number of image batches into one, centring every image on a "
                "transparent canvas the size of the largest, so batches that differ in "
                "size combine where a plain batch node refuses them. A mask wired beside "
                "a slot, such as the one Load Image answers, becomes that image's "
                "transparency."
            ),
            inputs=[
                io.Autogrow.Input(
                    "images",
                    template=image_slot_template(),
                    tooltip=(
                        "The batches to join, in slot order. The list grows as slots are "
                        f"filled, up to {MAX_SLOTS}. Slots do not have to match each other "
                        "in size or in count, and an unconnected slot contributes nothing."
                    ),
                ),
                io.Autogrow.Input(
                    "masks",
                    template=io.Autogrow.TemplateNames(
                        input=io.Mask.Input(
                            "masks",
                            tooltip=(
                                "The transparency of the image slot with the same letter, "
                                "white where it is see-through, as Load Image answers it. "
                                "Resized to each image, one plane per frame, cycling."
                            ),
                        ),
                        names=list(MASK_SLOTS),
                        min=0,
                    ),
                    optional=True,
                    tooltip=(
                        "Masks paired with the image slots by letter: masks_a is the "
                        "transparency of images_a. A slot with no mask keeps the alpha its "
                        "image carries, or is opaque where it carries none."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output(
                    display_name="images",
                    tooltip=(
                        "Every image from every slot as RGBA, each centred on a transparent "
                        "canvas as wide and as tall as the largest one, its own transparency "
                        "kept. With no slot fed, a single transparent "
                        f"{EMPTY_SIZE}x{EMPTY_SIZE} image."
                    ),
                ),
                io.Int.Output(
                    display_name="count",
                    tooltip=(
                        "How many frames the batch holds, which is the total across the "
                        "slots rather than the number of slots."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(cls, images=None, masks=None) -> io.NodeOutput:
        """Pad every connected frame onto one canvas and join them.

        Args:
            images: The image slots, keyed by :data:`IMAGE_SLOTS` names.
            masks: The mask slots, keyed by :data:`MASK_SLOTS` names, or None.

        Raises:
            ValueError: A slot holds a tensor that is not an image, or a mask that is not one.
            MemoryError: Neither free memory nor any scratch drive has room for the batch.
        """
        import torch

        slots = images or {}
        names = connected_in_order(slots, IMAGE_SLOTS)
        mask_slots = masks or {}
        per_slot = []
        for name in names:
            paired = MASK_SLOTS[IMAGE_SLOTS.index(name)]
            wired = mask_slots.get(paired)
            planes = None if wired is None else _mask_planes(wired, paired)
            per_slot.append([
                _with_alpha(frame, planes, index)
                for index, frame in enumerate(frames(slots[name], name))
            ])
        flat = [frame for slot in per_slot for frame in slot]
        if not flat:
            return io.NodeOutput(torch.zeros((1, EMPTY_SIZE, EMPTY_SIZE, fit.RGBA)), 0)

        # The canvas takes the tallest and the widest frame across every slot.
        height = max(int(frame.shape[1]) for frame in flat)
        width = max(int(frame.shape[2]) for frame in flat)
        logger.debug("padding %s image(s) to %sx%s", len(flat), width, height)

        from ...modules.image import scratch

        shape = (len(flat), height, width, fit.RGBA)
        dtype = functools.reduce(torch.promote_types, (frame.dtype for frame in flat))
        if all(frame.device.type == "cpu" for frame in flat):
            stacked = scratch.allocate(
                shape,
                dtype,
                node="CV Canvas Compose Batch",
                advice="Connecting fewer frames, or a smaller largest frame, also fits it.",
            )
        else:
            stacked = torch.empty(shape, dtype=dtype, device=flat[0].device)
        for index, frame in enumerate(flat):
            fit.pad_to(frame, height, width, transparent=True, out=stacked[index:index + 1])
        # The size report pairs the smallest frame with the canvas it was padded onto.
        smallest = min(flat, key=lambda frame: int(frame.shape[1]) * int(frame.shape[2]))
        size_report.publish(
            smallest,
            stacked,
            action="padded",
            facts={"frames": " plus ".join(str(len(slot)) for slot in per_slot)},
        )
        return io.NodeOutput(stacked, int(stacked.shape[0]))
