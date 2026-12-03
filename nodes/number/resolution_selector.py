"""Pick a width and a height from an aspect ratio and one measurement."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.image import resolution


class ResolutionSelector(io.ComfyNode):
    """Turn an aspect ratio and one measurement into a width and a height."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASResolutionSelector",
            display_name="Resolution Selector (Advanced)",
            search_aliases=[
                "WASResolutionSelector",
                "Resolution Selector",
                "aspect ratio",
                "resolution",
                "image size",
                "width height",
            ],
            category="WAS Suite/Number",
            description=(
                "Pick a shape and an area in megapixels, and get the width and height that "
                "match. Every shape is listed portrait and landscape, and the panel draws the "
                "frame and sets the shape by dragging its corner. An edge in pixels can set the "
                "size instead, and both sides land on a whole step."
            ),
            inputs=[
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(resolution.RATIOS),
                    default="1:1",
                    tooltip=(
                        "The shape, width:height. 16:9 is widescreen, 9:16 the same shape "
                        "portrait, 1:1 square. Sorted by the first number, then the second, "
                        "from 1:1 to 21:9."
                    ),
                ),
                io.Combo.Input(
                    "size_by",
                    options=list(resolution.DRIVERS),
                    default="megapixels",
                    tooltip=(
                        "How the size is set. `megapixels` holds the area at the megapixels "
                        "widget whatever the shape. `long edge`, `short edge`, `width` and "
                        "`height` hold that side at the pixels typed in size instead."
                    ),
                ),
                io.Int.Input(
                    "size",
                    default=1024,
                    min=8,
                    max=resolution.MAX_EDGE,
                    step=8,
                    tooltip=(
                        "The side in pixels, read when size_by is `long edge`, `short edge`, "
                        "`width` or `height`. 1024 on the long edge of 16:9 is 1024 by 576."
                    ),
                ),
                io.Float.Input(
                    "megapixels",
                    default=1.0,
                    min=0.01,
                    max=64.0,
                    step=0.01,
                    tooltip=(
                        "The area in megapixels, read when size_by is `megapixels` and counted "
                        "as realworld_mp says. With it off, 1.0 is 1024 by 1024 at 1:1, and "
                        "1344 by 768 at 16:9 on a step of 64."
                    ),
                ),
                io.Int.Input(
                    "multiple_of",
                    default=64,
                    min=1,
                    max=256,
                    tooltip=(
                        "Step both sides land on. 8 = the least a latent takes; 64 = what most "
                        "model families were trained on. Snapping moves a side by up to half "
                        "a step, so the ratio output may differ slightly from the one asked "
                        "for."
                    ),
                ),
                io.Boolean.Input(
                    "realworld_mp",
                    default=False,
                    tooltip=(
                        "Off: a megapixel is 1024 by 1024, as ComfyUI counts it. On: 1,000,000 "
                        "pixels. Applies to megapixels, the megapixels output and the label. "
                        "Both sides still land on the step: 0.98 at 16:9 on 32 is 1344 by 768 "
                        "off, 1312 by 736 on."
                    ),
                ),
            ],
            outputs=[
                io.Int.Output(
                    display_name="width",
                    tooltip="Width in pixels, a whole number of steps.",
                ),
                io.Int.Output(
                    display_name="height",
                    tooltip="Height in pixels, a whole number of steps.",
                ),
                io.Float.Output(
                    display_name="ratio",
                    tooltip=(
                        "Width divided by height as it came out, after the step was applied. "
                        "Compare it with the shape you asked for to see what the step cost."
                    ),
                ),
                io.Float.Output(
                    display_name="megapixels",
                    tooltip=(
                        "Area of the pair in megapixels as realworld_mp counts them, whichever "
                        "way it was sized. "
                        "Read it to keep two different shapes to the same cost."
                    ),
                ),
                io.String.Output(
                    display_name="label",
                    tooltip=(
                        "The pair written out, as '1024 x 576, 16:9, 0.56 MP'. Feed it to a "
                        "filename prefix or a caption so a render records its own size."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(
        cls, aspect_ratio, size_by="megapixels", size=1024, megapixels=1.0, multiple_of=64,
        realworld_mp=False,
    ) -> io.NodeOutput:
        """Work out the pair and describe it.

        Args:
            aspect_ratio: The shape, as an entry from the widget's list, width first.
            size_by: Which measurement is being given.
            size: The measurement in pixels.
            megapixels: The measurement in megapixels.
            multiple_of: Step both sides land on.
            realworld_mp: Count a megapixel as 1,000,000 pixels rather than 1024 by 1024.

        Returns:
            The width and height, the ratio and area they came to, and a label.
        """
        unit = resolution.megapixel_unit(bool(realworld_mp))
        width, height = resolution.resolve(aspect_ratio, size_by, size, megapixels, multiple_of, unit)
        area = width * height / unit
        label = f"{width} x {height}, {aspect_ratio}, {area:.2f} MP"
        return io.NodeOutput(width, height, width / height, area, label,
                             ui={"was_resolution": [{"aspect_ratio": str(aspect_ratio)}]})
