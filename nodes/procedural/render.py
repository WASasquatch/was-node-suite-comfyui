"""A procedural graph drawn as pictures."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat import limits
from ...modules.compat.types import FIELD


class ProceduralRender(io.ComfyNode):
    """A field drawn to frames and a mask."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralRender",
            display_name="Procedural Render",
            search_aliases=["WASProceduralRender", "Procedural Render", "shader render", "draw", "rasterize", "output"],
            category="WAS Suite/Procedural/Draw",
            description=(
                "Draw a procedural graph as a picture or a clip, with a mask of what is covered. The same graph "
                "draws at any size without changing its look, and can come out as a loop or a tile."
            ),
            inputs=[
                io.MultiType.Input("field", [FIELD, io.Image, io.Mask], tooltip="What is drawn: colour, or any value to look at it."),
                io.Int.Input("width", default=1024, min=16, max=limits.max_resolution(), step=8, tooltip="Pixels across, as `1920`. The look stays the same at any size."),
                io.Int.Input("height", default=1024, min=16, max=limits.max_resolution(), step=8, tooltip="Pixels down, as `1080`. Sizes in the graph are measured against it."),
                io.Int.Input("frames", default=1, min=1, max=100000, tooltip="Frames drawn: `1` = a still; `96` = four seconds at 24 fps."),
                io.Float.Input("fps", default=24.0, min=1.0, max=240.0, step=1.0, tooltip="Frames a second, as `24`, which sets how fast time and simulations run."),
                io.String.Input("background", default="#000000", tooltip="Colour behind whatever is clear, as `#f4ecd8`. `clear` = none, for stickers and sprites: join the picture and its mask for transparency."),
                io.Image.Input("match", optional=True,
                               tooltip="A picture or clip whose width and height are used instead of the ones above, and a clip's frame count too, as `96`."),
                io.Audio.Input("audio", optional=True,
                               tooltip="A sound the clip lasts as long as, in place of `frames`, such as the song it moves to."),
                io.Float.Input("loop", default=0.0, min=0.0, max=600.0, step=0.1,
                               tooltip="Seconds of the end melted into the beginning, so any clip loops as a GIF or WebP: `0` = off; `0.5` = a quick melt; `1.5` = soft. With `match`, the clip comes out that much shorter."),
                io.Combo.Input("tile", options=["off", "across", "down", "both"], default="off",
                               tooltip="Melts opposite edges together, so any picture tiles: `across` = side to side, for a panorama; `both` = a texture for floors, cloth and games."),
                io.Float.Input("tile_blend", default=0.12, min=0.01, max=0.5, step=0.01,
                               tooltip="Share of the picture the edges melt over when `tile` is on: `0.05` = tight; `0.12` = usual; `0.3` = soft, for clouds and stone."),
            ],
            outputs=[
                io.Image.Output(display_name="image", tooltip="The finished frames."),
                io.Mask.Output(display_name="mask", tooltip="What is covered, white, before the background is laid in."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, field, width=1024, height=1024, frames=1, fps=24.0, background="#000000",
                match=None, audio=None, loop=0.0, tile="off", tile_blend=0.12) -> io.NodeOutput:
        import comfy.model_management as management
        import comfy.utils

        from ...modules.image import scratch
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields
        from ...modules.procedural.draw import CLEAR, RENDER_BYTES, frames_of, render, seams_of

        keep(cls, field=field, width=width, height=height, frames=frames, fps=fps, background=background,
             match=match, audio=audio)
        if match is not None:
            count, height, width = (int(size) for size in match.shape[:3])
            frames = count if count > 1 else frames
        if audio is not None:
            frames = frames_of(audio, fps)
        seams = seams_of(width, height, frames, fps, loop, tile, tile_blend)
        if match is not None and len(match) > 1:
            # The melt is taken from the clip itself, which has nothing past its end.
            frames -= seams.time
        device = management.get_torch_device()
        management.free_memory(width * height * RENDER_BYTES, device)
        progress = comfy.utils.ProgressBar(frames + seams.time)

        behind = None if str(background).strip().lower() in CLEAR else fields.color_of(background)

        def step():
            management.throw_exception_if_processing_interrupted()
            progress.update(1)

        image, mask = render(core.as_field(field), width, height, frames, fps, behind, device,
                             store=lambda shape: scratch.allocate(shape, node="Procedural Render",
                                                                  advice="Draw fewer frames, or a smaller canvas."),
                             step=step, seams=seams)
        return io.NodeOutput(image, mask)
