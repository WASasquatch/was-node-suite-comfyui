"""Procedural work saved as a shader or a web page."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralExport(io.ComfyNode):
    """A field written out for use outside ComfyUI."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralExport",
            display_name="Procedural Export",
            search_aliases=["WASProceduralExport", "Procedural Export", "export shader", "save glsl", "shadertoy export", "html", "web page", "webgl"],
            category="WAS Suite/Procedural/Output",
            description=(
                "Take procedural work out of ComfyUI. Save it as one GLSL shader for Shadertoy, a game or a site, "
                "or as a single web page that plays it in a browser with its own shaders, pictures included."
            ),
            inputs=[
                io.MultiType.Input("field", [FIELD, io.Image],
                                   tooltip="What is exported: the look as it would go into Procedural Render."),
                io.Combo.Input("how", options=["web page", "shadertoy", "glsl"], default="web page",
                               tooltip="`web page` = one .html file that plays in a browser; `shadertoy` = text for its Image tab; `glsl` = a fragment shader with `u_resolution` and `u_time`. The last two hold no pictures, blurs, marks, words, loops or sound."),
                io.Int.Input("width", default=1280, min=16, max=8192,
                             tooltip="Pixels across: `1280` = quick on a phone; `1920` = full HD."),
                io.Int.Input("height", default=720, min=16, max=8192,
                             tooltip="Pixels down: `720` = quick on a phone; `1080` = full HD."),
                io.Int.Input("frames", default=240, min=1, max=100000,
                             tooltip="Frames before it starts again: `240` = ten seconds at 24; `1` = a still page, or a shader that runs on without end."),
                io.Float.Input("fps", default=24.0, min=1.0, max=240.0, step=1.0,
                               tooltip="Frames a second: `24` = film; `60` = smooth, and a larger page."),
                io.String.Input("background", default="#000000",
                                tooltip="Colour behind whatever is clear, as `#000000` or `navy`."),
                io.String.Input("filename_prefix", default="procedural/export",
                                tooltip="Folder and start of the name under ComfyUI/output, as `procedural/export`. A number is added, and nothing is replaced."),
            ],
            outputs=[
                io.String.Output(display_name="text", tooltip="The shader, or where the page was saved.")
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
            is_output_node=True,
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, field, how="web page", width=1280, height=720, frames=240, fps=24.0, background="#000000",
                filename_prefix="procedural/export") -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        import os

        import comfy.model_management as management
        import comfy.utils
        import folder_paths

        from ...modules.procedural import core, export, fields
        from ...modules.util import sandbox

        keep(cls, field=field)
        item, behind = core.as_field(field), fields.color_of(background)
        base = folder_paths.get_output_directory()
        folder, name, count, _, _ = sandbox.save_image_path(filename_prefix, base)
        if how == "web page":
            progress = comfy.utils.ProgressBar(frames)

            def step():
                management.throw_exception_if_processing_interrupted()
                progress.update(1)

            made, ending = export.page(item, behind, width, height, frames, fps, name, step), "html"
        else:
            made, ending = export.text(item, behind, width, height, frames, fps, how), "frag"
        path = sandbox.resolve_write_file(folder, f"{name}_{count:05}_.{ending}")
        while path.exists():
            count += 1
            path = sandbox.resolve_write_file(folder, f"{name}_{count:05}_.{ending}")
        with open(path, "w", encoding="utf-8", newline="\n") as file:
            file.write(made)
        shown = os.path.relpath(path, base).replace(os.sep, "/")
        said = f"Saved to output/{shown}"
        return io.NodeOutput(said if ending == "html" else made, ui={"text": [said]})
