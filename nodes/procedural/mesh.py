"""A procedural solid as a 3D model."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, MODEL_3D


class ProceduralMesh(io.ComfyNode):
    """The surface of a solid as triangles, with its colours and materials."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralMesh",
            display_name="Procedural Mesh",
            search_aliases=["WASProceduralMesh", "Procedural Mesh", "sdf to mesh", "field to mesh", "marching cubes", "surface nets",
                            "polygonize", "isosurface", "geometry nodes", "3d model", "glb"],
            category="WAS Suite/Procedural/Space",
            description=(
                "Turn any procedural solid into a real 3D model, with its colour, shine and metal, for the mesh nodes, a "
                "Three scene with path tracing, or a GLB file. The surface is closed wherever the solid is."
            ),
            inputs=[
                FIELD.Input("solid", tooltip="What to build: Procedural GLSL Solid, Procedural Solid, joined solids, or any maths where below 0 is inside."),
                io.MultiType.Input("color", [FIELD, io.Image], optional=True, tooltip="Its own colour, kept on the vertices. Unwired = white."),
                io.MultiType.Input(
                    io.Float.Input("roughness", default=0.6, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="How it shines: `0.1` = polished; `0.6` = satin; `1` = chalk. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("metal", default=0.0, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="What it is: `0` = stone, bone, wood or skin; `1` = bare metal. Takes a field."),
                io.Int.Input("detail", default=256, min=16, max=1024, step=8,
                             tooltip="Steps along its longest side: `128` = a quick look; `384` = fine relief; `768` = millions of triangles. Double makes four times the triangles."),
                io.Float.Input("reach", default=1.0, min=0.05, max=30.0, step=0.05,
                               tooltip="Canvas heights from the middle searched each way: `1` = a solid that fits the canvas; `4` = a large one. What lies beyond is cut off open."),
                io.Float.Input("height", default=0.0, min=0.0, max=1000.0, step=0.01,
                               tooltip="How tall the model is, in metres: `1.8` = a person; `0` = one metre for each canvas height."),
                io.Int.Input("materials", default=6, min=1, max=16, step=1, advanced=True,
                             tooltip="Most materials its roughness and metal are split into, each a part of the model: `1` = one shine all over; `6` = worn metal; `16` = smooth changes."),
                io.String.Input("name", default="solid", advanced=True, tooltip="What its parts are called in the model, such as `helmet`."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The model, for the mesh nodes, 3D Model Save and Three Load Model."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model."),
                io.String.Output("report", tooltip="Its size, triangles and materials, and the time taken."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, solid, color=None, roughness=0.6, metal=0.0, detail=256, reach=1.0, height=0.0, materials=6,
                name="solid") -> io.NodeOutput:
        """Build the surface, colour it and split it by shine.

        Raises:
            ValueError: No surface lies within ``reach``, or it asks for too much work.
        """
        import time

        import torch
        from comfy.model_management import get_torch_device, throw_exception_if_processing_interrupted

        from ...modules.model3d import inputs, report
        from ...modules.model3d.scene import Model3D
        from ...modules.procedural import core, fields, mesher

        def step(count):
            throw_exception_if_processing_interrupted()

        began = time.perf_counter()
        run = core.Run(512, 512, 1, 24.0, get_torch_device())
        run.halt = throw_exception_if_processing_interrupted
        reader = mesher.Mesher(run, step)
        with torch.inference_mode():
            places, faces, normals = mesher.surface(reader, core.as_field(solid), reach, detail)
            looks = mesher.look(reader, places, fields.color_of("#ffffff" if color is None else color),
                                core.as_field(roughness), core.as_field(metal))
            parts = mesher.parted(places, faces, normals, *looks, materials, height, str(name).strip()[:60] or "solid")
        # Tensors made while inference mode is on cannot be changed by the nodes after this one.
        model = Model3D(parts=parts).copy()
        seconds = time.perf_counter() - began
        low = torch.stack([part.bounds()[0] for part in parts]).amin(0)
        high = torch.stack([part.bounds()[1] for part in parts]).amax(0)
        size = " x ".join(f"{each:.3g}" for each in (high - low).tolist())
        said = f"{len(faces):,} triangles, {size} m, {len(parts)} material{'s' if len(parts) != 1 else ''}"
        text = "\n".join([f"Procedural Mesh: {said}, in {seconds:.1f} s", *(
            f"  {part.name}: {part.triangle_count:,} triangles, roughness {part.material.roughness:.2f}, metal "
            f"{part.material.metallic:.2f}" for part in parts)])
        report.publish(model, said, counts={"materials": len(parts), "seconds": round(seconds, 1)})
        hidden = cls.hidden
        wanted = inputs.mesh_wanted(getattr(hidden, "prompt", None), getattr(hidden, "unique_id", None))
        return io.NodeOutput(*inputs.node_output(model, mesh=wanted), text)
