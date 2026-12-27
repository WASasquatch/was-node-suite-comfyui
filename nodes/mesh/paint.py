"""Paint, dirt, wear and dust on a model."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D

#: Where paint can lie, in the order the menu lists them.
WHERE = ("everywhere", "hollows", "edges", "upwards", "downwards")

#: Ways a look is laid on, in the order the menu lists them.
MAPPINGS = ("solid", "box", "front", "around", "texture coordinates")

#: What it is painted onto.
ONTO = ("corners", "texture")


class MeshPaint(io.ComfyNode):
    """Lay a colour, shine and metal over a model, or only where it is hollow, worn or facing up."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshPaint",
            display_name="Mesh Paint",
            search_aliases=["WASMeshPaint", "Mesh Paint", "texture 3d model", "vertex paint", "vertex colors", "dirt", "grime", "patina",
                            "rust", "edge wear", "scratched metal", "cavity", "curvature", "snow", "moss", "dust", "3d material"],
            category="WAS Suite/3D/Build",
            description=(
                "Paint a model with any colour, picture or procedural look, with its own shine and metal: all over, down in the "
                "hollows as grime, on worn edges, or on top as snow and dust. Chain several for layers."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="The model to work on: a 3D model from another 3D node, a mesh from core's mesh nodes, or a GLB, glTF, VRM, FBX or OBJ file from Load 3D or a 3D generator such as Tripo."),
                io.MultiType.Input(io.String.Input("color", default="#8a5a2b"), [FIELD, io.Image],
                                   tooltip="The paint, as `#d9a441` for gold, or any procedural colour or picture. Empty = the colour stays and only its shine changes."),
                io.MultiType.Input(io.Float.Input("roughness", default=0.6, min=-1.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                                   tooltip="How the paint shines: `0.1` = polished; `0.6` = satin; `1` = chalk; `-1` = as it was underneath. Takes a field."),
                io.MultiType.Input(io.Float.Input("metal", default=0.0, min=-1.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                                   tooltip="What it is: `0` = paint, dirt or stone; `1` = bare metal; `-1` = as it was underneath. Takes a field."),
                io.Combo.Input("where", options=list(WHERE), default="everywhere",
                               tooltip="`everywhere`; `hollows` = grime and patina; `edges` = worn metal; `upwards` = snow, dust and moss; `downwards` = soot and damp."),
                io.Float.Input("cover", default=0.3, min=0.0, max=1.0, step=0.01, tooltip="The share of the surface it lies on, deepest or highest places first: `0.1` = the tightest creases; `0.3`; `1` = all of it. Not used for `everywhere`."),
                io.Float.Input("soft", default=0.3, min=0.0, max=1.0, step=0.01, tooltip="How gradually it ends: `0.02` = a hard rim; `0.3` = fades out."),
                io.Float.Input("size", default=0.02, min=0.0005, max=1.0, step=0.001, tooltip="How wide the hollows and edges looked for are, as a share of the model's longest side: `0.005` = fine engraving; `0.02`; `0.1` = broad dips."),
                io.Float.Input("amount", default=1.0, min=0.0, max=1.0, step=0.01, tooltip="How much of what is underneath it hides: `1` = all of it; `0.5` = a thin wash."),
                io.MultiType.Input("mask", [FIELD, io.Image, io.Mask], optional=True, tooltip="Breaks the paint up: `1` = in full; `0` = bare. A noise here makes rust and moss patchy."),
                io.Combo.Input("mapping", options=list(MAPPINGS), default="solid",
                               tooltip="How a picture, look or mask is laid on: `solid` = as if carved from a block of it; `box` = from six sides; `front` = from the viewer; `around` = wrapped round; `texture coordinates` = the model's own."),
                io.Float.Input("repeat", default=1.0, min=0.01, max=1000.0, step=0.1, tooltip="Times the look goes across the model: `1` = once along its longest side; `4` = four times as fine."),
                io.Combo.Input("onto", options=list(ONTO), default="corners",
                               tooltip="`corners` = on the triangles themselves, as fine as they are, any model; `texture` = on a picture over its texture coordinates, for models already drawn with one."),
                io.Int.Input("detail", default=0, min=0, max=4096, step=8, tooltip="For `corners`: splits triangles until this many edges fit along its longest side. `0` = leaves them; `256` = fine enough for most paint."),
                io.Int.Input("texture_size", default=2048, min=64, max=8192, step=64, advanced=True, tooltip="For `texture`: pixels along each side of the pictures made, such as `2048`."),
                io.Int.Input("materials", default=6, min=1, max=16, step=1, advanced=True, tooltip="For `corners`: most materials its shine is split into, each a part of the model. `1` = one shine all over; `6` = worn metal."),
                io.String.Input("parts", default="", advanced=True, tooltip="Parts to work on: comma-separated names or labels, wildcards allowed, such as `armor, shield*`. Empty works on every part."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The whole model: parts with their materials, and the skeleton, skin, springs, expressions and animations it carries."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. Parts are merged, their textures packed into one atlas, and the skeleton left out."),
                io.String.Output("report", tooltip="The share of the surface painted, the parts it became and the time taken."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, model_3d, color="#8a5a2b", roughness=0.6, metal=0.0, where="everywhere", cover=0.3, soft=0.3, size=0.02, amount=1.0,
                mask=None, mapping="solid", repeat=1.0, onto="corners", detail=0, texture_size=2048, materials=6, parts="") -> io.NodeOutput:
        """Read the paint, find where it goes and lay it on.

        Raises:
            ValueError: No part matches, a colour cannot be read, or the parts cannot be painted the way chosen.
        """
        import time

        import torch

        from ...modules.mesh import displace, paint
        from ...modules.model3d import edit, inputs, made, merge, report, selection
        from ...modules.procedural.core import COLOR

        began = time.perf_counter()
        for value, choices in ((where, WHERE), (mapping, MAPPINGS), (onto, ONTO)):
            if value not in choices:
                raise ValueError(f"`{str(value)[:40]}` is not one of {', '.join(choices)}")
        model = inputs.to_model(model_3d)
        before = report.figures(model)
        chosen = [index for index in selection.selected(model, parts) if model.parts[index].triangle_count]
        if not chosen:
            raise ValueError(f"no part with triangles matches '{str(parts)[:80]}'; the model's parts are {edit.part_names(model)}. "
                             "Leave parts empty to work on every part.")
        low = torch.stack([model.parts[index].bounds()[0] for index in chosen]).amin(0)
        high = torch.stack([model.parts[index].bounds()[1] for index in chosen]).amax(0)
        span = float((high - low).max())
        joints = model.skeleton.count if model.skeleton is not None else 0
        halt = made.working_run().halt
        if detail and onto == "corners":
            fine, _, _ = displace.displaced([model.parts[index] for index in chosen], joints, lambda places, *_: places.new_zeros(len(places)),
                                            span / int(detail), 30_000_000, 60.0, halt, True)
            for index, part in zip(chosen, fine):
                model.parts[index] = part
        pixel = float(repeat) / (int(texture_size) if onto == "texture" else max(int(detail), 256))

        def read(value, kind=None):
            """What answers a control at places on the surface."""
            if value is None or (isinstance(value, str) and not value.strip()) or (isinstance(value, (int, float)) and value < 0):
                return None
            found, aspect, tiled = displace.reader(value, pixel, kind)

            def at(places, normals, uvs):
                with torch.inference_mode():
                    held = displace.laid(found, mapping, places, normals, uvs, low.to(places), high.to(places), float(repeat), aspect, tiled)
                return held[:, :3].clone() if kind else held[:, 0].clone()

            return at

        coat = paint.Coat(where, float(size) * span, float(cover), float(soft), float(amount), read(mask), read(color, COLOR),
                          read(roughness), read(metal))
        held = [model.parts[index] for index in chosen]
        if onto == "texture":
            new, covered = paint.on_textures(held, coat, int(texture_size), halt)
            pieces = [(part, [number]) for number, part in enumerate(new)]
        else:
            pieces, covered = paint.on_corners(held, coat, int(materials), halt)
        # The new parts stand where the first part each was made from stood.
        parts_, source = [], []
        for index, part in enumerate(model.parts):
            if index not in chosen:
                parts_.append(part)
                source.append([index])
                continue
            for piece, members in pieces:
                if chosen[members[0]] == index:
                    parts_.append(piece)
                    source.append([chosen[number] for number in members])
        merge.reindex_parts(model, parts_, source)
        lines = [f"{piece.name}: {piece.triangle_count:,} triangles, roughness {piece.material.roughness:.2f}, metal {piece.material.metallic:.2f}"
                 for piece, _ in pieces[:40]] if onto == "corners" else []
        said = f"{covered:.0%} of the surface painted, {len(pieces)} part{'s' if len(pieces) != 1 else ''}"
        return made.answer(cls, model, "Mesh Paint", said, time.perf_counter() - began, lines, before=before,
                           counts={"painted": round(covered, 4)}, facts={"where": where, "onto": onto})
