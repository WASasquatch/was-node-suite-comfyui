"""A named place on a model for something to be stood on."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D

#: The sides a model is looked at from, in the order the menu lists them.
SIDES = ("front", "back", "left", "right", "top", "bottom")


class MeshAnchor(io.ComfyNode):
    """Name a place on a model's surface or bones."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshAnchor",
            display_name="Mesh Anchor",
            search_aliases=["WASMeshAnchor", "Mesh Anchor", "attachment point", "socket", "mount point", "bone socket", "marker", "locator", "empty"],
            category="WAS Suite/3D/Build",
            description=(
                "Name a place on a model where something else belongs: a pauldron on a shoulder, a crest on a helmet, a sword in a "
                "hand. Click the picture to choose it. On a rigged model it follows the bone under it."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="The model something will be stood on."),
                io.String.Input("name", default="anchor", tooltip="What the place is called, for Mesh Attach to find: `left shoulder`, `crest`. The same name again moves it."),
                io.Combo.Input("side", options=list(SIDES), default="front", tooltip="The side it is looked at from in the picture, and faces: `front`, `back`, the model's own `left` and `right`, `top`, `bottom`."),
                io.Float.Input("across", default=0.5, min=0.0, max=1.0, step=0.001, tooltip="How far across the picture it is: `0` = the left edge of the model; `0.5` = the middle; `1` = the right edge. A click on the picture sets it."),
                io.Float.Input("up", default=0.5, min=0.0, max=1.0, step=0.001, tooltip="How far up the picture it is: `0` = the bottom of the model; `1` = the top. A click on the picture sets it."),
                io.String.Input("bone", default="", tooltip="A bone to hold it to, in place of the picture: `leftUpperArm`, `head`, or part of a joint's own name. The place is on the skin beside the bone, on the chosen `side`. Empty = the clicked place."),
                io.Float.Input("along", default=0.5, min=0.0, max=1.0, step=0.01, tooltip="How far down the `bone` it is: `0` = the joint it turns on; `0.5` = half way; `1` = the next joint."),
                io.Float.Input("lift", default=0.0, min=-1000.0, max=1000.0, step=0.001, tooltip="Metres it stands off the surface: `0.02` = room for a strap; below `0` = sunk in."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The whole model: parts with their materials, and the skeleton, skin, springs, expressions and animations it carries."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. Parts are merged, their textures packed into one atlas, and the skeleton left out."),
                io.Image.Output("picture", tooltip="The model from the chosen side with the place marked."),
                io.String.Output("report", tooltip="Where the place is, the bone it follows and every anchor the model holds."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model_3d, name="anchor", side="front", across=0.5, up=0.5, bone="", along=0.5, lift=0.0) -> io.NodeOutput:
        """Find the place, name it and draw it.

        Raises:
            ValueError: Nothing lies under the place, the bone is not known, or no name is given.
        """
        import time

        import torch

        from ...modules.interface import preview
        from ...modules.mesh import glance
        from ...modules.model3d import anchors, inputs, report

        began = time.perf_counter()
        name = str(name or "").strip()[:80]
        if not name:
            raise ValueError("the anchor has no name. Type one, such as `left shoulder`")
        if side not in SIDES:
            raise ValueError(f"`{str(side)[:40]}` is not one of {', '.join(SIDES)}")
        model = inputs.to_model(model_3d)
        if not model.triangle_count:
            raise ValueError("the model has no triangles to stand anything on")
        way = torch.tensor(glance.SIDES[side][0], dtype=torch.float64)
        if str(bone or "").strip():
            joint, place, _ = anchors.on_bone(model, str(bone).strip(), float(along))
            found = glance.from_inside(model, place, way)
            place, out = (found[0].double(), found[1].double()) if found is not None else (place, way)
        else:
            found = glance.ray(model, side, float(across), float(up))
            if found is None:
                raise ValueError(f"there is nothing at {across:.2f} across and {up:.2f} up from the {side}. Click on the model in the picture")
            place, out, index, face, weights = found
            place, out, joint = place.double(), out.double(), -1
            part = model.parts[index]
            if model.skeleton is not None and part.joints is not None and part.weights is not None:
                # The bone that holds most of the triangle under it.
                corner = part.faces[face - sum(each.triangle_count for each in model.parts[:index])]
                total = torch.zeros(model.skeleton.count)
                total.index_add_(0, part.joints[corner].reshape(-1), (part.weights[corner] * weights[:, None].float()).reshape(-1))
                joint = int(total.argmax())
        frame = anchors.facing(place + out * float(lift), out)
        anchors.add(model, name, joint, frame)
        picture = glance.glance(model, side, 640, [frame[:3, 3]])
        spot = ", ".join(f"{each:.3f}" for each in frame[:3, 3].tolist())
        follows = model.skeleton.names[joint] if joint >= 0 else "the model"
        said = f"{name} at {spot} m, following {follows}"
        held = anchors.names(model)
        report.publish(model, said, counts={"anchors": len(held), "seconds": round(time.perf_counter() - began, 2)},
                       facts={"follows": follows, "anchors": ", ".join(held)[:400]})
        preview.publish_output(picture)
        hidden = cls.hidden
        wanted = inputs.mesh_wanted(getattr(hidden, "prompt", None), getattr(hidden, "unique_id", None))
        return io.NodeOutput(*inputs.node_output(model, mesh=wanted), picture, f"Mesh Anchor: {said}\n  anchors: {', '.join(held)}")
