"""One model stood on another, following its pose."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D

#: What of the thing stands on the anchor.
STANDS = ("base", "centre", "as is")

#: How the thing is turned there, in the order the menu lists them.
WAYS = ("standing on it", "facing out", "as made")


class MeshAttach(io.ComfyNode):
    """Stand a model on another's anchor or bone."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshAttach",
            display_name="Mesh Attach",
            search_aliases=["WASMeshAttach", "Mesh Attach", "mount", "parent", "equip", "armor", "accessory", "put on", "bone attach", "socket", "assemble"],
            category="WAS Suite/3D/Build",
            description=(
                "Stand one model on another at a named anchor or bone: armour, hats, swords, handles. On a rigged character it follows "
                "that bone through every pose and animation."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="The model it is put on, from Mesh Anchor, or a rigged character."),
                io.MultiType.Input("thing", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="What is put on it, made upright and facing the front, as the pack's own shapes are."),
                io.String.Input("anchor", default="anchor", tooltip="The name given in Mesh Anchor; `right grip` or `left grip` = inside a hand's closed fingers, upright past the thumb; or a bone such as `head`, facing down the bone."),
                io.Combo.Input("stand", options=list(STANDS), default="base", tooltip="What of the thing meets the anchor: `base` = the middle of its underside; `centre` = its middle; `as is` = the origin it was made around, such as a sword's grip."),
                io.Combo.Input("way", options=list(WAYS), default="standing on it",
                               tooltip="`standing on it` = its top points away from the surface, as a horn or a hat; `facing out` = its front does and its top stays up, as a badge or a mask; `as made` = not turned at all."),
                io.Float.Input("size", default=1.0, min=0.0001, max=10000.0, step=0.01, tooltip="How large it is against how it was made: `1` = unchanged; `0.5` = half."),
                io.Float.Input("turn", default=0.0, min=-360.0, max=360.0, step=1.0, tooltip="Degrees it is turned about its own upright first: `90` = a quarter round."),
                io.Float.Input("tip", default=0.0, min=-360.0, max=360.0, step=1.0, tooltip="Degrees its top tips forward, after the turn: `20` leans it over; `90` lays it flat."),
                io.Float.Input("roll", default=0.0, min=-360.0, max=360.0, step=1.0, tooltip="Degrees it leans sideways, after the tip: `-15` = back a little."),
                io.Float.Input("lift", default=0.0, min=-1000.0, max=1000.0, step=0.001, tooltip="Metres it stands off the anchor: `0.01` = a gap for cloth; below `0` = sunk in."),
                io.Float.Input("shift_x", default=0.0, min=-1000.0, max=1000.0, step=0.001, tooltip="Metres it slides sideways over the surface: `0.02`."),
                io.Float.Input("shift_z", default=0.0, min=-1000.0, max=1000.0, step=0.001, tooltip="Metres it slides up the surface, or forwards on a level one: `0.02`."),
                io.Boolean.Input("follow", default=True, tooltip="`true` = on a rigged model it moves with the anchor's bone; `false` = it stays where it is put."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The whole model: parts with their materials, and the skeleton, skin, springs, expressions and animations it carries."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. Parts are merged, their textures packed into one atlas, and the skeleton left out."),
                io.String.Output("report", tooltip="Where it stands, the bone it follows and the parts added."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model_3d, thing, anchor="anchor", stand="base", way="standing on it", size=1.0, turn=0.0, tip=0.0, roll=0.0, lift=0.0, shift_x=0.0,
                shift_z=0.0, follow=True) -> io.NodeOutput:
        """Move the thing to the anchor, bind it to the bone there and add it.

        Raises:
            ValueError: The model has no such anchor or bone.
        """
        import time

        import torch

        from ...modules.mesh import scatter
        from ...modules.model3d import anchors, edit, inputs, made, merge, orient, report

        began = time.perf_counter()
        for value, choices in ((stand, STANDS), (way, WAYS)):
            if value not in choices:
                raise ValueError(f"`{str(value)[:40]}` is not one of {', '.join(choices)}")
        model, held = inputs.to_model(model_3d), inputs.to_model(thing)
        before = report.figures(model)
        joint, frame = anchors.find(model, anchor)
        # A rigged thing keeps its shape and loses its bones, which would fight the one it is put on.
        held.skeleton, held.springs, held.animations, held.expressions = None, None, [], {}
        for part in held.parts:
            part.joints = part.weights = None
        low, high = held.bounds()
        away = {"base": torch.tensor((float(low[0] + high[0]) / 2, float(low[1]), float(low[2] + high[2]) / 2)), "centre": (low + high) / 2}.get(stand)
        place = torch.eye(4, dtype=torch.float64)
        base = {"standing on it": torch.eye(3, dtype=torch.float64), "as made": frame[:3, :3].T,
                "facing out": torch.tensor(((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)), dtype=torch.float64)}[way]
        # Turned as it was made first, then set the way it goes there.
        place[:3, :3] = frame[:3, :3] @ base @ scatter.turns(0.0, 0.0, float(roll)) @ scatter.turns(float(tip)) @ scatter.turns(0.0, float(turn))
        place[:3, 3] = frame[:3, 3] + frame[:3, :3] @ torch.tensor((shift_x, lift, shift_z), dtype=torch.float64)
        if away is not None:
            orient.transform(held, orient.similarity(translation=tuple((-away).tolist())))
        orient.transform(held, orient.similarity(place[:3, :3], float(size), tuple(place[:3, 3].tolist())))
        first = len(model.parts)
        added = edit.part_names(held, 8)
        merge.add_model(model, held)
        follows = "the model"
        if follow and joint >= 0 and model.skeleton is not None:
            follows = model.skeleton.names[joint]
            for part in model.parts[first:]:
                part.joints = torch.full((part.vertex_count, 4), 0, dtype=torch.int64)
                part.joints[:, 0] = joint
                part.weights = torch.zeros(part.vertex_count, 4)
                part.weights[:, 0] = 1
        spot = ", ".join(f"{each:.3f}" for each in place[:3, 3].tolist())
        said = f"{added} at {spot} m, following {follows}"
        return made.answer(cls, model, "Mesh Attach", said, time.perf_counter() - began, before=before, facts={"anchor": str(anchor)[:80], "follows": follows})
