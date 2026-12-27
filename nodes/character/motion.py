"""A motion clip made for one figure, given to another."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D


class CharacterMotion(io.ComfyNode):
    """Give a rigged figure somebody else's motion."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASCharacterMotion",
            display_name="Character Motion",
            search_aliases=["WASCharacterMotion", "Character Motion", "retarget", "mocap", "motion capture", "bvh", "mixamo", "animation",
                            "walk", "dance", "vrma", "apply animation"],
            category="WAS Suite/3D/Character",
            description=(
                "Move a rigged figure with a motion capture clip made for any other: BVH, FBX, GLB or VRMA. The two skeletons are "
                "matched bone by bone whatever their names, sizes and rest poses, and feet that slide are held to the ground."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="The figure to move, with a skeleton: from Character Rig, or a VRM, Tripo or Mixamo file. Things put on it with Mesh Attach go along."),
                io.MultiType.Input("motion", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="Where the motion comes from: 3D Model Load with a .bvh, .fbx, .glb or .vrma file that holds one."),
                io.String.Input("clip", default="", tooltip="Which motion in the file, by name or number, such as `walk` or `0`. Empty = the first."),
                io.Boolean.Input("plant_feet", default=True, tooltip="`true` = feet that slide where they should stand are held in place and set on the ground, the knees bending to reach; `false` = as the clip has it."),
                io.Boolean.Input("in_place", default=False, tooltip="`true` = it moves on the spot, as games and loops want it; `false` = it travels as the clip does."),
                io.Float.Input("speed", default=1.0, min=0.05, max=20.0, step=0.05, tooltip="How fast it plays: `1` = as made; `0.5` = half speed."),
                io.Boolean.Input("mirror", default=False, tooltip="`true` = left and right swapped, a second clip out of one; `false` = as made."),
                io.Float.Input("start", default=0.0, min=0.0, max=100000.0, step=0.01, tooltip="Seconds left off the beginning of the clip: `0`."),
                io.Float.Input("end", default=0.0, min=0.0, max=100000.0, step=0.01, tooltip="The second of the clip it stops at: `3.5`; `0` = its end."),
                io.Float.Input("loop", default=0.0, min=0.0, max=60.0, step=0.05, tooltip="Seconds over which its end is eased into its beginning, so it repeats without a jump: `0.3` for a walk; `0` = left alone."),
                io.Float.Input("fps", default=30.0, min=1.0, max=240.0, step=1.0, advanced=True, tooltip="Poses a second written to the figure: `30`; `60` for quick moves."),
                io.Combo.Input("still", options=["nothing", "right arm", "left arm", "both arms", "head"], default="nothing", tooltip="A limb that keeps the pose it stands in while the body moves: `right arm` = carries a cup or a lantern set with Character Pose; `nothing` = all of it moves."),
                io.Boolean.Input("level_head", default=True, tooltip="`true` = a lean the head keeps all the way through, as many captures have, is taken out and it looks ahead, its movement kept; `false` = as the clip has it."),
                io.String.Input("name", default="", advanced=True, tooltip="What the motion is called on the figure, such as `walk`. Empty = the name it had."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The figure with the motion added to those it had, for Three Load Model, Character Pose and 3D Model Save as glb."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. Parts are merged, their textures packed into one atlas, and the skeleton left out."),
                io.Float.Output("seconds", tooltip="How long the motion runs, for the frame count of a render."),
                io.String.Output("report", tooltip="The clip, its length, the bones matched and the times a foot was planted."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model_3d, motion, clip="", plant_feet=True, in_place=False, speed=1.0, mirror=False, start=0.0, end=0.0, loop=0.0,
                fps=30.0, still="nothing", level_head=True, name="") -> io.NodeOutput:
        """Read the clip, turn the figure's bones as it does and write that as a clip of its own.

        Raises:
            ValueError: Either has no figure's skeleton, the file holds no motion, or nothing is left of the clip.
        """
        import time

        from ...modules.character import motion as moving
        from ...modules.model3d import inputs, made, report
        from ...modules.model3d.merge import bake_rest

        began = time.perf_counter()
        model, source = inputs.to_model(model_3d), inputs.to_model(motion)
        if still not in moving.STILL_LIMBS:
            raise ValueError(f"`{str(still)[:40]}` is not one of {', '.join(moving.STILL_LIMBS)}")
        before = report.figures(model)
        # The pose it stands in is its rest from here on.
        bake_rest(model)
        chosen = moving.clip(source, clip)
        moves = moving.retarget(source, chosen, model, float(fps), float(start), float(end), float(speed), bool(mirror), made.working_run().halt, still)
        if level_head and still != "head":
            moving.levelled(model, moves)
        stood = moving.steadied(model, moves) if plant_feet else 0
        if in_place:
            moving.in_place(moves)
        if loop > 0:
            moving.looped(moves, round(float(loop) * float(fps)))
        called = str(name or "").strip()[:80] or chosen.name or "motion"
        taken = {each.name for each in model.animations}
        number, label = 2, called
        while label in taken:
            label, number = f"{called} {number}", number + 1
        # The newest comes first, which is the one a viewer plays.
        model.animations.insert(0, moving.animated(model, moves, label))
        seconds = (len(moves.turns) - 1) / float(fps)
        said = f"{label}, {seconds:.2f} s, {moves.shared} bones matched" + (f", feet planted {stood} times" if plant_feet else "")
        answer = made.answer(cls, model, "Character Motion", said, time.perf_counter() - began, before=before,
                             counts={"bones matched": moves.shared, "steps": stood}, facts={"clip": label})
        model_, mesh, text = answer.result
        return io.NodeOutput(model_, mesh, seconds, text)
