"""A figure's joints turned by hand, its feet kept where they stand."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D

#: Letters the turns written by the panel may run to.
MOST_TEXT = 40_000


class CharacterPose(io.ComfyNode):
    """Pose a rigged figure."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASCharacterPose",
            display_name="Character Pose",
            search_aliases=["WASCharacterPose", "Character Pose", "pose rig", "bend joints", "ik", "inverse kinematics", "stick figure",
                            "mannequin", "stance", "freeze animation", "openpose 3d"],
            category="WAS Suite/3D/Character",
            description=(
                "Pose a rigged figure by dragging a stick figure on the node, from the front or the side. The feet stay planted and "
                "the knees bend as the hips move. Things put on with Mesh Attach go along."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="A rigged figure, from Character Rig or a VRM, Tripo or Mixamo file."),
                io.String.Input("turns", default="", multiline=True, tooltip="How each bone is turned, written by the panel as `leftUpperArm: 0, 0, -60`: degrees about the figure's left, up and front, on top of its parent bone's. Empty = the pose it came in."),
                io.Float.Input("hips_x", default=0.0, min=-10.0, max=10.0, step=0.01, tooltip="Metres the hips move to the figure's left: `0.05` = weight on one leg."),
                io.Float.Input("hips_y", default=0.0, min=-10.0, max=10.0, step=0.01, tooltip="Metres the hips move up: `-0.2` = a crouch, the knees bending; `0` = as it stands."),
                io.Float.Input("hips_z", default=0.0, min=-10.0, max=10.0, step=0.01, tooltip="Metres the hips move forward: `-0.1` = sitting back."),
                io.Boolean.Input("plant_feet", default=True, tooltip="`true` = the feet stay where they stand and the legs bend to reach; a leg turned by hand is left alone. `false` = the whole figure moves with the hips."),
                io.Boolean.Input("mirror", default=False, tooltip="`true` = left and right swapped in the turns; `false` = as written."),
                io.Float.Input("clip_time", default=-1.0, min=-1.0, max=100000.0, step=0.01, tooltip="Seconds into the figure's own motion the pose starts from, such as `0.4`, to stop a walk mid stride. `-1` = its rest pose."),
                io.String.Input("clip", default="", advanced=True, tooltip="Which of its motions `clip_time` reads, by name or number, such as `walk` or `0`. Empty = the first."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The figure standing in the pose, still rigged. Motion it held is left out, as it belonged to the old pose."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. Parts are merged, their textures packed into one atlas, and the skeleton left out."),
                io.String.Output("report", tooltip="The bones turned and the time taken."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model_3d, turns="", hips_x=0.0, hips_y=0.0, hips_z=0.0, plant_feet=True, mirror=False, clip_time=-1.0, clip="") -> io.NodeOutput:
        """Turn the bones, plant the feet and bake the figure as it stands.

        Raises:
            ValueError: The model has no figure's skeleton, or the turns cannot be read.
        """
        import time

        import torch

        from ...modules.character import motion, stick
        from ...modules.model3d import inputs, made, report

        began = time.perf_counter()
        model = inputs.to_model(model_3d)
        if model.skeleton is None or not model.skeleton.count:
            raise ValueError("the model has no skeleton to pose. Run it through Character Rig first")
        before = report.figures(model)
        pose = stick.parsed(turns, MOST_TEXT)
        if mirror:
            pose = motion.mirrored(pose)
        base = None
        if clip_time >= 0:
            base = motion.frames_at(model.skeleton, motion.clip(model, clip), torch.tensor([float(clip_time)]))
        held = motion.figure(model.skeleton)
        # The panel draws the figure as it came, with nothing turned yet.
        drawn = stick.joints(model, held, base)
        turned, root = motion.posed(model, pose, (hips_x, hips_y, hips_z), bool(plant_feet), base)
        motion.baked(model, turned, root)
        model.animations = []
        known = [bone for bone in pose if bone in held]
        missed = [bone for bone in pose if bone not in held]
        lines = ["turned: " + (", ".join(known) or "nothing")]
        if missed:
            lines.append("the skeleton has no " + ", ".join(missed[:20]))
        return made.answer(cls, model, "Character Pose", f"{len(known)} bone{'s' if len(known) != 1 else ''} turned",
                           time.perf_counter() - began, lines, before=before, bodies=[drawn])
