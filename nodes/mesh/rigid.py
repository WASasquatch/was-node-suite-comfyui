"""Solid things that fall, hit, stack and break apart."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D

#: What comes out, in the order the menu lists them.
RESULTS = ("settled", "moving")

#: Where the ground is, in the order the menu lists them.
FLOORS = ("under everything", "at floor_height", "none")

#: Most bodies at once.
MOST = 4000


class MeshRigidBodies(io.ComfyNode):
    """Let parts of a model fall as solid things."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshRigidBodies",
            display_name="Mesh Rigid Bodies",
            search_aliases=["WASMeshRigidBodies", "Mesh Rigid Bodies", "physics", "rigid body", "gravity", "fall", "drop", "pour", "pile", "stack", "domino",
                            "collide", "collision", "explode", "fall apart", "crumble"],
            category="WAS Suite/3D/Build",
            description=(
                "Let parts, pieces or copies fall, hit each other, stack and come to rest by their true shapes, hollows included. "
                "What was broken with Mesh Shatter can hold together until a hit is hard enough. The answer is a settled heap or an animation."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="What falls. Every part is one body, as is every piece from Mesh Shatter and every copy from Mesh Scatter or Mesh Array."),
                io.MultiType.Input("over", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], optional=True, tooltip="What it falls on that does not fall itself: a table, a bowl, stairs, or a character that moves. It is not part of what comes out."),
                io.Combo.Input("result", options=list(RESULTS), default="settled", tooltip="`settled` = where everything comes to rest, a heap or a full bowl; `moving` = an animation of the fall."),
                io.Float.Input("seconds", default=4.0, min=0.05, max=600.0, step=0.1, tooltip="How long it goes on: `4`; with `settled` the most it is given to come to rest, such as `10`."),
                io.Float.Input("strength", default=0.0, min=0.0, max=1000.0, step=0.1, tooltip="How hard a hit breaks what touches at the start, in metres a second: `0` = nothing holds together; `1` = an egg; `3` = a pot; `10` = stone."),
                io.Float.Input("lift", default=0.0, min=0.0, max=1000.0, step=0.01, tooltip="Metres it is raised before it is let go: `0` = from where it stands; `1` = dropped from a table."),
                io.Float.Input("push", default=0.0, min=-1000.0, max=1000.0, step=0.1, tooltip="Metres a second everything starts with: `0` = let go; `2` = tipped; `8` = thrown."),
                io.Float.Input("push_angle", default=0.0, min=-360.0, max=360.0, step=1.0, tooltip="Where `push` sends it: `0` = towards the viewer; `90` = to the model's left; `180` = away."),
                io.Float.Input("push_up", default=0.0, min=-1000.0, max=1000.0, step=0.1, tooltip="Metres a second upwards it starts with: `0`; `3` = tossed into the air."),
                io.Float.Input("burst", default=0.0, min=-1000.0, max=1000.0, step=0.1, tooltip="Metres a second everything flies from the middle: `0`; `1` = falls apart; `6` = an explosion."),
                io.Float.Input("spin", default=0.0, min=0.0, max=100.0, step=0.1, tooltip="Turns a second, each about an axis of its own: `0`; `0.5` = tumbling."),
                io.Float.Input("friction", default=0.6, min=0.0, max=5.0, step=0.01, tooltip="How things grip: `0.05` = ice; `0.3` = polished; `0.6` = stone and wood; `1` = rubber."),
                io.Float.Input("bounce", default=0.15, min=0.0, max=1.0, step=0.01, tooltip="How much of a hit comes back: `0` = clay; `0.15` = stone; `0.8` = a rubber ball."),
                io.Combo.Input("floor", options=list(FLOORS), default="under everything", tooltip="Where the ground is: `under everything` = at the lowest point of what is wired, before `lift`; `at floor_height`; `none` = it falls past anything else."),
                io.String.Input("parts", default="", tooltip="Which parts fall: comma-separated names or labels, wildcards allowed, such as `urn*`. The others stay, or go on with their own motion, and are fallen on. Empty = every part."),
                io.Float.Input("floor_height", default=0.0, min=-10000.0, max=10000.0, step=0.01, advanced=True, tooltip="Where the ground is with `at floor_height`, in metres up: `0`."),
                io.Float.Input("gravity", default=9.81, min=-100.0, max=100.0, step=0.01, advanced=True, tooltip="Metres a second squared: `9.81` = Earth; `1.6` = the Moon; `0` = adrift."),
                io.Float.Input("damping", default=0.05, min=0.0, max=1.0, step=0.01, advanced=True, tooltip="How quickly rolling and spinning die away: `0` = never; `0.05`; `0.5` = in mud."),
                io.Boolean.Input("loose_pieces", default=False, advanced=True, tooltip="`true` = pieces of one part that do not touch are bodies of their own, such as the letters of a word; `false` = a part is one body."),
                io.Float.Input("fps", default=30.0, min=1.0, max=120.0, step=1.0, advanced=True, tooltip="Places a second kept in the motion: `30`; `60` for quick hits."),
                io.String.Input("clip", default="", advanced=True, tooltip="Which motion of what is fallen on plays meanwhile, by name or number, such as `walk` or `0`. Empty = the first."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=io.ControlAfterGenerate.fixed, advanced=True, tooltip="Which axes `spin` turns things about: `0`, `1` and so on."),
                io.Float.Input("wait", default=0.0, min=0.0, max=600.0, step=0.1, advanced=True, tooltip="Seconds everything stands as it is before it is let go: `0`; `2` = a pause to look at it first. Part of `seconds`."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The whole model, settled or with its motion, one bone for each body. Save the motion as GLB with 3D Model Save, or render it with Three Load Model."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. Parts are merged, their textures packed into one atlas, and the skeleton left out."),
                io.Float.Output("seconds", tooltip="How long the motion runs, for the frame count of a render. `0` where it is settled."),
                io.String.Output("report", tooltip="How many bodies there were, whether all came to rest, and the time taken."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model_3d, over=None, result="settled", seconds=4.0, strength=0.0, lift=0.0, push=0.0, push_angle=0.0, push_up=0.0, burst=0.0,
                spin=0.0, friction=0.6, bounce=0.15, floor="under everything", parts="", floor_height=0.0, gravity=9.81, damping=0.05,
                loose_pieces=False, fps=30.0, clip="", seed=0, wait=0.0) -> io.NodeOutput:
        """Take every body's shape, let them all fall and write down where they went.

        Raises:
            ValueError: No part matches, or there are too many bodies.
        """
        import math
        import time

        import numpy as np
        import torch

        from comfy.utils import ProgressBar

        from ...modules.character import motion
        from ...modules.mesh import device
        from ...modules.model3d import edit, inputs, made, report, selection
        from ...modules.model3d.merge import bake_rest
        from ...modules.physics import bodies, falling, rigid

        began = time.perf_counter()
        for value, choices in ((result, RESULTS), (floor, FLOORS)):
            if value not in choices:
                raise ValueError(f"`{str(value)[:40]}` is not one of {', '.join(choices)}")
        model = inputs.to_model(model_3d, copies=True)
        before = report.figures(model)
        chosen = [index for index in selection.selected(model, parts) if model.parts[index].triangle_count]
        if not chosen:
            raise ValueError(f"no part with triangles matches '{str(parts)[:80]}'; the model's parts are {edit.part_names(model)}. "
                             "Leave parts empty to let every part fall.")
        bake_rest(model)
        halt, where = made.working_run().halt, device.compute_device()
        where = where if where.type == "cuda" else torch.device("cpu")
        falls = falling.gathered(model, chosen, bool(loose_pieces))
        if falls.count > MOST:
            raise ValueError(f"these are {falls.count:,} bodies, over the {MOST:,} allowed. Scatter fewer, or name the ones that fall in `parts`")
        others = [index for index, part in enumerate(model.parts) if index not in chosen and part.triangle_count]
        lies_on = None if over is None else inputs.to_model(over)
        moving, rate, looks = result == "moving", float(fps), max(1, math.ceil(rigid.LOOKS / float(fps) - 1e-6))
        frames = max(1, round(float(seconds) * rate))
        clock = torch.arange(frames * looks + 1, dtype=torch.float64) / (rate * looks)
        own = _clip(model, clip, motion) if moving else None
        body = bodies.Bodies(model, others, own, clock if own is not None else clock[:1], where)
        still = None
        if lies_on is not None:
            theirs = _clip(lies_on, clip, motion) if moving else None
            still = bodies.Bodies(lies_on, [index for index, part in enumerate(lies_on.parts) if part.triangle_count], theirs, clock if theirs is not None else clock[:1], where)
        below = bodies.Together([body] if still is None else [body, still])

        shapes = rigid.Shapes(falls.solids, where, halt)
        shape, places, turns, sizes = falls.standing(shapes)
        ground = None
        if floor == "at floor_height":
            ground = float(floor_height)
        elif floor == "under everything":
            ground = falls.lowest()
            if len(below.faces):
                ground = min(ground, float(below.at(0)[:, 1].amin()))
        first = places.numpy().copy(), turns.numpy().copy()
        places[:, 1] += float(lift)
        settings = rigid.Settings(gravity=float(gravity), friction=float(friction), bounce=float(bounce), damping=float(damping), strength=float(strength), floor=ground)
        world = rigid.World(shapes, shape, places, turns, sizes, settings,
                            (lambda at: (below.at(round(at * rate * looks)), below.faces)) if len(below.faces) else None)
        starts = np.zeros((falls.count, 6))
        turned = math.radians(float(push_angle))
        starts[:, :3] = (math.sin(turned) * float(push), float(push_up), math.cos(turned) * float(push))
        if burst:
            middle = np.average(world.body_places, axis=0, weights=world.masses)
            away = world.body_places - middle
            starts[:, :3] += away / np.maximum(np.sqrt((away ** 2).sum(-1)).max(), 1e-9) * float(burst)
        if spin > 0:
            axes = np.random.default_rng(int(seed)).normal(size=(falls.count, 3))
            starts[:, 3:] = axes / np.sqrt((axes ** 2).sum(-1, keepdims=True)) * float(spin) * math.tau
        together = len(world.at)
        world.start(starts)

        bar = ProgressBar(frames)
        track = [(world.body_places.copy(), world.body_turns.copy())]
        still_for = min(frames, round(float(wait) * rate)) if moving else 0
        track += track * still_for
        world.waited(still_for / rate)
        for frame in range(still_for, frames):
            world.moved(1 / rate, halt)
            bar.update_absolute(frame + 1, frames)
            if moving:
                track.append((world.body_places.copy(), world.body_turns.copy()))
            elif world.resting:
                break
        track = track if moving else [(world.body_places, world.body_turns)]
        if not all(np.isfinite(each).all() for pair in track for each in pair):
            raise ValueError("the bodies flew apart. Start them farther from each other, or lower `push`, `burst` or `spin`")
        if moving:
            falls.animated(model, first, track, rate, own, others)
        else:
            falls.settled(model, first, track[0])
        took = frames / rate if moving else 0.0
        said = f"{falls.count:,} bodies, " + (f"{took:.2f} s of motion" if moving else f"settled in {world.clock:.1f} s")
        left = int((~world.asleep[:-1]).sum())
        lines = [f"{left:,} of {len(world.at):,} had not come to rest" if left else "all came to rest"]
        if strength > 0:
            lines.append(f"held together as {together:,} at the start, {len(world.at):,} at the end")
        lines += falls.notes(shapes)
        answer = made.answer(cls, model, "Mesh Rigid Bodies", said, time.perf_counter() - began, lines, before=before, counts={"bodies": falls.count, "still moving": left})
        model_, mesh, text = answer.result
        return io.NodeOutput(model_, mesh, took, text)


def _clip(model, name: str, motion):
    """The motion a model plays meanwhile, or ``None`` where it has none."""
    if not any(each.channels for each in model.animations):
        return None
    return motion.clip(model, name)
