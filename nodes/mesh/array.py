"""Copies of a model in a ring, a row, a grid or along a line."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D, SHAPES

#: Ways copies are set out, in the order the menu lists them.
LAYOUTS = ("ring", "row", "grid", "along a path")

#: Which way the middle of a ring runs.
AXES = ("upright", "towards the viewer", "sideways")

#: Where a copy stands on its place.
STANDS = ("base", "centre", "as is")

#: Copies one node may set out.
MOST = 100_000


class MeshArray(io.ComfyNode):
    """Set out copies of a model in order."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshArray",
            display_name="Mesh Array",
            search_aliases=["WASMeshArray", "Mesh Array", "duplicate", "copies", "repeat model", "radial array", "ring of", "rivets", "fence",
                            "teeth", "columns", "stairs", "chain", "instances"],
            category="WAS Suite/3D/Build",
            description=(
                "Set out copies of a model in a ring, a row, a grid or along a drawn line: rivets, teeth, columns, fences, stairs. "
                "Wire a surface and every copy sits down on it, facing out."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="The model that is copied, such as one rivet."),
                io.Combo.Input("layout", options=list(LAYOUTS), default="ring", tooltip="`ring` = round a middle, facing out; `row` = one step after another; `grid` = rows, columns and layers; `along a path` = evenly down a drawn line."),
                io.Int.Input("count", default=12, min=1, max=MOST, step=1, tooltip="Copies in a ring, a row or along a path: `12` = the hours of a clock. A grid takes its own numbers."),
                io.Float.Input("radius", default=0.5, min=0.0, max=10000.0, step=0.01, tooltip="How far the copies of a ring stand from its middle, in metres: `0.5` = a ring one metre across."),
                io.Float.Input("sweep", default=360.0, min=-3600.0, max=3600.0, step=1.0, tooltip="Degrees the ring goes round: `360` = all the way; `180` = half; `720` with a `rise` = a spiral stair of two turns."),
                io.Combo.Input("axis", options=list(AXES), default="upright", tooltip="How the ring stands: `upright` = flat on the ground; `towards the viewer` = like a clock face; `sideways` = like a wheel."),
                io.Float.Input("rise", default=0.0, min=-10000.0, max=10000.0, step=0.01, tooltip="Metres the ring climbs along its axis from its first copy to its last: `0` = level; `3` = a stair to the next floor."),
                io.Float.Input("step_x", default=0.5, min=-10000.0, max=10000.0, step=0.01, tooltip="Metres from one copy to the next across, in a row or a grid: `0.5`."),
                io.Float.Input("step_y", default=0.0, min=-10000.0, max=10000.0, step=0.01, tooltip="Metres from one copy to the next upwards, in a row or a grid: `0.2` = steps."),
                io.Float.Input("step_z", default=0.0, min=-10000.0, max=10000.0, step=0.01, tooltip="Metres from one copy to the next towards the viewer, in a row or a grid: `0.5`."),
                io.Int.Input("across", default=4, min=1, max=10000, step=1, tooltip="Copies across in a grid, `step_x` apart: `4`."),
                io.Int.Input("up", default=1, min=1, max=10000, step=1, tooltip="Layers in a grid, `step_y` apart: `1` = flat."),
                io.Int.Input("deep", default=4, min=1, max=10000, step=1, tooltip="Rows towards the viewer in a grid, `step_z` apart: `4`."),
                io.Float.Input("turn", default=0.0, min=-3600.0, max=3600.0, step=1.0, tooltip="Degrees each copy is turned about its own upright: `90` = side on."),
                io.Float.Input("turn_step", default=0.0, min=-3600.0, max=3600.0, step=1.0, tooltip="Degrees each copy is turned further than the one before: `15` = a twisting row."),
                io.Float.Input("end_size", default=1.0, min=0.0, max=1000.0, step=0.01, tooltip="How large the last copy is against the first, those between in step: `1` = all alike; `0.3` = a tail of spikes."),
                SHAPES.Input("path", optional=True, tooltip="The line `along a path` follows, such as Procedural Path. Its canvas stands upright, one metre tall, about the middle."),
                io.MultiType.Input("onto", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], optional=True, tooltip="A model every copy sits down on: each moves to the nearest place on it and faces out. Rivets round a curved plate need this. It is not part of what comes out."),
                io.Combo.Input("stand", options=list(STANDS), default="base", tooltip="What of a copy stands on its place: `base` = the middle of its underside; `centre` = its middle; `as is` = the origin it was made around."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The whole model: parts with their materials, and the skeleton, skin, springs, expressions and animations it carries."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. Parts are merged, their textures packed into one atlas, and the skeleton left out."),
                io.String.Output("report", tooltip="Copies, triangles and the time taken."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, model_3d, layout="ring", count=12, radius=0.5, sweep=360.0, axis="upright", rise=0.0, step_x=0.5, step_y=0.0,
                step_z=0.0, across=4, up=1, deep=4, turn=0.0, turn_step=0.0, end_size=1.0, path=None, onto=None, stand="base") -> io.NodeOutput:
        """Work out where the copies stand.

        Raises:
            ValueError: There are too many copies, or `along a path` has no path.
        """
        import time

        import torch

        from ...modules.mesh import scatter
        from ...modules.model3d import inputs, made, report

        began = time.perf_counter()
        for value, choices in ((layout, LAYOUTS), (axis, AXES), (stand, STANDS)):
            if value not in choices:
                raise ValueError(f"`{str(value)[:40]}` is not one of {', '.join(choices)}")
        model = inputs.to_model(model_3d)
        before = report.figures(model)
        many = int(across) * int(up) * int(deep) if layout == "grid" else int(count)
        if many > MOST:
            raise ValueError(f"{many:,} copies are over the {MOST:,} one node sets out. Lower the counts, or use Mesh Scatter")
        number = torch.arange(many, dtype=torch.float64)
        share = number / max(1, many - 1)
        spin = float(turn) + number * float(turn_step)
        out = torch.tensor((0.0, 1.0, 0.0), dtype=torch.float64).expand(many, 3)
        lead = None
        if layout == "ring":
            whole = abs(float(sweep)) % 360 < 1e-6 and not rise
            angle = torch.deg2rad(float(sweep) * number / (many if whole else max(1, many - 1)))
            places = torch.stack((angle.sin() * radius, float(rise) * share, angle.cos() * radius), -1)
            spin = spin + torch.rad2deg(angle)
        elif layout == "row":
            places = number[:, None] * torch.tensor((step_x, step_y, step_z), dtype=torch.float64)
        elif layout == "grid":
            grid = torch.cartesian_prod(*(torch.arange(int(each), dtype=torch.float64) for each in (up, deep, across))).reshape(-1, 3)
            spare = torch.tensor(((up - 1) * 0.0, (deep - 1) / 2, (across - 1) / 2), dtype=torch.float64)
            places = (grid - spare)[:, [2, 0, 1]] * torch.tensor((step_x, step_y, step_z), dtype=torch.float64)
        else:
            if path is None:
                raise ValueError("`along a path` has no path. Wire Procedural Path into `path`")
            from ...modules.procedural import outlines

            with torch.inference_mode():
                line, closed = outlines.curves(path, 1024, 4.0, made.working_run())[0]
            line = torch.cat((line, line.new_zeros(len(line), 1)), -1).clone()
            places, lead = scatter.path_places(line, closed, many)
        size = 1 + (float(end_size) - 1) * share
        matrices = scatter.frames(places, out, spin, size).double()
        if lead is not None:
            # The copy's own x axis runs along the line, its y axis as near to the viewer's up as that leaves.
            side = torch.tensor((0.0, 0.0, 1.0), dtype=torch.float64).expand(many, 3)
            basis = torch.stack((lead, torch.linalg.cross(side, lead), side), -1)
            matrices[:, :3, :3] = basis @ matrices[:, :3, :3]
        turned = matrices[:, :3, :3].clone()
        if layout == "ring" and axis != "upright":
            tip = scatter.turns(90.0) if axis == "towards the viewer" else scatter.turns(0.0, 0.0, 90.0)
            matrices[:, :3] = tip @ matrices[:, :3]
        if onto is not None:
            matrices = _seated(matrices, turned, inputs.to_model(onto), scatter)
        model = _stood(model, stand, matrices.float())
        after = many * before["triangles"]
        said = f"{many:,} cop{'ies' if many != 1 else 'y'}, {after:,} triangles drawn"
        return made.answer(cls, model, "Mesh Array", said, time.perf_counter() - began, before=before, counts={"copies": many}, facts={"layout": layout})


def _stood(model, stand: str, matrices):
    """The model drawn at every place, with its foot, its middle or its origin there."""
    import torch

    low, high = model.bounds()
    away = {"base": (low + high) / 2 * torch.tensor((1.0, 0.0, 1.0)) + low * torch.tensor((0.0, 1.0, 0.0)), "centre": (low + high) / 2}.get(stand)
    for part in model.parts:
        if away is not None:
            part.vertices = part.vertices - away
        part.joints = part.weights = None
        part.instances = matrices.clone()
    model.skeleton = model.springs = None
    model.animations = []
    return model


def _seated(matrices, turned, surface, scatter):
    """Places moved to the nearest ones on a surface, turned to face out of it."""
    import torch

    from ...modules.mesh import device, topology
    from ...modules.mesh.bvh import TriangleBVH

    vertices, faces, so_far = [], [], 0
    for part in surface.parts:
        vertices.append(part.vertices)
        faces.append(part.faces.long() + so_far)
        so_far += part.vertex_count
    where = device.compute_device()
    vertices, faces = torch.cat(vertices).to(where).float(), torch.cat(faces).to(where)
    tree = TriangleBVH(vertices, faces, device=where)
    _, face, weights, spots = tree.closest_point(matrices[:, :3, 3].float().to(where))
    from ...modules.mesh.clean import position_ids

    names, held = position_ids(vertices)
    ways = topology.vertex_normals(held.double(), names[faces])[names]
    out = torch.nn.functional.normalize((ways[faces[face]] * weights.double()[..., None]).sum(1), dim=-1).cpu()
    turn = scatter.upright(out)
    made = matrices.clone()
    made[:, :3, :3] = turn @ turned
    made[:, :3, 3] = spots.double().cpu()
    return made
