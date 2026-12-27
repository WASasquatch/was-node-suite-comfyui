"""Copies of a model spread over a surface."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D

#: Where a copy stands on its place.
STANDS = ("base", "centre", "as is")

#: What is spread.
PICKS = ("the whole model", "one part each")

#: Ways a mask is laid on, in the order the menu lists them.
MAPPINGS = ("solid", "box", "front", "around", "texture coordinates")

#: Copies one node may spread.
MOST = 1_000_000


class MeshScatter(io.ComfyNode):
    """Spread copies over a surface at random."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshScatter",
            display_name="Mesh Scatter",
            search_aliases=["WASMeshScatter", "Mesh Scatter", "grass", "stones", "trees", "forest", "scales", "barnacles", "instances",
                            "distribute points", "geometry nodes", "poisson disk", "populate", "foliage"],
            category="WAS Suite/3D/Build",
            description=(
                "Spread copies of a model over another: grass on a hill, stones on a path, barnacles on a hull. Set how many, how far "
                "apart, on which slopes and by any mask. Copies are light to draw, so tens of thousands are fine."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="The surface they are spread over."),
                io.MultiType.Input("thing", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="What is spread, standing upright as it is made. Several kinds go in one model, a part each, with `pick` set to `one part each`."),
                io.Int.Input("count", default=500, min=1, max=MOST, step=1, tooltip="Copies wanted: `500`. Fewer are placed where `apart`, the slopes or the mask leave no room."),
                io.Float.Input("apart", default=0.0, min=0.0, max=10000.0, step=0.001, tooltip="The least distance between two, in metres: `0` = anywhere, some on top of others; `0.05` = stones that do not touch."),
                io.Float.Input("size", default=1.0, min=0.0001, max=10000.0, step=0.01, tooltip="How large copies are against the model wired: `1` = as made."),
                io.Float.Input("size_vary", default=0.3, min=0.0, max=1.0, step=0.01, tooltip="How much they differ in size: `0` = all alike; `0.3` = up to a third larger or smaller."),
                io.Float.Input("turn_vary", default=1.0, min=0.0, max=1.0, step=0.01, tooltip="How differently they are turned: `1` = every way; `0` = all alike, as scales."),
                io.Float.Input("lean_vary", default=5.0, min=0.0, max=180.0, step=1.0, tooltip="Degrees they may lean over, any way: `0` = straight; `15` = wind blown."),
                io.Float.Input("align", default=1.0, min=0.0, max=1.0, step=0.01, tooltip="Which way they stand: `1` = out of the surface, as barnacles; `0` = straight up, as trees on a hill; `0.3` = between."),
                io.Float.Input("sink", default=0.0, min=-1000.0, max=1000.0, step=0.001, tooltip="Metres they are pushed into the surface: `0.01` = settled; below `0` = floating."),
                io.Float.Input("steepest", default=180.0, min=0.0, max=180.0, step=1.0, tooltip="The steepest slope they stand on, in degrees from level: `35` = no trees on cliffs; `90` = none underneath; `180` = everywhere."),
                io.Float.Input("flattest", default=0.0, min=0.0, max=180.0, step=1.0, tooltip="The flattest slope they stand on, in degrees from level: `60` = ivy on walls only; `0` = everywhere."),
                io.MultiType.Input("mask", [FIELD, io.Image, io.Mask], optional=True, tooltip="Where they grow: `1` = thickly; `0` = not at all; between = thinner. Any procedural look, picture or mask."),
                io.Combo.Input("mapping", options=list(MAPPINGS), default="solid", tooltip="How the mask is laid on: `solid` = as if the surface were carved from it; `box` = from six sides; `front`; `around` = wrapped round; `texture coordinates` = the model's own."),
                io.Float.Input("repeat", default=1.0, min=0.01, max=1000.0, step=0.1, tooltip="Times the mask goes across the model: `1` = once along its longest side; `4` = patches four times as small."),
                io.Combo.Input("pick", options=list(PICKS), default="the whole model", tooltip="`the whole model` = every copy is all of `thing`; `one part each` = each copy is one of its parts, picked at random."),
                io.Combo.Input("stand", options=list(STANDS), default="base", tooltip="What of a copy stands on the surface: `base` = the middle of its underside; `centre` = its middle; `as is` = the origin it was made around."),
                io.Boolean.Input("keep_surface", default=True, tooltip="`true` = the surface comes out with the copies on it; `false` = the copies alone."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=io.ControlAfterGenerate.fixed, tooltip="Which spread of the many there are: `0`, `1` and so on."),
                io.String.Input("parts", default="", advanced=True, tooltip="Parts of the surface they are spread over: comma-separated names or labels, wildcards allowed, such as `ground, hill*`. Empty uses every part."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The whole model: parts with their materials, and the skeleton, skin, springs, expressions and animations it carries."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. Parts are merged, their textures packed into one atlas, and the skeleton left out."),
                io.String.Output("report", tooltip="How many were placed, triangles and the time taken."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, model_3d, thing, count=500, apart=0.0, size=1.0, size_vary=0.3, turn_vary=1.0, lean_vary=5.0, align=1.0, sink=0.0,
                steepest=180.0, flattest=0.0, mask=None, mapping="solid", repeat=1.0, pick="the whole model", stand="base", keep_surface=True,
                seed=0, parts="") -> io.NodeOutput:
        """Find the places and stand a copy on each.

        Raises:
            ValueError: No part matches, or nowhere is left to stand.
        """
        import math
        import time

        import torch

        from ...modules.mesh import clean, device, displace, scatter
        from ...modules.model3d import edit, inputs, made, merge, report, selection

        began = time.perf_counter()
        for value, choices in ((mapping, MAPPINGS), (pick, PICKS), (stand, STANDS)):
            if value not in choices:
                raise ValueError(f"`{str(value)[:40]}` is not one of {', '.join(choices)}")
        surface, held = inputs.to_model(model_3d), inputs.to_model(thing)
        before = report.figures(surface)
        chosen = [index for index in selection.selected(surface, parts) if surface.parts[index].triangle_count]
        if not chosen:
            raise ValueError(f"no part with triangles matches '{str(parts)[:80]}'; the surface's parts are {edit.part_names(surface)}. "
                             "Leave parts empty to use every part.")
        where = device.compute_device()
        corners, ways, spreads = [], [], []
        for index in chosen:
            part = surface.parts[index]
            whole = clean.surface_of(part).to(where)
            if "normals" not in whole.attributes:
                whole, _ = clean.recompute_normals(whole, 60.0)
            corners.append(whole.vertices[whole.faces])
            ways.append(whole.attributes["normals"].float()[whole.faces])
            spreads.append(whole.attributes["uvs"].float()[whole.faces] if "uvs" in whole.attributes else None)
        corners, ways = torch.cat(corners), torch.cat(ways)
        uvs = torch.cat(spreads) if all(each is not None for each in spreads) else None
        low, high = corners.reshape(-1, 3).amin(0), corners.reshape(-1, 3).amax(0)
        halt = made.working_run().halt
        reader = None if mask is None else displace.reader(mask, float(repeat) / 1024)
        least, most = (math.cos(math.radians(each)) for each in (steepest, flattest))

        def keep(face, weight, places, out):
            chance = ((out[:, 1] >= least - 1e-6) & (out[:, 1] <= most + 1e-6)).to(places.dtype)
            if reader is not None:
                read, aspect, tiled = reader
                spots = None if uvs is None else (uvs[face] * weight[..., None]).sum(1)
                with torch.inference_mode():
                    chance = chance * displace.laid(read, mapping, places, out, spots, low, high, float(repeat), aspect, tiled)[:, 0].clamp(0, 1)
            return chance

        places, out, _, _ = scatter.spread(corners, ways, int(count), float(apart), int(seed), keep, halt)
        if not len(places):
            raise ValueError("nowhere is left to stand. Widen the slopes, or check that the mask is not empty")
        places, out = places.cpu().double(), out.cpu().double()
        many = len(places)
        draw = torch.Generator().manual_seed((int(seed) + 7919) % (2 ** 63))
        up = torch.tensor((0.0, 1.0, 0.0), dtype=torch.float64)
        stood = torch.nn.functional.normalize(up + (out - up) * float(align), dim=-1)
        sizes = float(size) * torch.exp((torch.rand(many, generator=draw, dtype=torch.float64) * 2 - 1) * math.log1p(float(size_vary)))
        spin = torch.rand(many, generator=draw, dtype=torch.float64) * 360 * float(turn_vary)
        lean = (torch.rand(many, 2, generator=draw, dtype=torch.float64) * 2 - 1) * float(lean_vary)
        matrices = scatter.frames(places - out * float(sink), stood, spin, sizes, lean)
        kind = torch.randint(0, len(held.parts), (many,), generator=draw)
        base = torch.tensor((1.0, 0.0, 1.0))
        copies = []
        for index, part in enumerate(held.parts):
            box = part.bounds() if pick == "one part each" else held.bounds()
            middle = (box[0] + box[1]) / 2
            away = {"base": middle * base + box[0] * (1 - base), "centre": middle}.get(stand)
            if away is not None:
                part.vertices = part.vertices - away
            part.joints = part.weights = None
            part.instances = matrices[kind == index] if pick == "one part each" else matrices.clone()
            if len(part.instances):
                copies.append(part)
        held.parts, held.skeleton, held.springs, held.animations = copies, None, None, []
        drawn = sum(part.triangle_count * len(part.instances) for part in copies)
        if keep_surface:
            merge.add_model(surface, held)
        else:
            surface = held
        said = f"{many:,} of {int(count):,} placed, {drawn:,} triangles drawn"
        return made.answer(cls, surface, "Mesh Scatter", said, time.perf_counter() - began, before=before, counts={"copies": many})
