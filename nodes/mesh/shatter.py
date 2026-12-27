"""A model broken into pieces."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D

#: Ways things break, in the order the menu lists them.
PATTERNS = ("even", "from the hit", "glass", "splinters")

#: Ways splinters can run, and the direction each is.
GRAINS = {"upwards": (0.0, 1.0, 0.0), "sideways": (1.0, 0.0, 0.0), "front to back": (0.0, 0.0, 1.0)}

#: How far the walls of a full `rough` stray, as a share of a piece's width.
ROUGH = 0.09


class MeshShatter(io.ComfyNode):
    """Break closed parts of a model into pieces that fit."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshShatter",
            display_name="Mesh Shatter",
            search_aliases=["WASMeshShatter", "Mesh Shatter", "fracture", "voronoi", "break", "smash", "cell fracture", "shards", "destroy", "rubble", "crack"],
            category="WAS Suite/3D/Build",
            description=(
                "Break a closed model into solid pieces that fit each other exactly, with rough faces of their own colour where they broke. "
                "Each piece is a part of its own, ready for Mesh Rigid Bodies to drop."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="What breaks. It has to be closed, as everything from the pack's build nodes is. Close scans with Mesh Clean."),
                io.Int.Input("pieces", default=40, min=2, max=2000, step=1, tooltip="About how many: `8` = a cracked pot; `40`; `300` = rubble. A hollow or branching model gives a few more."),
                io.Combo.Input("pattern", options=list(PATTERNS), default="even", tooltip="`even` = pieces alike in size; `from the hit` = small where it was struck, large farther off; `glass` = rings and spokes round the hit, for panes; `splinters` = long and thin, as wood."),
                io.Float.Input("hit_x", default=0.5, min=0.0, max=1.0, step=0.01, tooltip="Where it was struck, across: `0` = its left edge as seen from the front; `0.5` = the middle; `1` = the right edge."),
                io.Float.Input("hit_y", default=0.5, min=0.0, max=1.0, step=0.01, tooltip="Where it was struck, upwards: `0` = the bottom; `1` = the top."),
                io.Float.Input("hit_z", default=1.0, min=0.0, max=1.0, step=0.01, tooltip="Where it was struck, front to back: `0` = the back; `1` = the front."),
                io.Float.Input("rough", default=0.35, min=0.0, max=1.0, step=0.01, tooltip="How uneven the broken faces are: `0` = flat, as cut glass; `0.35` = pottery; `0.8` = torn rock."),
                io.String.Input("inside_color", default="#a4978a", tooltip="The colour of the broken faces, as `#a4978a`."),
                io.Float.Input("inside_roughness", default=0.9, min=0.0, max=1.0, step=0.01, tooltip="How the broken faces shine: `0.05` = glass; `0.9` = clay and stone."),
                io.Float.Input("inside_metal", default=0.0, min=0.0, max=1.0, step=0.01, advanced=True, tooltip="What the broken faces are: `0` = stone, clay, glass or wood; `1` = bare metal."),
                io.Float.Input("spread", default=0.0, min=0.0, max=10.0, step=0.01, tooltip="How far the pieces are moved apart, away from the hit: `0` = still in place; `0.3` = an exploded view."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=io.ControlAfterGenerate.fixed, tooltip="Which break of the many it could have: `0`, `1` and so on."),
                io.Combo.Input("grain", options=list(GRAINS), default="upwards", advanced=True, tooltip="The way `splinters` run: `upwards`, `sideways` or `front to back`."),
                io.Float.Input("smallest", default=0.001, min=0.0, max=0.5, step=0.001, advanced=True, tooltip="Crumbs under this share of a middling piece are left out: `0.001`; `0` = every last one is kept."),
                io.String.Input("parts", default="", advanced=True, tooltip="Parts that break: comma-separated names or labels, wildcards allowed, such as `urn, lid*`. The rest is left alone. Empty = every part."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The model with a part for every piece, named and numbered. Broken faces are parts of their own whose names end in `inside`, for Mesh Paint or Mesh Displace."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. Parts are merged, their textures packed into one atlas, and the skeleton left out."),
                io.Int.Output("pieces", tooltip="How many pieces there are."),
                io.String.Output("report", tooltip="How many pieces came out, the crumbs left out, and the time taken."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model_3d, pieces=40, pattern="even", hit_x=0.5, hit_y=0.5, hit_z=1.0, rough=0.35, inside_color="#a4978a", inside_roughness=0.9,
                inside_metal=0.0, spread=0.0, seed=0, grain="upwards", smallest=0.001, parts="") -> io.NodeOutput:
        """Share the model's space out among the pieces and cut it along the walls.

        Raises:
            ValueError: No part matches, or one that does is open.
        """
        import time

        import torch

        from comfy.utils import ProgressBar

        from ...modules.mesh import device, shatter
        from ...modules.model3d import edit, inputs, made, merge, report, selection

        began = time.perf_counter()
        for value, choices in ((pattern, PATTERNS), (grain, GRAINS)):
            if value not in choices:
                raise ValueError(f"`{str(value)[:40]}` is not one of {', '.join(choices)}")
        model = inputs.to_model(model_3d)
        before = report.figures(model)
        chosen = [index for index in selection.selected(model, parts) if model.parts[index].triangle_count]
        if not chosen:
            raise ValueError(f"no part with triangles matches '{str(parts)[:80]}'; the model's parts are {edit.part_names(model)}. "
                             "Leave parts empty to break every part.")
        halt, where = made.working_run().halt, device.compute_device()
        where = where if where.type == "cuda" else torch.device("cpu")
        so_far, vertices, faces = 0, [], []
        for index in chosen:
            vertices.append(model.parts[index].vertices)
            faces.append(model.parts[index].faces.long() + so_far)
            so_far += model.parts[index].vertex_count
        vertices, faces = torch.cat(vertices).to(where).float(), torch.cat(faces).to(where)
        low, high = vertices.amin(0), vertices.amax(0)
        hit = low + (high - low) * vertices.new_tensor((float(hit_x), float(hit_y), float(hit_z)))
        run = vertices.new_tensor(GRAINS[grain])
        middles = shatter.sites(vertices, faces, int(pieces), pattern, hit, run, int(seed))
        corner = vertices[faces].double()
        volume = abs(float((corner[:, 0] * torch.linalg.cross(corner[:, 1], corner[:, 2])).sum()) / 6)
        size = max((volume / len(middles)) ** (1 / 3), float((high - low).max()) / 400)
        stretch = None
        if pattern == "splinters":
            stretch = torch.eye(3, dtype=torch.float64) - 0.88 * torch.outer(run.cpu().double(), run.cpu().double())
        spaces = shatter.cells(middles, low, high, float(rough) * ROUGH, size, int(seed), stretch, halt)
        bar, done = ProgressBar(len(spaces) * 2), [0]

        def step():
            halt()
            done[0] += 1
            bar.update_absolute(min(done[0], len(spaces) * 2), len(spaces) * 2)

        inner = made.surface("inside", inside_color, inside_roughness, inside_metal)
        joints = model.skeleton.count if model.skeleton is not None else 0
        found, crumbs, volume = shatter.broken(model.parts, chosen, spaces, inner, joints, float(smallest), step)
        if not found:
            raise ValueError("nothing was left of this model. Its triangles may face inwards: turn them out with Mesh Clean")
        if spread > 0:
            for piece in found:
                middle = torch.cat([part.vertices for part in piece]).mean(0)
                away = (middle - hit.cpu()) * float(spread)
                for part in piece:
                    part.vertices = part.vertices + away
        rest = [index for index in range(len(model.parts)) if index not in chosen]
        new = [part for piece in found for part in piece]
        merge.reindex_parts(model, [model.parts[index] for index in rest] + new, [[index] for index in rest] + [[] for _ in new])
        triangles = sum(part.triangle_count for part in new)
        said = f"{len(found):,} pieces, {triangles:,} triangles"
        lines = [f"{crumbs:,} crumbs left out"] if crumbs else []
        answer = made.answer(cls, model, "Mesh Shatter", said, time.perf_counter() - began, lines, before=before, counts={"pieces": len(found)}, facts={"pattern": pattern})
        model_, mesh, text = answer.result
        return io.NodeOutput(model_, mesh, len(found), text)
