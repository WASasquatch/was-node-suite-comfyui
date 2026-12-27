"""Hair and fur grown from a model."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D

#: What a strand is drawn as, in the order the menu lists them.
SHAPES = ("strands", "ribbons")

#: Ways hair is combed, and the direction each is.
COMBS = {"down": (0.0, -1.0, 0.0), "up": (0.0, 1.0, 0.0), "forward": (0.0, 0.0, 1.0), "back": (0.0, 0.0, -1.0),
         "to its left": (1.0, 0.0, 0.0), "to its right": (-1.0, 0.0, 0.0)}

#: Ways a mask is laid on, in the order the menu lists them.
MAPPINGS = ("solid", "box", "front", "around", "texture coordinates")

#: Triangles one node may grow.
MOST = 30_000_000


class MeshHair(io.ComfyNode):
    """Grow hair or fur on a model."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshHair",
            display_name="Mesh Hair",
            search_aliases=["WASMeshHair", "Mesh Hair", "fur", "beard", "strands", "groom", "grass blades", "feathers", "mane", "hair cards", "wool"],
            category="WAS Suite/3D/Build",
            description=(
                "Grow real strands on a model: beards, manes, fur collars, stubble, wool, grass. They are combed, hang by their own "
                "weight, rest on what is under them, curl and clump, and follow a rigged character."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="What it grows on. The hair also rests on this and never goes through it."),
                io.Int.Input("strands", default=20000, min=1, max=2_000_000, step=100, tooltip="How many: `500` = whiskers; `20000` = a beard; `100000` = a thick pelt."),
                io.Float.Input("length", default=0.1, min=0.0001, max=100.0, step=0.001, tooltip="How long they are, in metres: `0.005` = stubble; `0.04` = fur; `0.3` = a long beard."),
                io.Float.Input("length_vary", default=0.3, min=0.0, max=1.0, step=0.01, tooltip="How uneven they are: `0` = cut straight; `0.3`; `1` = some hardly there."),
                io.Float.Input("thickness", default=0.0006, min=0.00001, max=1.0, step=0.0001, tooltip="How thick a strand is at its root, in metres. Real hair is `0.0001`; `0.0006` reads as hair with far fewer strands; `0.004` = grass."),
                io.Combo.Input("combed", options=list(COMBS), default="down", tooltip="The way it is combed: `down`, `up`, `forward`, `back`, or to the model's own left or right."),
                io.Float.Input("lay", default=0.4, min=0.0, max=1.0, step=0.01, tooltip="How flat it lies: `0` = straight out, as a hedgehog; `0.4` = fur; `0.9` = slicked down."),
                io.Float.Input("droop", default=0.5, min=0.0, max=3.0, step=0.01, tooltip="How strongly it hangs: `0` = weightless; `0.5` = fur; `1.5` = long, heavy hair."),
                io.Float.Input("stiffness", default=0.4, min=0.0, max=1.0, step=0.01, tooltip="How long it keeps the way it grew before it falls: `0` = limp; `0.4`; `1` = bristle."),
                io.Float.Input("clump", default=0.35, min=0.0, max=1.0, step=0.01, tooltip="How far tips draw together: `0` = every strand alone; `0.35` = natural; `0.9` = wet."),
                io.Int.Input("clumps", default=400, min=1, max=100_000, step=10, tooltip="How many clumps it falls into: `60` = thick locks; `400`; `4000` = fine fur."),
                io.Float.Input("curl", default=0.0, min=0.0, max=10.0, step=0.001, tooltip="How wide its curls are, in metres: `0` = straight; `0.01` = waves on a beard."),
                io.Float.Input("coils", default=3.0, min=0.0, max=100.0, step=0.1, tooltip="Curls along each strand: `1` = one slow wave; `3`; `12` = tight ringlets."),
                io.Float.Input("frizz", default=0.004, min=0.0, max=10.0, step=0.0005, tooltip="How far single strands stray, in metres: `0` = groomed; `0.004`; `0.02` = wild."),
                io.String.Input("color", default="#8a7a68", tooltip="Its colour at the root, as `#8a7a68`."),
                io.String.Input("tip_color", default="#d8cbb8", tooltip="Its colour at the tip, as `#d8cbb8`. The same as `color` = one colour."),
                io.Float.Input("color_vary", default=0.15, min=0.0, max=1.0, step=0.01, tooltip="How much strands differ in brightness: `0` = all alike; `0.15` = natural; `0.5` = salt and pepper."),
                io.MultiType.Input("mask", [FIELD, io.Image, io.Mask], optional=True, tooltip="Where it grows, and how long: `1` = in full; `0` = bare; between = thinner and shorter. Any procedural look, picture or mask."),
                io.Combo.Input("mapping", options=list(MAPPINGS), default="solid", tooltip="How the mask is laid on: `solid` = as if the model were carved from it; `box` = from six sides; `front`; `around` = wrapped round; `texture coordinates` = the model's own."),
                io.Float.Input("repeat", default=1.0, min=0.01, max=1000.0, step=0.1, tooltip="Times the mask goes across the model: `1` = once along its longest side."),
                io.MultiType.Input("rests_on", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], optional=True, tooltip="Something else the hair rests on and does not go through, such as the chest under a beard. It is not part of what comes out."),
                io.Boolean.Input("keep_model", default=True, tooltip="`true` = the model comes out with its hair; `false` = the hair alone."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=io.ControlAfterGenerate.fixed, tooltip="Which hair of the many it could have: `0`, `1` and so on."),
                io.Int.Input("pieces", default=8, min=1, max=128, step=1, advanced=True, tooltip="Straight pieces a strand is made of: `4` = short fur; `8`; `32` = long curls."),
                io.Combo.Input("shape", options=list(SHAPES), default="strands", advanced=True, tooltip="`strands` = three sided, right from every angle; `ribbons` = flat, a third of the triangles, for fine fur and grass."),
                io.Float.Input("taper", default=0.8, min=0.0, max=1.0, step=0.01, advanced=True, tooltip="How much thinner the tip is: `0` = cut off square; `0.8`; `1` = to a point."),
                io.Float.Input("roughness", default=0.5, min=0.0, max=1.0, step=0.01, advanced=True, tooltip="How it shines: `0.3` = oiled; `0.5` = clean; `0.9` = dry wool."),
                io.String.Input("parts", default="", advanced=True, tooltip="Parts it grows on: comma-separated names or labels, wildcards allowed, such as `head, collar*`. It rests on all of them. Empty = every part."),
                io.String.Input("name", default="hair", advanced=True, tooltip="What the hair is called in the model, such as `beard`."),
                io.String.Input("guides", default="", multiline=True, optional=True, tooltip="Lines the hair follows, one lock a row, as `x, y, z` places in metres from root to tip: `0, 1.7, 0.1; 0.05, 1.6, 0.15; 0.1, 1.4, 0.15`. Each strand follows the nearest three. Empty = combed and hanging only."),
                io.Float.Input("hold", default=0.9, min=0.0, max=1.0, step=0.01, optional=True, tooltip="How closely the guides are followed: `1` = exactly; `0.9` = with some life; `0.5` = half way to hanging free. Without guides it does nothing."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The whole model: parts with their materials, and the skeleton, skin, springs, expressions and animations it carries. The hair is labelled `hair` for the character nodes."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. Parts are merged, their textures packed into one atlas, and the skeleton left out."),
                io.String.Output("report", tooltip="How many strands grew, triangles and the time taken."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, model_3d, strands=20000, length=0.1, length_vary=0.3, thickness=0.0006, combed="down", lay=0.4, droop=0.5,
                stiffness=0.4, clump=0.35, clumps=400, curl=0.0, coils=3.0, frizz=0.004, color="#8a7a68", tip_color="#d8cbb8",
                color_vary=0.15, mask=None, mapping="solid", repeat=1.0, rests_on=None, keep_model=True, seed=0, pieces=8,
                shape="strands", taper=0.8, roughness=0.5, parts="", name="hair", guides="", hold=0.9) -> io.NodeOutput:
        """Find the roots, grow a strand from each and draw it.

        Raises:
            ValueError: No part matches, nowhere is left to grow, a guide cannot be read, or it asks for too many triangles.
        """
        import time

        import torch

        from ...modules.mesh import clean, device, displace, hair, scatter
        from ...modules.model3d import edit, inputs, made, report, selection
        from ...modules.model3d.scene import Part

        began = time.perf_counter()
        for value, choices in ((combed, COMBS), (mapping, MAPPINGS), (shape, SHAPES)):
            if value not in choices:
                raise ValueError(f"`{str(value)[:40]}` is not one of {', '.join(choices)}")
        asked = int(strands) * int(pieces) * (6 if shape == "strands" else 2)
        if asked > MOST:
            raise ValueError(f"{int(strands):,} strands of {pieces} pieces ask for {asked / 1e6:,.0f} million triangles, over the "
                             f"{MOST / 1e6:,.0f} million allowed. Lower either, or draw them as `ribbons`")
        model = inputs.to_model(model_3d)
        before = report.figures(model)
        chosen = [index for index in selection.selected(model, parts) if model.parts[index].triangle_count]
        if not chosen:
            raise ValueError(f"no part with triangles matches '{str(parts)[:80]}'; the model's parts are {edit.part_names(model)}. "
                             "Leave parts empty to grow on every part.")
        where, halt = device.compute_device(), made.working_run().halt
        corners, ways, spreads, owners = [], [], [], []
        for index in chosen:
            whole = clean.surface_of(model.parts[index]).to(where)
            if "normals" not in whole.attributes:
                whole, _ = clean.recompute_normals(whole, 60.0)
            corners.append(whole.vertices[whole.faces])
            ways.append(whole.attributes["normals"].float()[whole.faces])
            spreads.append(whole.attributes["uvs"].float()[whole.faces] if "uvs" in whole.attributes else None)
            owners.append(torch.stack((torch.full((whole.face_count,), index), torch.arange(whole.face_count)), -1))
        corners, ways, owners = torch.cat(corners), torch.cat(ways), torch.cat(owners)
        uvs = torch.cat(spreads) if all(each is not None for each in spreads) else None
        low, high = corners.reshape(-1, 3).amin(0), corners.reshape(-1, 3).amax(0)
        reader = None if mask is None else displace.reader(mask, float(repeat) / 1024)

        def grows(face, weight, places, out):
            if reader is None:
                return places.new_ones(len(places))
            read, aspect, tiled = reader
            spots = None if uvs is None else (uvs[face] * weight[..., None]).sum(1)
            with torch.inference_mode():
                held = displace.laid(read, mapping, places, out, spots, low, high, float(repeat), aspect, tiled)
            return held[:, 0].clamp(0, 1).clone()

        roots, out, face, weight = scatter.spread(corners, ways, int(strands), 0.0, int(seed), grows, halt)
        if not len(roots):
            raise ValueError("nowhere is left to grow. Check that the mask is not empty")
        draw = torch.Generator().manual_seed((int(seed) + 104729) % (2 ** 63))
        lengths = float(length) * (1 - float(length_vary) * torch.rand(len(roots), generator=draw).to(where))
        if reader is not None:
            lengths = lengths * (0.25 + 0.75 * grows(face, weight, roots, out))
        rest = [model.parts[index] for index in range(len(model.parts)) if model.parts[index].triangle_count and model.parts[index].label != "hair"]
        if rests_on is not None:
            rest += [part for part in inputs.to_model(rests_on).parts if part.triangle_count]
        so_far, vertices, faces = 0, [], []
        for part in rest:
            vertices.append(part.vertices)
            faces.append(part.faces.long() + so_far)
            so_far += part.vertex_count
        under = (torch.cat(vertices).to(where).float(), torch.cat(faces).to(where)) if vertices else None
        style = hair.Style(int(pieces), float(lay), COMBS[combed], float(stiffness), float(droop), float(curl), float(coils), float(clump),
                           int(clumps), float(frizz), max(float(thickness), 0.0005), hair.lines_of(guides), min(1.0, max(0.0, float(hold))))
        places, _ = hair.grown(roots, out, lengths, style, int(seed) + 1, under, halt)
        spots, triangles, normals, laid, strand = hair.drawn(places, out, float(thickness), float(taper), shape)
        root, tip = (torch.tensor(made.surface("", each, 0.5, 0.0).base_color, device=where) for each in (color, tip_color))
        share = (1 - laid[:, 1:])
        bright = 1 + (torch.rand(len(roots), generator=draw).to(where)[strand][:, None] * 2 - 1) * float(color_vary)
        colors = root + (tip - root) * share
        colors = torch.cat(((colors[:, :3] * bright).clamp(0, 1), colors[:, 3:]), -1)
        name = made.named(name, "hair")
        material = made.surface(name, "#ffffff", roughness, 0.0)
        material.double_sided = shape == "ribbons"
        grown = Part(name=name, vertices=spots.float().cpu(), faces=triangles.cpu(), material=material, label="hair",
                     normals=normals.float().cpu(), uvs=laid.float().cpu(), colors=colors.float().cpu())
        if model.skeleton is not None and any(model.parts[index].joints is not None for index in chosen):
            _skinned(model, grown, owners, face.cpu(), weight.cpu(), strand.cpu())
        kept = model.parts if keep_model else []
        model.parts = [*kept, grown]
        if not keep_model:
            model.expressions = {}
        said = f"{len(roots):,} strands, {grown.triangle_count:,} triangles"
        return made.answer(cls, model, "Mesh Hair", said, time.perf_counter() - began, before=before, counts={"strands": len(roots)})


def _skinned(model, grown, owners, face, weight, strand) -> None:
    """Bind every strand to the bones that move its root."""
    import torch

    from ...modules.mesh import arrays

    joints = model.skeleton.count
    bones = torch.zeros((len(face), arrays.SKIN_INFLUENCES), dtype=torch.int64)
    shares = torch.zeros((len(face), arrays.SKIN_INFLUENCES))
    shares[:, 0] = 1
    held = owners[face]
    for index in held[:, 0].unique().tolist():
        part, rows = model.parts[index], torch.nonzero(held[:, 0] == index).squeeze(1)
        if part.joints is None or part.weights is None:
            continue
        for some in rows.split(65536):
            corner = part.faces.long()[held[some, 1]]
            dense = sum(arrays.dense_skin(part.joints[corner[:, each]], part.weights[corner[:, each]], joints) * weight[some, each:each + 1].float()
                        for each in range(3))
            bone, share = arrays.sparse_skin(dense)
            bones[some, :bone.shape[1]], shares[some, :share.shape[1]] = bone, share
    grown.joints, grown.weights = bones[strand], shares[strand]
