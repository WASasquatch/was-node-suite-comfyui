"""Cloth that hangs, drapes and blows."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D

#: What cloth can be, and for each how stiff it folds, kilograms a square metre, give, grip and thickness in metres.
FABRICS = {"silk": (0.02, 0.07, 0.0, 0.15, 0.004), "cotton": (0.2, 0.16, 0.0, 0.4, 0.005), "wool": (0.45, 0.35, 0.3, 0.6, 0.008),
           "canvas": (0.7, 0.45, 0.0, 0.5, 0.006), "leather": (0.85, 0.9, 0.0, 0.5, 0.008), "rubber": (0.6, 1.1, 30.0, 0.9, 0.006)}

#: Where a sheet can be held, in the order the menu lists them.
HELD = ("its top edge", "its top corners", "every corner", "nothing")

#: What comes out, in the order the menu lists them.
RESULTS = ("settled", "moving")

#: Ways the pin mask is laid on, in the order the menu lists them.
MAPPINGS = ("front", "box", "around", "solid", "texture coordinates")

#: Most corners a sheet may have.
MOST = 150_000

#: Most bytes a motion may take.
MOST_BYTES = 2 * 1024 ** 3


class MeshCloth(io.ComfyNode):
    """Let parts of a model hang and move as cloth."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshCloth",
            display_name="Mesh Cloth",
            search_aliases=["WASMeshCloth", "Mesh Cloth", "cloth simulation", "drape", "cape", "flag", "curtain", "tablecloth", "skirt",
                            "banner", "fabric", "blow in the wind", "physics"],
            category="WAS Suite/3D/Build",
            description=(
                "Let a sheet hang, drape and blow as real cloth: capes, flags, curtains, tablecloths, skirts. It lies on whatever is under it, "
                "follows a moving character, and comes out settled into a still shape or as an animation."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="What becomes cloth, such as a `plane` from Mesh Shape. The model can hold more, such as a character with a cape: name the cloth in `parts` and it falls on the rest."),
                io.MultiType.Input("over", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], optional=True, tooltip="Something else it falls on and does not go through, such as a table or a character. It is not part of what comes out."),
                io.Combo.Input("fabric", options=list(FABRICS), default="cotton", tooltip="What it is made of: `silk` = light, many small folds; `cotton`; `wool`; `canvas`; `leather` = heavy, few wide folds; `rubber` = stretches."),
                io.Float.Input("stiffness", default=1.0, min=0.0, max=2.0, step=0.05, tooltip="How stiffly it folds, on top of the fabric: `0` = limp; `1` = as the fabric is; `1.5` = starched."),
                io.Combo.Input("held", options=list(HELD), default="its top edge", tooltip="What keeps it up: `its top edge` = a curtain or cape; `its top corners` = a banner; `every corner` = a canopy; `nothing` = it falls. Where that touches a moving body, it goes along."),
                io.MultiType.Input("pin_mask", [FIELD, io.Image, io.Mask], optional=True, tooltip="More places that are held: white is held, black is free. Any procedural look, picture or mask."),
                io.Float.Input("wind", default=0.0, min=0.0, max=60.0, step=0.1, tooltip="Metres a second: `0` = still air; `2` = a breeze; `6` = a flag flies; `15` = a storm."),
                io.Float.Input("wind_angle", default=0.0, min=-360.0, max=360.0, step=1.0, tooltip="Where it blows from: `0` = the front; `90` = the model's right; `180` = behind."),
                io.Float.Input("gusts", default=0.5, min=0.0, max=1.0, step=0.01, tooltip="How the wind swells and dies: `0` = steady; `0.5`; `1` = in gusts."),
                io.Combo.Input("result", options=list(RESULTS), default="settled", tooltip="`settled` = the still shape it comes to; `moving` = an animation, along with the one the model has."),
                io.Float.Input("settle", default=2.0, min=0.0, max=60.0, step=0.1, tooltip="Seconds it hangs before the answer is taken or the motion begins: `2`; `4` = fully at rest; `0` with `moving` = the fall itself."),
                io.Float.Input("seconds", default=0.0, min=0.0, max=600.0, step=0.1, tooltip="How long the motion is: `4`; `0` = as long as the model's own, or 4 seconds where it has none."),
                io.Boolean.Input("loop", default=False, tooltip="`true` = the end runs into the beginning, for a motion that repeats, such as a flag or a walk; `false` = as it falls out."),
                io.Boolean.Input("floor", default=False, tooltip="`true` = there is a ground at `floor_height`; `false` = it falls past anything not wired."),
                io.Int.Input("detail", default=100, min=8, max=600, step=4, tooltip="Threads along its longest side: `60` = a quick look; `100`; `200` = fine folds, about five times as slow. A sheet that is finer already stays as it is."),
                io.String.Input("parts", default="", tooltip="Which parts are cloth: comma-separated names or labels, wildcards allowed, such as `cape*`. The others are what it falls on. Empty = every part is cloth."),
                io.Float.Input("fullness", default=1.0, min=0.5, max=2.0, step=0.01, advanced=True, tooltip="Its size against the shape it was made in: `0.95` = pulled tight; `1`; `1.2` = more cloth, more folds."),
                io.Float.Input("gravity", default=9.81, min=-100.0, max=100.0, step=0.01, advanced=True, tooltip="Metres a second squared: `9.81` = Earth; `1.6` = the Moon; `0` = adrift."),
                io.Float.Input("damping", default=0.1, min=0.0, max=1.0, step=0.01, advanced=True, tooltip="How quickly it comes to rest: `0` = keeps swinging; `0.1` = air; `0.8` = under water."),
                io.Boolean.Input("touches_itself", default=True, advanced=True, tooltip="`true` = folds rest on each other; `false` = they pass through, a little faster."),
                io.Float.Input("floor_height", default=0.0, min=-10000.0, max=10000.0, step=0.01, advanced=True, tooltip="Where the ground is, in metres up: `0`."),
                io.Combo.Input("mapping", options=list(MAPPINGS), default="front", advanced=True, tooltip="How the pin mask is laid on: `front` = from the viewer; `box` = from six sides; `around` = wrapped round; `solid` = as if carved from it; `texture coordinates` = the sheet's own."),
                io.Float.Input("fps", default=30.0, min=1.0, max=120.0, step=1.0, advanced=True, tooltip="Shapes a second kept in the motion: `30`; `15` = a smaller file; `60` = fast flutter."),
                io.String.Input("clip", default="", advanced=True, tooltip="Which of the model's own motions it goes along with, by name or number, such as `walk` or `0`. Empty = the first."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The whole model with the cloth in its new shape, or moving. Save the motion as GLB with 3D Model Save, or render it with Three Load Model."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model, in its first moment. Parts are merged and their textures packed into one atlas."),
                io.Float.Output("seconds", tooltip="How long the motion runs, for the frame count of a render. `0` where it is settled."),
                io.String.Output("report", tooltip="The size of the sheet, how far its threads gave, and the time taken."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, model_3d, over=None, fabric="cotton", stiffness=1.0, held="its top edge", pin_mask=None, wind=0.0, wind_angle=0.0,
                gusts=0.5, result="settled", settle=2.0, seconds=0.0, loop=False, floor=False, detail=100, parts="", fullness=1.0,
                gravity=9.81, damping=0.1, touches_itself=True, floor_height=0.0, mapping="front", fps=30.0, clip="") -> io.NodeOutput:
        """Take the cloth out of the model, let it hang over the rest and put it back.

        Raises:
            ValueError: No part matches, nothing would stop its fall, or the sheet or its motion is too large.
        """
        import math
        import time
        from dataclasses import replace

        import torch

        from comfy.utils import ProgressBar

        from ...modules.character import motion
        from ...modules.mesh import device, displace, topology
        from ...modules.model3d import edit, inputs, made, report, selection
        from ...modules.model3d.merge import bake_rest
        from ...modules.model3d.scene import MorphTarget
        from ...modules.physics import bodies, cloth

        began = time.perf_counter()
        for value, choices in ((fabric, FABRICS), (held, HELD), (result, RESULTS), (mapping, MAPPINGS)):
            if value not in choices:
                raise ValueError(f"`{str(value)[:40]}` is not one of {', '.join(choices)}")
        model = inputs.to_model(model_3d)
        before = report.figures(model)
        chosen = [index for index in selection.selected(model, parts) if model.parts[index].triangle_count]
        if not chosen:
            raise ValueError(f"no part with triangles matches '{str(parts)[:80]}'; the model's parts are {edit.part_names(model)}. "
                             "Leave parts empty to make every part cloth.")
        bake_rest(model)
        others = [index for index, part in enumerate(model.parts) if index not in chosen and part.triangle_count]
        lies_on = None if over is None else inputs.to_model(over)
        if held == "nothing" and pin_mask is None and not floor and not others and lies_on is None and gravity > 0:
            raise ValueError("nothing holds this cloth and nothing is under it, so it would fall for ever. Choose what it is `held` by, "
                             "wire what it falls on to `over`, or turn on `floor`")
        moving, run = result == "moving", made.working_run()
        where = device.compute_device()
        where = where if where.type == "cuda" else torch.device("cpu")

        low = torch.stack([model.parts[index].bounds()[0] for index in chosen]).amin(0)
        high = torch.stack([model.parts[index].bounds()[1] for index in chosen]).amax(0)
        span, joints = float((high - low).max()), 0 if model.skeleton is None else model.skeleton.count
        notes = _woven(model, chosen, joints, span / int(detail), run.halt)

        animation = next((each for each in model.animations if each.channels), None) if not str(clip or "").strip() else motion.clip(model, clip)
        animation = animation if moving else None
        rate, long = float(fps), float(seconds)
        if moving and long <= 0:
            long = max([float(channel.times.max()) for channel in animation.channels if len(channel.times)], default=4.0) if animation else 4.0
        frames = max(2, round(long * rate) + 1) if moving else 1
        turn = frames - 1
        # A loop is run through once before the round that is kept, and its last moments are eased into those before the first.
        ahead, ease = (turn, max(1, min(turn // 3, round(0.4 * rate)))) if moving and loop else (0, 0)
        wait = max(0 if moving else 1, round(float(settle) * rate))
        # A figure is given time to go from the pose the cloth was made on into the first of its motion.
        wait = max(wait, round(0.6 * rate)) if animation is not None else wait
        moments = torch.arange(-wait, frames + ahead, dtype=torch.float64)
        clock, lead = torch.where(moments > 0, moments % turn if ahead else moments, moments) / rate, max(1, round(wait * 0.6)) / rate
        clock = torch.where(clock < 0, (clock + wait / rate - lead).clamp_max(0), clock) if animation is not None else clock
        body = bodies.Bodies(model, others, animation, clock, where, lead)
        sheet_body = bodies.Bodies(model, chosen, animation, clock, where, lead)
        still = None if lies_on is None else bodies.Bodies(lies_on, [index for index, part in enumerate(lies_on.parts) if part.triangle_count], None, clock[:1], where)

        start = sheet_body.at(0)
        if animation is not None and body.moves and not sheet_body.moves:
            # The figure starts where its motion does, and the cloth goes there with it.
            hips = model.skeleton.humanoid.get("hips", 0)
            start = start + (motion.matrices_at(model.skeleton, animation, clock[:1], lead)[0, hips, :3, 3] - model.skeleton.rest[hips, :3, 3].double()).to(start)
        pinned = _pinned(start, sheet_body.faces, held, span / int(detail))
        if pin_mask is not None:
            read, aspect, tiled = displace.reader(pin_mask, 1 / int(detail) / 2)
            ways = torch.cat([model.parts[index].normals for index in chosen]).to(where).float()
            spread = [model.parts[index].uvs for index in chosen]
            uvs = None if any(each is None for each in spread) else torch.cat(spread).to(where).float()
            with torch.inference_mode():
                white = displace.laid(read, mapping, start, ways, uvs, start.amin(0), start.amax(0), 1.0, aspect, tiled)[:, 0] > 0.5
            pinned = pinned | white.clone()
        sheet = cloth.Sheet(start, sheet_body.faces, pinned, where, float(fullness))
        if len(sheet.places) > MOST:
            raise ValueError(f"this sheet has {len(sheet.places):,} corners, over the {MOST:,} allowed. Lower `detail`, or thin it with Mesh Decimate first")
        if moving and len(start) * frames * 24 > MOST_BYTES:
            raise ValueError(f"{frames:,} shapes of {len(start):,} corners take {len(start) * frames * 24 / 1024 ** 3:.1f} GB, over the "
                             f"{MOST_BYTES / 1024 ** 3:.0f} GB allowed. Lower `detail`, `fps` or `seconds`")

        below = bodies.Together([body] if still is None else [body, still])

        def under(moment):
            return below.at(moment + wait), below.faces

        rows = torch.full((len(sheet.places),), len(start), dtype=torch.int64, device=where)
        rows.scatter_reduce_(0, sheet.names, torch.arange(len(start), device=where), "amin")
        pins = None
        if bool(sheet.held.any()):
            if sheet_body.moves:
                def pins(moment):
                    return sheet_body.at(moment + wait)[rows]
            elif body.moves:
                followed = bodies.Followed(sheet.places[sheet.held], body)
                if float(followed.far.amin()) < 0.06:
                    def pins(moment):
                        held_at = sheet.places.clone()
                        held_at[sheet.held] = followed.at(moment + wait)
                        return held_at
        stiff, weight, give, grip, thick = FABRICS[fabric]
        turned = math.radians(float(wind_angle))
        made_of = cloth.Fabric(stretch=give, bend=min(1.0, stiff * float(stiffness)), thickness=min(thick, span * 0.02), friction=grip,
                               damping=float(damping), gravity=float(gravity), gusts=float(gusts), weight=weight, itself=bool(touches_itself),
                               wind=(math.sin(turned) * float(wind), 0.0, -math.cos(turned) * float(wind)))
        bar = ProgressBar(wait + frames + ahead)

        def step(done):
            run.halt()
            bar.update_absolute(done, wait + frames + ahead)

        kept: list = []
        for moment, places in enumerate(cloth.simulated(sheet, made_of, frames + ahead, rate, under if len(below.faces) else None, pins, 0, wait, step,
                                                        float(floor_height) if floor else None)):
            if moment >= ahead - ease:
                kept.append(places)
        last = kept[-1]
        if ahead:
            # The moments before the first are what the last ones turn into.
            for back in range(ease + 1):
                share = 1 - back / ease
                kept[-1 - back] = torch.lerp(kept[-1 - back], kept[ease - back], share)
            kept = kept[ease:]
        if not bool(torch.isfinite(last).all()):
            raise ValueError("the cloth flew apart. Lower `wind` or `stiffness`, or start it farther from what it falls on")
        ways = [topology.vertex_normals(places, sheet.faces).float() for places in kept]
        begin, morphed = 0, []
        for index in chosen:
            part = model.parts[index]
            names = sheet.names[begin:begin + part.vertex_count]
            begin += part.vertex_count
            part.vertices, part.normals, part.tangents, part.morphs = kept[0][names].cpu(), ways[0][names].cpu(), None, {}
            part.material = replace(part.material, double_sided=True)
            if moving:
                part.joints = part.weights = None
                part.extras = {key: value for key, value in part.extras.items() if key != "morph_weights"}
                part.morphs = {f"cloth {number:04d}": MorphTarget((kept[number][names] - kept[0][names]).cpu(), (ways[number][names] - ways[0][names]).cpu())
                               for number in range(1, len(kept))}
                morphed.append(index)
        if moving:
            _played(model, morphed, len(kept), rate, animation)
        gave = (last[sheet.threads[:, 0]] - last[sheet.threads[:, 1]]).norm(dim=-1) / sheet.lengths.clamp_min(1e-9)
        took = (len(kept) - 1) / rate if moving else 0.0
        said = f"{len(sheet.places):,} corners of {fabric}, " + (f"{took:.2f} s of motion" if moving else f"settled for {float(settle):.1f} s")
        lines = [*notes, f"held at {int(sheet.held.sum()):,} corners", f"threads gave {(float(gave.mean()) - 1) * 100:.1f}% on average"]
        answer = made.answer(cls, model, "Mesh Cloth", said, time.perf_counter() - began, lines, before=before,
                             counts={"corners": len(sheet.places), "held": int(sheet.held.sum())}, facts={"fabric": fabric, "held": held})
        model_, mesh, text = answer.result
        return io.NodeOutput(model_, mesh, took, text)


def _woven(model, chosen: list[int], joints: int, length: float, halt) -> list[str]:
    """Give the chosen parts threads of about one length, changed in place. Answers what was done to them."""
    import torch

    from ...modules.mesh import clean, displace, remesh

    parts = [model.parts[index] for index in chosen]
    names, spots = clean.position_ids(torch.cat([part.vertices for part in parts]))
    # Parts that meet are kept as they are along the way they meet, so only a single one or loose ones are woven anew.
    begin, seen = 0, []
    for part in parts:
        seen.append(torch.unique(names[begin:begin + part.vertex_count]))
        begin += part.vertex_count
    apart = len(torch.unique(torch.cat(seen))) == sum(len(each) for each in seen)
    notes = []
    if apart:
        for number, part in enumerate(parts):
            corner = part.vertices.double()[part.faces.long()]
            sides = torch.stack([(corner[:, index] - corner[:, (index + 1) % 3]).norm(dim=-1) for index in range(3)], -1)
            size = torch.linalg.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]).norm(dim=-1)
            # How high each triangle stands on its longest side: 0.87 where all are alike, 0.5 for half a square.
            stands = size / sides.amax(-1).clamp_min(1e-12) ** 2
            if float((stands < 0.3).double().mean()) > 0.02:
                parts[number], stats = remesh.remesh_part(part, joints, length=length, iterations=6, feature_angle=60.0, progress=lambda share: halt())
                notes.append(f"{part.name or 'the sheet'} had uneven triangles and was woven anew: {part.triangle_count:,} -> {parts[number].triangle_count:,}")
    fine, _, _ = displace.displaced(parts, joints, lambda places, ways, spread: places.new_zeros(len(places)), length, MOST * 3, 60.0, halt, True)
    for index, part in zip(chosen, fine):
        model.parts[index] = part
    return notes


def _pinned(places, faces, held: str, apart: float):
    """``(V,)`` bool, the corners a sheet is held by."""
    import torch

    from ...modules.mesh import clean, topology

    none = torch.zeros(len(places), dtype=torch.bool, device=places.device)
    if held == "nothing":
        return none
    names, spots = clean.position_ids(places)
    edges = topology.edge_topology(names[faces], len(spots))
    rim = torch.unique(edges.edges[edges.boundary].reshape(-1))
    if held == "its top edge":
        tall = spots[:, 1].amax() - spots[:, 1].amin()
        high = spots[:, 1] >= spots[:, 1].amax() - torch.maximum(tall * 0.015, tall.new_tensor(apart * 0.6))
        edge = torch.zeros_like(high)
        edge[rim] = True
        # A shape with no rim up there is held by its topmost part.
        return (high & edge if bool((high & edge).any()) else high)[names]
    # Corners are the far ends of the sheet's rim, seen flat on.
    rim = rim if len(rim) else torch.arange(len(spots), device=places.device)
    centre = spots[rim].mean(0)
    _, _, axes = torch.linalg.svd((spots[rim] - centre).double(), full_matrices=False)
    up = axes[:2][axes[:2, 1].abs().argmax()]
    across = axes[:2][1 - int(axes[:2, 1].abs().argmax())]
    up = up * (1 if float(up[1]) >= 0 else -1)
    flat = torch.stack((((spots - centre).double() @ across), ((spots - centre).double() @ up)), -1)
    flat = flat / flat[rim].abs().amax(0).clamp_min(1e-9)
    found = none
    for side in ((-1, 1), (1, 1), *(((-1, -1), (1, -1)) if held == "every corner" else ())):
        end = rim[(flat[rim] @ flat.new_tensor(side)).argmax()]
        found = found | ((spots - spots[end]).norm(dim=-1) <= apart * 2.2)[names]
    return found


def _played(model, parts: list[int], frames: int, rate: float, animation) -> None:
    """Play the cloth's shapes one after the other, along with the motion it was made to."""
    import torch

    called = animation.name if animation is not None else "cloth"
    tracks = [track for track in model.extras.get("morph_animations") or [] if not set(track.get("parts") or []) & set(parts)]
    values = torch.zeros((frames, frames - 1))
    values[torch.arange(1, frames), torch.arange(frames - 1)] = 1
    tracks.append({"animation": called, "times": torch.arange(frames, dtype=torch.float32) / rate, "values": values, "interpolation": "LINEAR", "parts": list(parts)})
    model.extras["morph_animations"] = tracks
    if animation is not None:
        # What moves the cloth plays first.
        model.animations.sort(key=lambda each: each is not animation)
