"""A tube or profile drawn along a path."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, MODEL_3D, SHAPES

#: How the ends close, in the order the menu lists them.
ENDS = ("round", "flat", "open")

#: Triangles one sweep may make.
MOST = 20_000_000


class MeshSweep(io.ComfyNode):
    """Draw a profile along lines, tapering and twisting."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshSweep",
            display_name="Mesh Sweep",
            search_aliases=["WASMeshSweep", "Mesh Sweep", "tube", "pipe along path", "rope", "cable", "horn", "handle", "spring", "coil",
                            "moulding", "frame", "curve to mesh", "loft"],
            category="WAS Suite/3D/Build",
            description=(
                "Draw a round or shaped profile along any line to make handles, horns, cables, ropes, springs, mouldings and frames. "
                "It can taper, twist and leave the canvas towards the viewer along the way."
            ),
            inputs=[
                SHAPES.Input("path", tooltip="The line it follows: Procedural Path, the outline of a shape or text, joined points or contour lines. Every line gets a tube of its own."),
                io.MultiType.Input("profile", [SHAPES, io.Mask], optional=True,
                                   tooltip="What is drawn along it, around the middle of the canvas, as a star or a closed path. Away from the middle it circles the path when twisted, as a spring. Unwired = round."),
                io.MultiType.Input(
                    io.Float.Input("thickness", default=0.03, min=0.0, max=10.0, step=0.001), [FIELD],
                    tooltip="How far the profile reaches from the path, as a share of the canvas height: `0.03` = a tube 0.06 across. Takes a field: Procedural Attribute `along` runs 0 to 1 down the path."),
                io.Float.Input("taper", default=1.0, min=0.0, max=10.0, step=0.01, tooltip="Its thickness at the end, against the start: `1` = even; `0` = a point, as a horn; `2` = a trumpet."),
                io.MultiType.Input(
                    io.Float.Input("twist", default=0.0, min=-1000.0, max=1000.0, step=0.1), [FIELD],
                    tooltip="Turns the profile makes along the way: `0` = none; `3` = a twisted bar; `20` with a profile off the middle = a spring. Takes a field, in turns at each place."),
                io.MultiType.Input(
                    io.Float.Input("lift", default=0.0, min=-100.0, max=100.0, step=0.01), [FIELD],
                    tooltip="How far the path stands off the canvas towards the viewer, as a share of its height. A field bends it in depth: `along` times `0.5` = leans out towards its end."),
                io.Combo.Input("ends", options=list(ENDS), default="round", tooltip="`round` = domes; `flat` = cut square; `open` = a pipe you can see into, which Mesh Boolean cannot use. A closed path has none."),
                io.Float.Input("height", default=0.0, min=0.0, max=1000.0, step=0.01, tooltip="How tall the model is, in metres; `0` = one metre for each canvas height."),
                io.String.Input("color", default="#c8c8c8", tooltip="Its colour, as `#c0a060` or `orange`."),
                io.Float.Input("roughness", default=0.6, min=0.0, max=1.0, step=0.01, tooltip="How it shines: `0.1` = polished; `0.6` = satin; `1` = chalk."),
                io.Float.Input("metal", default=0.0, min=0.0, max=1.0, step=0.01, tooltip="What it is: `0` = stone, wood, plastic or skin; `1` = bare metal."),
                io.Int.Input("sides", default=24, min=3, max=512, step=1, advanced=True, tooltip="Pieces round the tube when no profile is wired: `4` = a square bar; `24` = round."),
                io.Int.Input("steps", default=128, min=1, max=8192, step=1, advanced=True, tooltip="Pieces along each path at least: `128` = smooth; `1024` = many twists. The places of a drawn path are kept as well."),
                io.Float.Input("crease_angle", default=40.0, min=0.0, max=180.0, step=1.0, advanced=True, tooltip="Turns of the profile sharper than this many degrees stay sharp edges: `40` = smooth rounds and crisp corners."),
                io.Int.Input("detail", default=512, min=64, max=8192, step=64, advanced=True, tooltip="Steps a filled shape or mask is followed at along its longest side: `512` = smooth curves; `2048` = fine lettering."),
                io.Float.Input("reach", default=4.0, min=0.5, max=50.0, step=0.5, advanced=True, tooltip="Canvas heights from the middle searched for filled shapes: `4` = far beyond the canvas."),
                io.String.Input("name", default="sweep", advanced=True, tooltip="What the part is called in the model, such as `handle`."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The model, for the mesh nodes, 3D Model Save and Three Load Model."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model."),
                io.String.Output("report", tooltip="Its paths, size, triangles, whether it is closed, and the time taken."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, path, profile=None, thickness=0.03, taper=1.0, twist=0.0, lift=0.0, ends="round", height=0.0, color="#c8c8c8",
                roughness=0.6, metal=0.0, sides=24, steps=128, crease_angle=40.0, detail=512, reach=4.0, name="sweep") -> io.NodeOutput:
        """Read the lines and the profile, then draw one along the others.

        Raises:
            ValueError: There is no line, the profile is empty, or it asks for too many triangles.
        """
        import math
        import time

        import torch

        from ...modules.interface.progress import progress_bar
        from ...modules.mesh import build, turned
        from ...modules.model3d import made
        from ...modules.model3d.scene import Model3D
        from ...modules.procedural import core, outlines

        began = time.perf_counter()
        if ends not in ENDS:
            raise ValueError(f"`{str(ends)[:40]}` is not one of {', '.join(ENDS)}")
        run = made.working_run()
        with torch.inference_mode():
            lines = [(line.clone(), closed) for line, closed in outlines.curves(path, int(detail), float(reach), run)]
            if profile is None:
                turn = torch.arange(int(sides), dtype=torch.float64) * (2 * math.pi / int(sides)) + math.pi / int(sides)
                rings = [torch.stack((turn.cos(), turn.sin()), -1)]
            else:
                rings = [ring.clone() for outer, holes in outlines.pieces(profile, int(detail), float(reach), 0.0, run) for ring in (outer, *holes)]
                rings = [ring / float(torch.cat(rings).norm(dim=-1).max()) for ring in rings]
        corners = sum(len(ring) for ring in rings)
        asked = 2 * corners * sum(max(int(steps), len(line)) for line, _ in lines)
        if asked > MOST:
            raise ValueError(f"{len(lines):,} paths with this profile ask for about {asked / 1e6:,.0f} million triangles, over the "
                             f"{MOST / 1e6:,.0f} million allowed. Lower `steps`, `sides` or `detail`, or give it fewer lines")

        def along(value, places):
            """A control's numbers at shares of the way down one path."""
            field = core.as_field(value)

            def read(share):
                spots = places(share).to(run.device, torch.float32)
                spots = torch.stack((spots[:, 0] + run.aspect / 2, 0.5 - spots[:, 1]), -1)
                place = core.Place(run, spots, 1 / run.height, attrs={"along": share.to(run.device, torch.float32)[:, None]})
                with torch.inference_mode():
                    held = field.at(place, core.VALUE)[..., 0].expand(len(share)).cpu()
                return held.clone().double()

            return read

        bar = progress_bar(len(lines))
        solids = []
        for line, closed in lines:
            shares = turned.lengths(line, closed)
            total = float(shares[-1])

            def spot(share, line=line, closed=closed, shares=shares, total=total):
                held = torch.cat((line, line[:1])) if closed else line
                at = (share.clamp(0, 1) * total).to(shares.dtype)
                index = torch.searchsorted(shares, at.contiguous(), right=True).clamp(1, len(shares) - 1)
                part = ((at - shares[index - 1]) / (shares[index] - shares[index - 1]).clamp_min(1e-12))[:, None]
                return held[index - 1] + (held[index] - held[index - 1]) * part

            size, turns, off = (along(value, spot) for value in (thickness, twist, lift))
            shaped = size if taper == 1.0 or closed else (lambda share, size=size: size(share) * (1 + (float(taper) - 1) * share))
            number = isinstance(twist, (int, float))
            whole = round(float(twist)) if number and closed else twist
            spun = None if number and not whole else ((lambda share, whole=whole: share * float(whole)) if number else turns)
            line = turned.spaced(line, closed, int(steps))
            share = turned.lengths(line, closed)[:len(line)] / max(total, 1e-12)
            line = torch.cat((line, off(share)[:, None]), -1)
            solids.append(turned.swept(line, closed, rings, shaped, spun, 1, ends, float(crease_angle)))
            run.halt()
            bar.update(1)
        built = build.joined(solids) if len(solids) > 1 else solids[0]
        if not len(built.faces):
            raise ValueError("the sweep has no thickness anywhere. Raise `thickness`")
        built = built.moved(made.grown(built.places, height))
        name = made.named(name, "sweep")
        gaps = build.ends(built)
        size = " x ".join(f"{each:.3g}" for each in (built.places.amax(0) - built.places.amin(0)).tolist())
        said = (f"{len(lines)} path{'s' if len(lines) != 1 else ''}, {len(built.faces):,} triangles, {size} m, "
                f"{'closed' if not gaps else 'open'}")
        model = Model3D(parts=[build.part(built, name, made.surface(name, color, roughness, metal))])
        return made.answer(cls, model, "Mesh Sweep", said, time.perf_counter() - began, counts={"paths": len(lines), "open edges": gaps})
