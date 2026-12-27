"""Universal Scene Description files written from `scene.Model3D`.

Text layers in metres, Y up. Materials are ``UsdPreviewSurface``, rigs ``UsdSkel``, and ``v`` is flipped to run upwards.
"""

from __future__ import annotations

__all__ = ["NOT_HELD", "RATE", "write"]

import io
import math
import re
import zipfile

import numpy as np
import torch

from ..log import get_logger
from . import textures
from .scene import Model3D, Part, Texture

logger = get_logger("model3d.usd")

#: Moments a second a motion is written with.
RATE = 30.0

#: Copies written as references of their own. More become one point instancer.
REFERENCED = 2000

#: What a material holds that the preview surface has no place for.
NOT_HELD = "corner colours under a texture"

#: Characters replaced in a name.
_UNSAFE = re.compile(r"[^A-Za-z0-9_]+")

#: Where a value repeats at the edge of a texture.
_WRAPS = {"repeat": "repeat", "clamp": "clamp", "mirror": "mirror"}


class _Names:
    """Names USD accepts, no two alike."""

    def __init__(self):
        self.taken: set[str] = set()

    def of(self, text: str, spare: str) -> str:
        """A name made of ``text``, or of ``spare`` where nothing is left of it."""
        name = _UNSAFE.sub("_", str(text or "")).strip("_")[:60] or spare
        name = name if not name[0].isdigit() else f"_{name}"
        made, number = name, 2
        while made in self.taken:
            made, number = f"{name}_{number}", number + 1
        self.taken.add(made)
        return made


def _quoted(text: str) -> str:
    """Text as a string of the file."""
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ") + '"'


def _number(value: float) -> str:
    """A number as briefly as its 32 bits allow."""
    value = float(value)
    return repr(float(np.float32(value)).__round__(7)) if math.isfinite(value) else "0"


def _rows(values) -> str:
    """``[(x, y), ...]`` or ``[x, ...]`` of a tensor."""
    array = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
    if array.dtype.kind in "iu":
        return "[" + ", ".join(map(str, array.reshape(-1).tolist())) + "]"
    array = np.nan_to_num(array.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    texts = np.char.mod("%.7g", array)
    if array.ndim == 1:
        return "[" + ", ".join(texts.tolist()) + "]"
    return "[" + ", ".join("(" + ", ".join(row) + ")" for row in texts.tolist()) + "]"


def _matrix(values) -> str:
    """A matrix the way the file writes it, moves in its last row."""
    rows = values.detach().double().cpu().T.tolist()
    return "( " + ", ".join("(" + ", ".join(f"{value:.9g}" for value in row) + ")" for row in rows) + " )"


class _File:
    """A layer being written and the pictures beside it."""

    def __init__(self, folder: str):
        self.lines: list[str] = []
        self.depth = 0
        self.folder = folder
        self.pictures: dict[str, bytes] = {}
        self.known: dict[int, str] = {}
        self.changed: dict[tuple, Texture] = {}
        self.picture_names = _Names()

    def say(self, line: str) -> None:
        """One line, as deep as the blocks round it."""
        self.lines.append("    " * self.depth + line)

    def block(self, head: str, *about: str) -> None:
        """Start a block, ``about`` going between brackets after its head."""
        self.say(head + (" (" if about else ""))
        if about:
            for line in about:
                self.lines.append("    " * (self.depth + 1) + line)
            self.say(")")
        self.say("{")
        self.depth += 1

    def moments(self, head: str, rows) -> None:
        """A value for every moment."""
        self.say(f"{head}.timeSamples = {{")
        for frame, row in enumerate(rows):
            self.say(f"    {frame}: {_rows(row)},")
        self.say("}")

    def close(self) -> None:
        """End a block."""
        self.depth -= 1
        self.say("}")

    def picture(self, texture: Texture, spare: str) -> str:
        """The path of a texture's file, encoded once."""
        if id(texture) not in self.known:
            data, mime = textures.encode(texture)
            name = self.picture_names.of(texture.name.rsplit(".", 1)[0], spare) + (".jpg" if mime == "image/jpeg" else ".png")
            self.pictures[f"{self.folder}/{name}"] = data
            self.known[id(texture)] = f"{self.folder}/{name}"
        return self.known[id(texture)]


    def tilted(self, texture: Texture, strength: float) -> Texture:
        """A normal map with its strength worked into it."""
        if abs(strength - 1) < 1e-4:
            return texture
        if (id(texture), strength) not in self.changed:
            way = texture.image[..., :3].float() * 2 - 1
            way = torch.nn.functional.normalize(way * way.new_tensor((strength, strength, 1.0)), dim=-1)
            self.changed[id(texture), strength] = Texture(way / 2 + 0.5, texture.name, texture.wrap_s, texture.wrap_t)
        return self.changed[id(texture), strength]


def _shader_picture(out: _File, name: str, path: str, texture: Texture, spare: str, reads: tuple, scale=None, bias=None, colour: bool = False) -> None:
    """A picture as a shader the surface reads."""
    out.block(f'def Shader "{name}"')
    out.say('uniform token info:id = "UsdUVTexture"')
    out.say(f"asset inputs:file = @{out.picture(texture, spare)}@")
    out.say(f"float2 inputs:st.connect = <{path}/st.outputs:result>")
    out.say(f'token inputs:wrapS = "{_WRAPS.get(texture.wrap_s, "repeat")}"')
    out.say(f'token inputs:wrapT = "{_WRAPS.get(texture.wrap_t, "repeat")}"')
    out.say(f'token inputs:sourceColorSpace = "{"sRGB" if colour else "raw"}"')
    if scale is not None:
        out.say(f"float4 inputs:scale = ({', '.join(_number(each) for each in scale)})")
    if bias is not None:
        out.say(f"float4 inputs:bias = ({', '.join(_number(each) for each in bias)})")
    for read, kind in reads:
        out.say(f"{kind} outputs:{read}")
    out.close()


def _material(out: _File, part: Part, name: str, coloured: bool) -> None:
    """A part's material as a preview surface."""
    held, path = part.material, f"/Root/Materials/{name}"
    red, green, blue, alpha = held.base_color
    out.block(f'def Material "{name}"')
    out.say(f"token outputs:surface.connect = <{path}/Surface.outputs:surface>")
    out.block('def Shader "Surface"')
    out.say('uniform token info:id = "UsdPreviewSurface"')
    base, shine = held.base_color_texture, held.metallic_roughness_texture
    glow = held.emissive_texture
    uvs = part.uvs is not None
    if base is not None and uvs:
        out.say(f"color3f inputs:diffuseColor.connect = <{path}/BaseColor.outputs:rgb>")
    elif coloured:
        out.say(f"color3f inputs:diffuseColor.connect = <{path}/CornerColor.outputs:result>")
    else:
        out.say(f"color3f inputs:diffuseColor = ({_number(red)}, {_number(green)}, {_number(blue)})")
    if shine is not None and uvs:
        out.say(f"float inputs:roughness.connect = <{path}/Shine.outputs:g>")
        out.say(f"float inputs:metallic.connect = <{path}/Shine.outputs:b>")
    else:
        out.say(f"float inputs:roughness = {_number(held.roughness)}")
        out.say(f"float inputs:metallic = {_number(held.metallic)}")
    if held.normal_texture is not None and uvs:
        out.say(f"normal3f inputs:normal.connect = <{path}/Normal.outputs:rgb>")
    if held.occlusion_texture is not None and uvs:
        out.say(f"float inputs:occlusion.connect = <{path}/Occlusion.outputs:r>")
    strength = float(held.extras.get("emissive_strength", 1.0) or 1.0)
    if glow is not None and uvs:
        out.say(f"color3f inputs:emissiveColor.connect = <{path}/Glow.outputs:rgb>")
    elif any(held.emissive):
        out.say("color3f inputs:emissiveColor = (" + ", ".join(_number(each * strength) for each in held.emissive) + ")")
    if held.alpha_mode != "OPAQUE":
        if base is not None and uvs and base.image.shape[-1] == 4:
            out.say(f"float inputs:opacity.connect = <{path}/BaseColor.outputs:a>")
        else:
            out.say(f"float inputs:opacity = {_number(alpha)}")
        if held.alpha_mode == "MASK":
            out.say(f"float inputs:opacityThreshold = {_number(max(held.alpha_cutoff, 1e-4))}")
    out.say("token outputs:surface")
    out.close()
    if uvs and held.textures():
        out.block('def Shader "st"')
        out.say('uniform token info:id = "UsdPrimvarReader_float2"')
        out.say('string inputs:varname = "st"')
        out.say("float2 outputs:result")
        out.close()
        if base is not None:
            reads = (("rgb", "float3"), ("a", "float")) if base.image.shape[-1] == 4 else (("rgb", "float3"),)
            _shader_picture(out, "BaseColor", path, base, f"{name}_color", reads, None if (red, green, blue, alpha) == (1, 1, 1, 1) else (red, green, blue, alpha), None, True)
        if shine is not None:
            _shader_picture(out, "Shine", path, shine, f"{name}_shine", (("g", "float"), ("b", "float")), (1, held.roughness, held.metallic, 1))
        if held.normal_texture is not None:
            _shader_picture(out, "Normal", path, out.tilted(held.normal_texture, float(held.normal_scale)), f"{name}_normal", (("rgb", "float3"),), (2, 2, 2, 1), (-1, -1, -1, 0))
        if held.occlusion_texture is not None:
            much = float(held.occlusion_strength)
            _shader_picture(out, "Occlusion", path, held.occlusion_texture, f"{name}_occlusion", (("r", "float"),), (much,) * 3 + (1,), (1 - much,) * 3 + (0,))
        if glow is not None:
            _shader_picture(out, "Glow", path, glow, f"{name}_glow", (("rgb", "float3"),), tuple(each * strength for each in held.emissive) + (1,), None, True)
    if coloured:
        out.block('def Shader "CornerColor"')
        out.say('uniform token info:id = "UsdPrimvarReader_float3"')
        out.say('string inputs:varname = "displayColor"')
        out.say("float3 outputs:result")
        out.close()
    out.close()


def _shapes_at(part: Part, track: dict, times: torch.Tensor):
    """Every moment of a part whose shapes are played one after the other, as ``(places, normals)``."""
    keys, values = track["times"].double().reshape(-1), track["values"].float().reshape(len(track["times"]), -1)
    after = torch.searchsorted(keys, times.double()).clamp(1, max(1, len(keys) - 1))
    before = after - 1
    share = ((times - keys[before]) / (keys[after] - keys[before]).clamp_min(1e-9)).clamp(0, 1).float()
    share = torch.zeros_like(share) if track.get("interpolation") == "STEP" else share
    weights = values[before] + (values[after] - values[before]) * share[:, None]
    morphs = list(part.morphs.values())
    for row in weights:
        places, normals = part.vertices.float(), None if part.normals is None else part.normals.float()
        for index in torch.nonzero(row.abs() > 1e-6).reshape(-1).tolist():
            places = places + morphs[index].positions * row[index]
            if normals is not None and morphs[index].normals is not None:
                normals = normals + morphs[index].normals * row[index]
        yield places, None if normals is None else torch.nn.functional.normalize(normals, dim=-1)


def _mesh(out: _File, part: Part, name: str, material: str, model: Model3D, coloured: bool, played: dict | None, end: int) -> None:
    """A part as a mesh."""
    skinned = model.skeleton is not None and part.joints is not None and part.weights is not None and played is None
    shapes = bool(part.morphs) and played is None and skinned
    schemas = ["MaterialBindingAPI"] + (["SkelBindingAPI"] if skinned or shapes else [])
    out.block(f'def Mesh "{name}"', "prepend apiSchemas = [" + ", ".join(f'"{each}"' for each in schemas) + "]")
    polygons = part.polygons
    out.say(f"uniform bool doubleSided = {1 if part.material.double_sided else 0}")
    low, high = (part.vertices.amin(0), part.vertices.amax(0)) if part.vertex_count else (torch.zeros(3), torch.zeros(3))
    out.say(f"float3[] extent = {_rows(torch.stack((low, high)))}")
    if polygons is not None:
        out.say(f"int[] faceVertexCounts = {_rows(polygons.sizes.long())}")
        out.say(f"int[] faceVertexIndices = {_rows(polygons.indices.long())}")
    else:
        out.say(f"int[] faceVertexCounts = {_rows(torch.full((part.triangle_count,), 3))}")
        out.say(f"int[] faceVertexIndices = {_rows(part.faces.long())}")
    out.say(f"rel material:binding = </Root/Materials/{material}>")
    out.say(f"point3f[] points = {_rows(part.vertices)}")
    if part.normals is not None:
        out.say(f'normal3f[] normals = {_rows(part.normals)} (interpolation = "vertex")')
    if played is not None:
        times = torch.arange(end + 1, dtype=torch.float64) / RATE
        moments = list(_shapes_at(part, played, times))
        for word, pick in (("point3f[] points", 0), ("normal3f[] normals", 1)):
            if moments and moments[0][pick] is not None:
                out.moments(word, [moment[pick] for moment in moments])
    if part.uvs is not None:
        uvs = part.uvs.float().clone()
        uvs[:, 1] = 1 - uvs[:, 1]
        out.say(f'texCoord2f[] primvars:st = {_rows(uvs)} (interpolation = "vertex")')
    if coloured:
        out.say(f'color3f[] primvars:displayColor = {_rows(part.colors[:, :3].float() * part.colors.new_tensor(part.material.base_color[:3]))} (interpolation = "vertex")')
    out.say('uniform token subdivisionScheme = "none"')
    if skinned:
        wide = part.joints.shape[1]
        about = f'(\n        elementSize = {wide}\n        interpolation = "vertex"\n    )'
        out.say(f"int[] primvars:skel:jointIndices = {_rows(part.joints.long())} {about}")
        out.say(f"float[] primvars:skel:jointWeights = {_rows(part.weights.float().reshape(-1))} {about}")
        out.say("matrix4d primvars:skel:geomBindTransform = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1) )")
        out.say("rel skel:skeleton = </Root/Skeleton>")
    if shapes:
        names = _Names()
        targets = [names.of(each, "shape") for each in part.morphs]
        out.say("uniform token[] skel:blendShapes = [" + ", ".join(f'"{name}_{each}"' for each in targets) + "]")
        out.say("rel skel:blendShapeTargets = [" + ", ".join(f"</Root/{name}/{each}>" for each in targets) + "]")
        for each, morph in zip(targets, part.morphs.values()):
            rows = torch.nonzero(morph.positions.abs().amax(-1) > 1e-9).reshape(-1)
            rows = rows if len(rows) else torch.zeros(1, dtype=torch.int64)
            out.block(f'def BlendShape "{each}"')
            out.say(f"uniform vector3f[] offsets = {_rows(morph.positions[rows])}")
            if morph.normals is not None:
                out.say(f"uniform vector3f[] normalOffsets = {_rows(morph.normals[rows])}")
            out.say(f"uniform int[] pointIndices = {_rows(rows)}")
            out.close()
    out.close()


def _copies(out: _File, part: Part, name: str, drawn) -> None:
    """The places a part is drawn at, ``drawn`` writing its mesh where the copies hold it themselves."""
    places = part.instances.double()
    if len(places) <= REFERENCED:
        out.block(f'def Xform "{name}"')
        for number, place in enumerate(places):
            out.block(f'def "copy_{number + 1}"', "instanceable = true", f"prepend references = </Root/Shapes/{name}>")
            out.say(f"matrix4d xformOp:transform = {_matrix(place)}")
            out.say('uniform token[] xformOpOrder = ["xformOp:transform"]')
            out.close()
        out.close()
        return
    from ..character.turns import quaternion_of

    turn = places[:, :3, :3]
    size = turn.norm(dim=1)
    flipped = torch.linalg.det(turn) < 0
    size[flipped, 0] *= -1
    turns = quaternion_of(turn / size[:, None])
    out.block(f'def PointInstancer "{name}"')
    out.say(f"rel prototypes = </Root/{name}/Shape>")
    out.say(f"int[] protoIndices = {_rows(torch.zeros(len(places), dtype=torch.int64))}")
    out.say(f"point3f[] positions = {_rows(places[:, :3, 3])}")
    out.say(f"quath[] orientations = {_rows(turns[:, [3, 0, 1, 2]])}")
    out.say(f"float3[] scales = {_rows(size)}")
    out.block('def Xform "Shape"')
    drawn()
    out.close()
    out.close()


def _skeleton(out: _File, model: Model3D, clips: list, end: int, shapes: list) -> None:
    """The bones, and each motion they have."""
    from ..character.motion import frames_at
    from ..character.turns import quaternion_of

    bones = model.skeleton
    names, paths = _Names(), []
    for name, parent in zip(bones.names, bones.parents.tolist()):
        own = names.of(name, "bone")
        paths.append(own if parent < 0 else f"{paths[parent]}/{own}")
    joints = "[" + ", ".join(f'"{path}"' for path in paths) + "]"
    out.block('def Skeleton "Skeleton"', *(['prepend apiSchemas = ["SkelBindingAPI"]'] if clips else []))
    out.say(f"uniform token[] joints = {joints}")
    out.say("uniform matrix4d[] bindTransforms = [" + ", ".join(_matrix(each) for each in torch.linalg.inv(bones.inverse_bind.double())) + "]")
    out.say("uniform matrix4d[] restTransforms = [" + ", ".join(_matrix(each) for each in bones.local_rest()) + "]")
    if clips:
        out.say(f"rel skel:animationSource = </Root/Skeleton/{clips[0][0]}>")
    for name, clip, frames in clips:
        out.block(f'def SkelAnimation "{name}"')
        out.say(f"uniform token[] joints = {joints}")
        times = torch.arange(frames + 1, dtype=torch.float64) / RATE
        turns, places = frames_at(bones, clip, times)
        sizes = bones.rest[:, :3, :3].double().norm(dim=1).expand(len(times), -1, -1)
        moves, spins, scales = [], [], []
        for joint, parent in enumerate(bones.parents.tolist()):
            whole = torch.eye(4, dtype=torch.float64).repeat(len(times), 1, 1)
            whole[:, :3, :3], whole[:, :3, 3] = _turn(turns[:, joint]) * sizes[:, joint, None], places[:, joint]
            if parent >= 0:
                above = torch.eye(4, dtype=torch.float64).repeat(len(times), 1, 1)
                above[:, :3, :3], above[:, :3, 3] = _turn(turns[:, parent]) * sizes[:, parent, None], places[:, parent]
                whole = torch.linalg.inv(above) @ whole
            size = whole[:, :3, :3].norm(dim=1)
            moves.append(whole[:, :3, 3])
            scales.append(size)
            spins.append(quaternion_of(whole[:, :3, :3] / size[:, None])[:, [3, 0, 1, 2]])
        moves, spins, scales = (torch.stack(each, 1) for each in (moves, spins, scales))
        for word, values in (("quatf[] rotations", spins), ("half3[] scales", scales), ("float3[] translations", moves)):
            still = bool((values - values[:1]).abs().amax() < 1e-7)
            if still:
                out.say(f"{word} = {_rows(values[0])}")
                continue
            out.moments(word, values)
        if shapes:
            _weights(out, model, clip, shapes, times)
        out.close()
    out.close()


def _turn(turns: torch.Tensor) -> torch.Tensor:
    """``(T, 3, 3)`` of quaternions."""
    from ..character.turns import matrix_of

    return matrix_of(turns)


def _weights(out: _File, model: Model3D, clip, shapes: list, times: torch.Tensor) -> None:
    """How far each shape key is in at every moment."""
    names, columns = [], []
    for index, name, targets in shapes:
        track = next((each for each in model.extras.get("morph_animations") or [] if each.get("animation") == clip.name and index in (each.get("parts") or [])), None)
        rest = model.parts[index].extras.get("morph_weights") or [0.0] * len(targets)
        names += [f"{name}_{target}" for target in targets]
        if track is None:
            columns.append(torch.tensor(rest, dtype=torch.float32).expand(len(times), -1))
            continue
        keys, values = track["times"].double().reshape(-1), track["values"].float().reshape(len(track["times"]), -1)
        after = torch.searchsorted(keys, times).clamp(1, max(1, len(keys) - 1))
        share = ((times - keys[after - 1]) / (keys[after] - keys[after - 1]).clamp_min(1e-9)).clamp(0, 1).float()
        columns.append(values[after - 1] + (values[after] - values[after - 1]) * share[:, None])
    values = torch.cat(columns, -1)
    out.say("uniform token[] blendShapes = [" + ", ".join(f'"{name}"' for name in names) + "]")
    out.moments("float[] blendShapeWeights", values)


def _layer(model: Model3D, folder: str) -> tuple[str, dict[str, bytes]]:
    """The text of the layer, and the pictures it names."""
    out = _File(folder)
    names, materials = _Names(), _Names()
    names.taken |= {"Materials", "Shapes", "Skeleton"}
    tracks = [each for each in model.extras.get("morph_animations") or [] if isinstance(each.get("times"), torch.Tensor) and each["times"].numel()]
    first = next((clip.name for clip in model.animations if clip.channels), tracks[0].get("animation") if tracks else None)
    lengths = {}
    for clip in model.animations:
        if clip.channels:
            lengths[clip.name] = max([float(each.times.max()) for each in clip.channels if each.times.numel()], default=0.0)
    for track in tracks:
        lengths[track.get("animation")] = max(lengths.get(track.get("animation"), 0.0), float(track["times"].max()))
    end = max(0, round(lengths.get(first, 0.0) * RATE)) if first is not None else 0
    clip_names = _Names()
    clips = [(clip_names.of(clip.name, "motion"), clip, max(0, round(lengths[clip.name] * RATE))) for clip in model.animations if clip.channels] if model.skeleton is not None else []
    title = str(model.meta.get("title") or "")
    head = ['defaultPrim = "Root"', "metersPerUnit = 1", 'upAxis = "Y"']
    if end:
        head += ["startTimeCode = 0", f"endTimeCode = {end}", f"timeCodesPerSecond = {RATE:g}", f"framesPerSecond = {RATE:g}"]
    if title:
        head.append(f"doc = {_quoted(title)}")
    out.lines += ["#usda 1.0", "(", *("    " + line for line in head), ")", ""]
    out.block(f'def {"SkelRoot" if model.skeleton is not None else "Xform"} "Root"', 'kind = "component"')
    drawn, used, shapes = {}, [], []
    out.block('def Scope "Materials"')
    for index, part in enumerate(model.parts):
        coloured = part.colors is not None and (part.material.base_color_texture is None or part.uvs is None)
        key = id(part.material), part.uvs is not None, coloured
        if key not in drawn:
            drawn[key] = materials.of(part.material.name, "material")
            _material(out, part, drawn[key], coloured)
        used.append((drawn[key], coloured))
    out.close()
    named = [names.of(part.name, f"part_{index + 1}") for index, part in enumerate(model.parts)]
    if any(part.instances is not None and len(part.instances) <= REFERENCED for part in model.parts):
        out.block('def Scope "Shapes"')
        for part, name, (material, coloured) in zip(model.parts, named, used):
            if part.instances is not None and len(part.instances) <= REFERENCED:
                out.block(f'class Xform "{name}"')
                _mesh(out, part, "Mesh", material, model, coloured, None, end)
                out.close()
        out.close()
    for index, (part, name, (material, coloured)) in enumerate(zip(model.parts, named, used)):
        if part.instances is not None:
            _copies(out, part, name, lambda: _mesh(out, part, "Mesh", material, model, coloured, None, end))
            continue
        skinned = model.skeleton is not None and part.joints is not None and part.weights is not None
        played = None if skinned or not part.morphs else next((each for each in tracks if each.get("animation") == first and index in (each.get("parts") or [])), None)
        _mesh(out, part, name, material, model, coloured, played, end)
        if part.morphs and played is None and skinned:
            targets = _Names()
            shapes.append((index, name, [targets.of(each, "shape") for each in part.morphs]))
    if model.skeleton is not None:
        _skeleton(out, model, clips, end, shapes)
    out.close()
    return "\n".join(out.lines) + "\n", out.pictures


def write(model: Model3D, stem: str, packed: bool) -> dict[str, bytes]:
    """A model as USD.

    Args:
        model: The model.
        stem: Name of the files without extension.
        packed: One ``.usdz`` with its textures inside, or a ``.usda`` with them in a folder beside it.

    Returns:
        ``{file name: bytes}``, the model file first.
    """
    text, pictures = _layer(model, "textures" if packed else f"{stem}_textures")
    layer = text.encode("utf-8")
    if not packed:
        return {f"{stem}.usda": layer, **pictures}
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w", zipfile.ZIP_STORED) as archive:
        for name, data in ((f"{stem}.usda", layer), *pictures.items()):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            # Every file's data begins at a multiple of 64 bytes, which the format asks for.
            begin = held.tell() + 30 + len(name.encode("utf-8"))
            spare = -(begin + 4) % 64
            info.extra = b"\x86\x19" + spare.to_bytes(2, "little") + bytes(spare)
            archive.writestr(info, data)
    return {f"{stem}.usdz": held.getvalue()}
