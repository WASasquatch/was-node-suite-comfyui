"""Marigold v2 and Comfy Tatami dense prediction, taken in one sampler step.

The caller brings the transformer, adapter, decoder and prompt embedding. This holds the step
that turns a picture into a map, and the reading of it.
"""

from __future__ import annotations

__all__ = [
    "ALREADY_APPLIED",
    "AUTOMATIC",
    "MODEL_NAME",
    "MULTIPLE",
    "READINGS",
    "Reading",
    "TATAMI",
    "adapted",
    "adapters",
    "albedo",
    "conditioning",
    "decoder",
    "decoders",
    "depth",
    "embeddings",
    "grey",
    "height",
    "normals",
    "published",
    "published_adapter",
    "published_decoder",
    "predict",
    "read",
]

from dataclasses import dataclass

import torch

from .. import log

logger = log.get_logger("model.marigold_v2")

#: What the model menu calls Marigold v2.
MODEL_NAME = "Marigold v2"

#: What the model menu calls Comfy Tatami.
TATAMI = "Comfy Tatami"


@dataclass(frozen=True)
class Reading:
    """One map a model reads off a picture, and the files it is read with.

    Attributes:
        model: The model menu's name for the model.
        map: What the map is called in a message.
        adapter: Stem its adapter's file name starts with.
        file: File name its adapter is published under.
        task: The Marigold v2 map whose decoder and prompt embedding it is read with.
        answer: The way :func:`read` turns the decoded picture into the map.
        page: Where its files are published.
        timestep: Where on the flow the step is taken.
    """

    model: str
    map: str
    adapter: str
    file: str
    task: str
    answer: str
    page: str
    timestep: float


def _marigold(task: str, file: str) -> Reading:
    """A map Marigold v2 reads.

    Args:
        task: ``depth``, ``normals`` or ``albedo``.
        file: File name its adapter is published under.
    """
    return Reading(
        MODEL_NAME, task, f"marigold_v2_{task}", file, task, task,
        "https://huggingface.co/Comfy-Org/marigold-v2-0", 499.0 / 1000.0,
    )


def _tatami(name: str, stem: str, task: str, answer: str) -> Reading:
    """A material map Comfy Tatami reads.

    Args:
        name: What the map is called in a message.
        stem: Last part of its adapter's file name.
        task: The Marigold v2 map whose decoder and prompt embedding it is read with.
        answer: The way :func:`read` turns the decoded picture into the map.
    """
    return Reading(
        TATAMI, name, f"comfy_tatami_{stem}", f"comfy_tatami_{stem}.safetensors", task, answer,
        "https://huggingface.co/Comfy-Org/Comfy-Tatami", 0.5,
    )


#: Model menu name -> the preprocessors it answers, each against the map it reads for it.
READINGS: dict[str, dict[str, Reading]] = {
    MODEL_NAME: {
        "depth_map": _marigold("depth", "marigold_v2_depth_log_stage2.safetensors"),
        "normal_map": _marigold("normals", "marigold_v2_normals.safetensors"),
        "albedo": _marigold("albedo", "marigold_v2_albedo.safetensors"),
    },
    TATAMI: {
        "normal_map": _tatami("normals", "normal", "normals", "normals"),
        "albedo": _tatami("albedo", "basecolor", "albedo", "albedo"),
        "roughness": _tatami("roughness", "roughness", "albedo", "grey"),
        "height_map": _tatami("height", "height", "depth", "height"),
        "ambient_occlusion": _tatami("ambient occlusion", "ao", "depth", "grey"),
    },
}

#: Pixels a latent sample covers, times the pair of samples a token carries.
MULTIPLE = 16

#: Narrowest range that is stretched.
EPSILON = 1e-6

#: Key a saved prompt embedding is stored under.
_TENSOR = "conditioning"

#: The name a task's prompt embedding is published under.
_PUBLISHED = "marigold_v2_{}_conditioning"

#: The prefix a task's decoder is published under.
_DECODER = "marigold_v2_{}"

#: Task -> the file name its decoder is published under.
_DECODER_FILES = {
    "depth": "marigold_v2_depth_log_stage2_vae.safetensors",
    "normals": "marigold_v2_normals_vae.safetensors",
    "albedo": "marigold_v2_albedo_vae.safetensors",
}

#: Share of red, green and blue in a grey reading.
_GREY = (0.299, 0.587, 0.114)

#: The menu entry naming the file the map publishes.
AUTOMATIC = "auto"

#: The adapter menu entry naming a model that carries one already.
ALREADY_APPLIED = "already on the model"

#: What a sigma is multiplied by to read it as a timestep.
_MULTIPLIER = 1.0


def embeddings() -> list[str]:
    """Every file ComfyUI's embeddings folder offers.

    Returns:
        :data:`AUTOMATIC` first, then the file names. Just :data:`AUTOMATIC` outside ComfyUI.
    """
    try:
        import folder_paths

        return [AUTOMATIC, *folder_paths.get_filename_list("embeddings")]
    except Exception as error:
        logger.debug("the embeddings folder could not be read: %s", error)
        return [AUTOMATIC]


def adapters() -> list[str]:
    """Every file ComfyUI's loras folder offers.

    Returns:
        :data:`AUTOMATIC` and :data:`ALREADY_APPLIED` first, then the file names.
    """
    try:
        import folder_paths

        return [AUTOMATIC, ALREADY_APPLIED, *folder_paths.get_filename_list("loras")]
    except Exception as error:
        logger.debug("the loras folder could not be read: %s", error)
        return [AUTOMATIC, ALREADY_APPLIED]


def published_adapter(reading: Reading) -> str:
    """The adapter file one map is published under, where the folder holds one.

    Args:
        reading: The map being read.

    Returns:
        The file name, or an empty string where nothing there matches.
    """
    wanted = reading.adapter
    for name in adapters():
        stem = name.rsplit(".", 1)[0].replace("\\", "/").rsplit("/", 1)[-1]
        if stem == wanted or stem.startswith(wanted + "_"):
            return name
    return ""


def adapted(model, name: str, reading: Reading):
    """The model carrying one map's adapter.

    Args:
        model: The ``MODEL`` wired in.
        name: A file the loras folder offers, :data:`AUTOMATIC`, or
            :data:`ALREADY_APPLIED` to use the model as it arrived.
        reading: The map being read.

    Returns:
        A patched clone, or the model itself where it already carries its adapter.

    Raises:
        ValueError: Nothing is picked and nothing matches, or the name names nothing there.
    """
    import comfy.sd
    import comfy.utils
    import folder_paths

    picked = (name or "").strip()
    if picked == ALREADY_APPLIED:
        return model
    chosen = published_adapter(reading) if picked in ("", AUTOMATIC) else picked
    if not chosen:
        raise ValueError(
            f"{reading.model} found no adapter for {reading.map}.\n"
            f"  Download {reading.file} from {reading.page}, put it in ComfyUI/models/loras "
            f"and reload the page,\n"
            f"  pick one in adapter_name, or choose '{ALREADY_APPLIED}' where the "
            f"model already carries it."
        )
    path = folder_paths.get_full_path("loras", chosen)
    if not path:
        raise ValueError(
            f"ComfyUI's loras folder holds no {chosen!r}. Reload the page after putting "
            f"it there."
        )
    patched, _ = comfy.sd.load_lora_for_models(
        model, None, comfy.utils.load_torch_file(path, safe_load=True), 1.0, 0.0
    )
    logger.debug("%s applied %s for %s", reading.model, chosen, reading.map)
    return patched


def decoders() -> list[str]:
    """Every file ComfyUI's vae folder offers.

    Returns:
        :data:`AUTOMATIC` first, then the file names.
    """
    try:
        import folder_paths

        return [AUTOMATIC, *folder_paths.get_filename_list("vae")]
    except Exception as error:
        logger.debug("the vae folder could not be read: %s", error)
        return [AUTOMATIC]


def published_decoder(reading: Reading) -> str:
    """The decoder file one map is read through, where the folder holds one.

    Args:
        reading: The map being read.

    Returns:
        The file name, or an empty string where nothing there matches.
    """
    wanted = _DECODER.format(reading.task)
    for name in decoders():
        stem = name.rsplit(".", 1)[0].replace("\\", "/").rsplit("/", 1)[-1]
        if stem.startswith(wanted):
            return name
    return ""


def decoder(name: str, reading: Reading):
    """The decoder one map is read through.

    Args:
        name: A file the vae folder offers, or :data:`AUTOMATIC` for the map's own.
        reading: The map being read.

    Returns:
        A loaded ``VAE``.

    Raises:
        ValueError: Nothing is picked and nothing matches, or the name names nothing there.
    """
    import comfy.sd
    import comfy.utils
    import folder_paths

    picked = (name or "").strip()
    chosen = published_decoder(reading) if picked in ("", AUTOMATIC) else picked
    if not chosen:
        raise ValueError(
            f"{reading.model} found no decoder for {reading.map}.\n"
            f"  Download {_DECODER_FILES[reading.task]} from {reading.page}, put it in "
            f"ComfyUI/models/vae and reload the page,\n"
            f"  pick one in vae_name, or wire a Load VAE into the vae socket."
        )
    path = folder_paths.get_full_path("vae", chosen)
    if not path:
        raise ValueError(
            f"ComfyUI's vae folder holds no {chosen!r}. Reload the page after putting it "
            f"there."
        )
    logger.debug("%s read %s for %s", reading.model, chosen, reading.map)
    return comfy.sd.VAE(sd=comfy.utils.load_torch_file(path, safe_load=True))


def published(reading: Reading) -> str:
    """The embedding file one map is conditioned on, where the folder holds it.

    Args:
        reading: The map being read.

    Returns:
        The file name, or an empty string where nothing there matches.
    """
    wanted = _PUBLISHED.format(reading.task)
    for name in embeddings():
        stem = name.rsplit(".", 1)[0].replace("\\", "/").rsplit("/", 1)[-1]
        if stem == wanted:
            return name
    return ""


def conditioning(name: str, reading: Reading):
    """A saved prompt embedding from ComfyUI's embeddings folder.

    Args:
        name: A file name the folder offers, or :data:`AUTOMATIC` for the map's own.
        reading: The map being read.

    Returns:
        A ``(1, tokens, width)`` embedding.

    Raises:
        ValueError: Nothing is picked and nothing matches, the name names nothing there, or
            the file holds no embedding.
    """
    import comfy.utils
    import folder_paths

    picked = (name or "").strip()
    chosen = published(reading) if picked in ("", AUTOMATIC) else picked
    if not chosen:
        raise ValueError(
            f"{reading.model} found no prompt embedding for {reading.map}.\n"
            f"  Download {_PUBLISHED.format(reading.task)}.safetensors from {reading.page}, "
            f"put it in ComfyUI/models/embeddings and reload the page,\n"
            f"  or pick one in conditioning_name."
        )
    path = folder_paths.get_full_path("embeddings", chosen)
    if not path:
        raise ValueError(
            f"ComfyUI's embeddings folder holds no {chosen!r}. Reload the page after "
            f"putting it there."
        )
    held = comfy.utils.load_torch_file(path, safe_load=True)
    if _TENSOR not in held:
        raise ValueError(
            f"{chosen!r} holds no {_TENSOR!r} tensor, so it is not a prompt embedding. "
            f"Pick one of the marigold_v2 conditioning files."
        )
    return held[_TENSOR]


def _velocity(model):
    """A clone of the model whose one step runs from the picture toward the map.

    Args:
        model: The ``MODEL`` wired in.

    Returns:
        A clone. The original is left alone.
    """
    import comfy.model_sampling

    class _Sampling(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
        """A flow whose prediction is the distance from the picture to the map."""

        def calculate_denoised(self, sigma, model_output, model_input):
            return model_input - model_output

        def noise_scaling(self, sigma, noise, latent_image, max_denoise=False):
            return latent_image

        def inverse_noise_scaling(self, sigma, latent):
            return latent

    patched = model.clone()
    sampling = _Sampling(model.model.model_config)
    sampling.set_parameters(shift=1.0, multiplier=_MULTIPLIER)
    patched.add_object_patch("model_sampling", sampling)
    return patched


def depth(frame, per_frame: bool = False):
    """A decoded prediction as a depth map, near bright and far dark.

    Args:
        frame: ``(batch, height, width, 3)`` as the decoder answered it.
        per_frame: Stretch each frame over its own range rather than the batch's.

    Returns:
        ``(batch, height, width, 3)`` on a 0 to 1 scale.
    """
    held = frame.mean(dim=-1, keepdim=True)
    dims = (1, 2, 3) if per_frame else (0, 1, 2, 3)
    low = held.amin(dim=dims, keepdim=True)
    high = held.amax(dim=dims, keepdim=True)
    # Stretched over the range, and turned over.
    return ((high - held) / (high - low).clamp(min=EPSILON)).repeat(1, 1, 1, 3)


def normals(frame):
    """A decoded prediction as unit surface normals.

    Args:
        frame: ``(batch, height, width, 3)`` as the decoder answered it.

    Returns:
        ``(batch, height, width, 3)`` on a 0 to 1 scale, each pixel a unit vector.
    """
    vectors = frame * 2.0 - 1.0
    length = vectors.pow(2).sum(dim=-1, keepdim=True).sqrt().clamp(min=EPSILON)
    return ((vectors / length) + 1.0) * 0.5


def albedo(frame, picture_codes: bool = True):
    """A decoded prediction as albedo.

    Args:
        frame: ``(batch, height, width, 3)`` as the decoder answered it, linear light.
        picture_codes: Answer picture codes rather than the linear light it arrived as.

    Returns:
        ``(batch, height, width, 3)`` on a 0 to 1 scale.
    """
    held = frame.clamp(0.0, 1.0)
    if not picture_codes:
        return held
    high = 1.055 * held.clamp(min=0.0031308) ** (1.0 / 2.4) - 0.055
    return torch.where(held <= 0.0031308, held * 12.92, high)


def height(frame):
    """A decoded prediction as a height map, each frame stretched from its lowest point to its highest.

    Args:
        frame: ``(batch, height, width, 3)`` as the decoder answered it.

    Returns:
        ``(batch, height, width, 3)`` on a 0 to 1 scale, high bright and low dark.
    """
    return depth(frame, per_frame=True)


def grey(frame):
    """A decoded prediction as one grey value a pixel, unchanged in level.

    Args:
        frame: ``(batch, height, width, 3)`` as the decoder answered it.

    Returns:
        ``(batch, height, width, 3)`` on a 0 to 1 scale, the three channels equal.
    """
    weights = torch.tensor(_GREY, dtype=frame.dtype, device=frame.device)
    return (frame[..., :3] * weights).sum(dim=-1, keepdim=True).clamp(0.0, 1.0).repeat(1, 1, 1, 3)


def read(frame, reading: Reading):
    """The map a decoded prediction holds.

    Args:
        frame: ``(batch, height, width, 3)`` as the decoder answered it.
        reading: The map being read.

    Returns:
        ``(batch, height, width, 3)`` on a 0 to 1 scale.
    """
    answers = {
        "depth": depth, "normals": normals, "albedo": albedo, "height": height, "grey": grey,
    }
    return answers[reading.answer](frame)


def predict(model, vae, image, prompt, timestep: float):
    """Read one map off a picture, in a single sampler step.

    Args:
        model: A ``MODEL`` carrying the transformer and the map's adapter.
        vae: The ``VAE`` holding the map's decoder.
        image: ``(batch, height, width, 3)`` picture codes.
        prompt: The ``(1, tokens, width)`` embedding the map is conditioned on.
        timestep: Where on the flow the step is taken, 0 to 1.

    Returns:
        ``(batch, height, width, 3)`` as the decoder answered it, before any map is read
        out of it.
    """
    import comfy.sample
    import comfy.samplers

    patched = _velocity(model)
    sampler = comfy.samplers.sampler_object("euler")
    sigmas = torch.tensor([timestep, 0.0], dtype=torch.float32)
    context = [[prompt, {}]]

    answers = []
    with torch.no_grad():
        # Each frame is a single still. The decoder and the transformer take turns once a clip.
        latents = [vae.encode(image[index : index + 1]) for index in range(int(image.shape[0]))]
        answered = [
            comfy.sample.sample_custom(
                patched,
                torch.zeros_like(latent),
                1.0,
                sampler,
                sigmas,
                context,
                context,
                latent,
                disable_pbar=True,
            )
            for latent in latents
        ]
        for latent in answered:
            decoded = vae.decode(latent)
            while decoded.ndim > 4:
                decoded = decoded[:, 0]
            answers.append(decoded)

    stacked = torch.cat(answers, dim=0)
    logger.debug("read %d frame(s) into %s", int(image.shape[0]), tuple(stacked.shape))
    return stacked
