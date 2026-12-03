"""
Latent translation with Steppe translators: latents of one VAE (source latent space) are turned into the latents of
the same image for another VAE (target latent space), decoded directly by the target VAE. Source latents are
normalized, padded to the window grid, translated by the residual flow over a linear base (Euler steps with
classifier free guidance on the high frequency feature) or in one step by a distilled student, cropped and
denormalized into the target layout.

Released translators: MiniMax-H3-Image -> FLUX.2. New translators add a network to `TRANSLATOR_NETWORKS` (keyed by
the target latent space) and recommended sampler settings to `RECOMMENDED_SAMPLERS`.

    translator = load_translator_file("steppe_h3_to_flux_2_200M_1step.safetensors")
    translator.model.to("cuda")
    flux_latents = translator.translate(h3_latents, TranslateSettings())  # [B, 24, 1, h, w] -> [B, 128, h, w]
"""

from dataclasses import dataclass, replace
from typing import Callable

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file

from .flux_transformer import WINDOW_SIZE, parse_config
from .latent_spaces import LatentSpace, get_latent_space
from .model import KIND_SINGLE_STEP, ModelInfo, parse_model_info, read_metadata
from .translator_transformer import FLOAT32_BUFFERS, SCALE, SteppeFluxTranslator

TranslatorNetwork = SteppeFluxTranslator

NOISE_SCALE = 1.0
STUDENT_SIGMA = 1.0
# (source latent space, target latent space) -> recommended (steps, shift) of the multi step flow models
RECOMMENDED_SAMPLERS = {("h3_image", "flux_2"): (30, 2.0)}


@dataclass(frozen=True)
class TranslateSettings:
    """
    hff: high frequency feature (sharpness, [0...1]) of the target image; None = null embedding (default, the
        translators were benchmarked without hff).
    guidance: classifier free guidance scale for multi step models (positive hff vs negative hff), distilled
        guidance input for single step models; 1 = no guidance.
    negative_hff: hff of the negative guidance branch of multi step models; None = null embedding.
    steps, shift: Euler steps and SD3 sigma shift of multi step models (ignored by single step models); None = the
        recommended values of the model (`SteppeTranslator.resolve_settings`).
    noise_scale: initial noise temperature; None = 1.0.
    """

    hff: float | None = None
    guidance: float = 1.0
    negative_hff: float | None = None
    steps: int | None = None
    shift: float | None = None
    noise_scale: float | None = None
    seed: int = 0


def shift_sigmas(sigmas: torch.Tensor, shift: float) -> torch.Tensor:
    """
    args:
        sigmas: [...], values: [0...1], 1 is pure noise
    returns:
        shifted_sigmas: [...], values: [0...1], moved towards 1 for shift > 1 (SD3)
    """
    return shift * sigmas / (1.0 + (shift - 1.0) * sigmas)


def hff_inputs(value: float | None, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """
    returns:
        hff: [1], values: [0...1], hff_mask: [1], dtype: torch.bool, False = null embedding
    """
    hff = torch.full((1,), 0.0 if value is None else float(value), device=device)
    hff_mask = torch.full((1,), value is not None, dtype=torch.bool, device=device)
    return hff, hff_mask


def count_model_passes(model: TranslatorNetwork, settings: TranslateSettings) -> int:
    """
    returns:
        network evaluations per sample
    """
    if model.guided:
        return 1
    return settings.steps * (2 if settings.guidance != 1.0 else 1)


def pad_to_window_grid(latents: torch.Tensor) -> torch.Tensor:
    """
    Replicate padding (bottom, right) so that the target latent grid is a multiple of the window size.

    args:
        latents: [N, C, h, w]
    returns:
        latents: [N, C, h_padded, w_padded]
    """
    multiple = WINDOW_SIZE // SCALE
    pad_height = -latents.shape[2] % multiple
    pad_width = -latents.shape[3] % multiple
    if pad_height == 0 and pad_width == 0:
        return latents
    return functional.pad(latents, (0, pad_width, 0, pad_height), mode="replicate")


@torch.no_grad()
def sample_flow(
    model: TranslatorNetwork,
    latents_source: torch.Tensor,
    latents_base: torch.Tensor,
    noise: torch.Tensor,
    settings: TranslateSettings,
    on_pass: Callable[[], None],
) -> torch.Tensor:
    """
    Euler sampling of the residual flow; guidance: negative + guidance * (positive - negative).

    args:
        latents_source: [1, C_source, h, w], normalized
        latents_base: [1, 32, 2h, 2w], output of linear_base
        noise: [1, 32, 2h, 2w], noise_scale * unit gaussian
    returns:
        residual: [1, 32, 2h, 2w], dtype: torch.float32
    """
    device = latents_source.device
    dtype = model.dtype
    samples = noise.float()
    source = latents_source.to(dtype)
    base = latents_base.to(dtype)
    sigmas = shift_sigmas(torch.linspace(1.0, 0.0, settings.steps + 1, device=device), settings.shift)
    positive_hff, positive_mask = hff_inputs(settings.hff, device)
    negative_hff, negative_mask = hff_inputs(settings.negative_hff, device)
    use_guidance = settings.guidance != 1.0
    for current_sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
        sigma_batch = current_sigma.expand(1)
        velocity = model(samples.to(dtype), sigma_batch, source, base, positive_hff, positive_mask).float()
        on_pass()
        if use_guidance:
            negative_velocity = model(samples.to(dtype), sigma_batch, source, base, negative_hff, negative_mask).float()
            velocity = negative_velocity + settings.guidance * (velocity - negative_velocity)
            on_pass()
        samples = samples + (next_sigma - current_sigma) * velocity
    return samples


@torch.no_grad()
def sample_single_step(
    model: TranslatorNetwork,
    latents_source: torch.Tensor,
    latents_base: torch.Tensor,
    noise: torch.Tensor,
    settings: TranslateSettings,
    on_pass: Callable[[], None],
) -> torch.Tensor:
    """
    args:
        latents_source: [1, C_source, h, w], normalized
        latents_base: [1, 32, 2h, 2w], output of linear_base
        noise: [1, 32, 2h, 2w], noise_scale * unit gaussian
    returns:
        residual: [1, 32, 2h, 2w], dtype: torch.float32
    """
    device = latents_source.device
    dtype = model.dtype
    hff, hff_mask = hff_inputs(settings.hff, device)
    guidance = torch.full((1,), float(settings.guidance), device=device)
    sigmas = torch.full((1,), STUDENT_SIGMA, device=device)
    velocity = model(
        noise.to(dtype), sigmas, latents_source.to(dtype), latents_base.to(dtype), hff, hff_mask, guidance
    )
    on_pass()
    return noise.float() - velocity.float()


@torch.no_grad()
def translate_latents(
    model: TranslatorNetwork,
    source_space: LatentSpace,
    target_space: LatentSpace,
    latents: torch.Tensor,
    settings: TranslateSettings,
    device: torch.device,
    on_pass: Callable[[], None] = lambda: None,
) -> torch.Tensor:
    """
    Images only (single frame). Every sample uses its own noise from a CPU generator seeded with seed + sample index
    (reproducible across devices).

    args:
        latents: [B, C_source, 1, h, w], source VAE latents as handed over by ComfyUI / diffusers (`LatentSpace`)
        settings: steps, shift and noise_scale resolved (not None) for multi step models
    returns:
        latents: [B, C_target, 1, H, W], target VAE latents as handed over, dtype: torch.float32, on the CPU
    """
    assert latents.ndim == 5 and latents.shape[1] == source_space.channels and latents.shape[2] == 1, (
        f"expected single frame {source_space.display_name} latents [B, {source_space.channels}, 1, h, w], "
        f"got {tuple(latents.shape)}"
    )
    assert model.guided or (settings.steps is not None and settings.shift is not None), "resolve steps and shift"
    noise_scale = NOISE_SCALE if settings.noise_scale is None else settings.noise_scale
    sampler = sample_single_step if model.guided else sample_flow
    results = []
    for index in range(latents.shape[0]):
        normalized = source_space.normalize(latents[index : index + 1].to(device))[:, :, 0]  # [1, C, h, w]
        height, width = normalized.shape[2:]
        padded = pad_to_window_grid(normalized)
        latents_base = model.linear_base(padded)
        generator = torch.Generator().manual_seed(settings.seed + index)
        noise = torch.randn((1, latents_base.shape[1], *latents_base.shape[2:]), generator=generator)
        noise = noise_scale * noise.to(device)
        residual = sampler(model, padded, latents_base, noise, settings, on_pass)
        translated = model.from_residual(residual, latents_base)[:, :, : SCALE * height, : SCALE * width]
        results.append(target_space.denormalize(translated[:, :, None]).cpu())
    return torch.cat(results)


class SteppeTranslator:
    """
    A loaded Steppe latent translator: source VAE latents -> target VAE latents of the same image.
    """

    def __init__(self, model: TranslatorNetwork, info: ModelInfo) -> None:
        assert info.is_translator, f"{info.name} is not a translator"
        self.model = model
        self.info = info
        self.source_space: LatentSpace = get_latent_space(info.source_latent_space)
        self.target_space: LatentSpace = get_latent_space(info.latent_space)

    @property
    def is_single_step(self) -> bool:
        return self.info.kind == KIND_SINGLE_STEP

    def resolve_settings(self, settings: TranslateSettings) -> TranslateSettings:
        """
        returns:
            settings with steps / shift None replaced by the recommended values of the translator
        """
        steps, shift = RECOMMENDED_SAMPLERS[(self.info.source_latent_space, self.info.latent_space)]
        return replace(
            settings,
            steps=steps if settings.steps is None else settings.steps,
            shift=shift if settings.shift is None else settings.shift,
        )

    def translate(
        self,
        latents: torch.Tensor,
        settings: TranslateSettings = TranslateSettings(),
        device: torch.device | str | None = None,
        on_pass=lambda: None,
    ) -> torch.Tensor:
        """
        Runs on `device` (default: the device of the model weights); the model is not moved.

        args:
            latents: [B, C_source, 1, h, w] or [B, C_source, h, w], source VAE latents as ComfyUI and diffusers hand
                them over (MiniMax-H3-Image: 24 channels, normalized by the VAE)
        returns:
            latents: target VAE latents as handed over, dtype: torch.float32, on the CPU; image-only targets
                (FLUX.2: [B, 128, h, w], 2x2 packed) as [B, C_target, H, W], video targets as [B, C_target, 1, H, W]
        """
        device = torch.device(device) if device is not None else self.model.input_conv.weight.device
        if latents.ndim == 4:
            latents = latents[:, :, None]
        settings = self.resolve_settings(settings)
        translated = translate_latents(
            self.model, self.source_space, self.target_space, latents, settings, device, on_pass
        )
        return translated if self.target_space.video else translated[:, :, 0]


def build_flux_translator(info: ModelInfo) -> SteppeFluxTranslator:
    source_space = get_latent_space(info.source_latent_space)
    target_space = get_latent_space(info.latent_space)
    scale = source_space.spatial_compression // target_space.spatial_compression
    assert scale == SCALE, f"the FLUX.2 translator network needs a {SCALE}x coarser source grid, got {scale}x"
    return SteppeFluxTranslator(
        parse_config(info.config), source_space.model_channels, guided=info.kind == KIND_SINGLE_STEP
    )


# target latent space -> network builder
TRANSLATOR_NETWORKS: dict[str, Callable[[ModelInfo], TranslatorNetwork]] = {"flux_2": build_flux_translator}


def load_translator_file(path: str, dtype: torch.dtype = torch.bfloat16) -> SteppeTranslator:
    """
    returns:
        translator on the CPU in `dtype` (linear base and residual statistics float32), evaluation mode
    """
    info = parse_model_info(path, read_metadata(path))
    if info is None:
        raise ValueError(f"{path} is not a Steppe model file (no Steppe metadata)")
    if not info.is_translator:
        raise ValueError(f"{path} is a Steppe upscaler, not a translator")
    if info.latent_space not in TRANSLATOR_NETWORKS:
        raise ValueError(f"no translator network for the target latent space '{info.latent_space}'")
    model = TRANSLATOR_NETWORKS[info.latent_space](info)
    state = load_file(path)
    model.load_state_dict(state)
    model = model.to(dtype).eval().requires_grad_(False)
    for name in FLOAT32_BUFFERS:
        owner_name, _, buffer_name = name.rpartition(".")
        owner = model.get_submodule(owner_name) if owner_name else model
        setattr(owner, buffer_name, state[name].float())
    return SteppeTranslator(model, info)


__all__ = ["SteppeTranslator", "TranslateSettings", "load_translator_file"]
