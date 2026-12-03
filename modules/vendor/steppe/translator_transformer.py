"""
Steppe latent translator network with a FLUX.2 target (inference only, images): the Steppe-Flux.2 window
transformer, whose source path reads the latents of another VAE on a grid 2x coarser than the unpacked FLUX.2 grid
(e.g. MiniMax-H3-Image, 16x) and upsamples them to the FLUX.2 grid (8x). The flow runs on a normalized residual over
a fixed linear base (3x3 convolution source -> FLUX.2 tokens, pixel shuffle):
r = (x_target - linear_base(source) - residual_mean) / residual_std.

The same network serves both model kinds: the multi step flow model (velocity at any sigma, classifier free guidance
on the high frequency feature) and the single step students (extra guidance condition, always sigma 1). The linear
base and residual statistics are float32 buffers stored in the model file; `load_translator_file` keeps them float32
when the network runs in bfloat16.

Translators to other target latent spaces get their own network module.
"""

import torch
import torch.nn as nn
import torch.nn.functional as functional

from .flux_transformer import (
    LATENT_CHANNELS,
    WINDOW_SIZE,
    ConditioningEncoder,
    FluxTransformerConfig,
    SourceEncoder,
    TransformerBlock,
    shifted_window_mask,
)

SCALE = 2
LINEAR_BASE_KERNEL = 3
FLOAT32_BUFFERS = ("linear_base.weight", "linear_base.bias", "residual_mean", "residual_std")


class LinearBase(nn.Module):
    """
    Fixed least squares estimate of the target latent from the source latent: 3x3 convolution (replicate padding)
    to the SCALE x SCALE target tokens of every source token, pixel shuffle.
    """

    def __init__(self, source_channels: int) -> None:
        super().__init__()
        self.register_buffer(
            "weight", torch.zeros(SCALE * SCALE * LATENT_CHANNELS, source_channels, LINEAR_BASE_KERNEL, LINEAR_BASE_KERNEL)
        )
        self.register_buffer("bias", torch.zeros(SCALE * SCALE * LATENT_CHANNELS))

    def forward(self, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            latents_source: [N, C_source, h, w], normalized source latents
        returns:
            latents_base: [N, 32, 2h, 2w], normalized FLUX.2 latent estimate, dtype: torch.float32
        """
        padded = functional.pad(latents_source.float(), [LINEAR_BASE_KERNEL // 2] * 4, mode="replicate")
        return functional.pixel_shuffle(functional.conv2d(padded, self.weight.float(), self.bias.float()), SCALE)


class SteppeFluxTranslator(nn.Module):
    """
    Velocity model of the residual flow on unpacked, batch norm normalized FLUX.2 latents (32 channels), conditioned
    on source latents of `source_channels` channels on the 2x coarser grid. `guided` adds the distilled guidance
    condition of the single step students.
    """

    def __init__(self, config: FluxTransformerConfig, source_channels: int, guided: bool) -> None:
        super().__init__()
        dim = config.width
        self.config = config
        self.guided = guided
        self.conditioning = ConditioningEncoder(config.condition_dim, guided)
        self.input_conv = nn.Conv2d(2 * LATENT_CHANNELS, dim, 3, padding=1)
        self.source_encoder = SourceEncoder(
            config.source_encoder_width, dim, config.source_encoder_blocks, input_channels=source_channels
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(config, shift=index % 2 == 1) for index in range(config.depth)
        )
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.condition_dim, 2 * dim))
        self.output_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(dim, LATENT_CHANNELS)
        self.linear_base = LinearBase(source_channels)
        self.register_buffer("residual_mean", torch.zeros(1, LATENT_CHANNELS, 1, 1))
        self.register_buffer(
            "residual_std", torch.tensor(config.residual_std, dtype=torch.float32).view(1, LATENT_CHANNELS, 1, 1)
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.input_conv.weight.dtype

    def from_residual(self, residual: torch.Tensor, latents_base: torch.Tensor) -> torch.Tensor:
        """
        args:
            residual: [N, 32, H, W]
            latents_base: [N, 32, H, W], output of linear_base
        returns:
            latents: [N, 32, H, W], normalized FLUX.2 latents, dtype: torch.float32
        """
        return latents_base + self.residual_mean.float() + self.residual_std.float() * residual.float()

    def forward(
        self,
        noisy_residual: torch.Tensor,
        sigmas: torch.Tensor,
        latents_source: torch.Tensor,
        latents_base: torch.Tensor,
        hff: torch.Tensor,
        hff_mask: torch.Tensor,
        guidance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        args:
            noisy_residual: [N, 32, H, W], H and W multiples of WINDOW_SIZE
            sigmas: [N], values: [0...1], 1 is pure noise
            latents_source: [N, C_source, H / 2, W / 2], normalized source latents
            latents_base: [N, 32, H, W], output of linear_base
            hff: [N], values: [0...1]
            hff_mask: [N], dtype: torch.bool, False = null hff embedding
            guidance: [N], >= 1, only for guided (single step) models
        returns:
            velocity: [N, 32, H, W] (noise - residual), dtype: model dtype
        """
        height, width = noisy_residual.shape[2:]
        assert (SCALE * latents_source.shape[2], SCALE * latents_source.shape[3]) == (height, width)
        condition = self.conditioning(sigmas, hff, hff_mask, guidance)
        stacked = torch.cat([noisy_residual, latents_base.to(noisy_residual.dtype)], dim=1)  # [N, 64, H, W]
        features = self.input_conv(stacked) + self.source_encoder(latents_source.to(noisy_residual.dtype))
        tokens = features.permute(0, 2, 3, 1).contiguous()  # [N, H, W, D]
        del features, stacked
        shift_mask = shifted_window_mask(height, width, WINDOW_SIZE // 2, tokens.device)
        for block in self.blocks:
            tokens = block(tokens, condition, shift_mask)
        shift, scale = self.output_modulation(condition)[:, None, None, :].chunk(2, dim=-1)
        velocity = self.output(self.output_norm(tokens) * (1 + scale) + shift)  # [N, H, W, 32]
        return velocity.permute(0, 3, 1, 2)
