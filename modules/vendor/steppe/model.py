"""
Steppe model files: a safetensors file whose metadata names the latent space, the model kind (multi step flow or
single step student) and the network configuration; latent translators also name their source latent space
(`translation.py`). Development checkpoints of the STDev research code (metadata keys `vae`, `architecture`,
`model_config`) are read as well.
"""

import json
import os
from dataclasses import dataclass

from safetensors import safe_open

FORMAT_KEY = "steppe.format"
KIND_FLOW = "flow"
KIND_SINGLE_STEP = "single_step"
# STDev translator architecture name -> (source latent space = `vae`, target latent space, kind)
DEVELOPMENT_TRANSLATORS = {
    "H3TranslatorTransformer": ("h3_image", "flux_2", KIND_FLOW),
    "H3StudentTransformer": ("h3_image", "flux_2", KIND_SINGLE_STEP),
}


@dataclass(frozen=True)
class ModelInfo:
    """
    latent_space: latent space of the output (upscalers: also of the input).
    source_latent_space: input latent space of translators; empty for upscalers.
    """

    name: str
    latent_space: str
    kind: str
    version: str | None
    config: dict
    source_latent_space: str = ""

    @property
    def is_translator(self) -> bool:
        return bool(self.source_latent_space)


def read_metadata(path: str) -> dict[str, str]:
    with safe_open(path, framework="pt") as file:
        return dict(file.metadata() or {})


def parse_model_info(path: str, metadata: dict[str, str]) -> ModelInfo | None:
    """
    returns:
        model description from the file metadata, None if the file is not a Steppe translator
    """
    name = os.path.splitext(os.path.basename(path))[0]
    if FORMAT_KEY in metadata:
        return ModelInfo(
            name=metadata.get("steppe.name", name),
            latent_space=metadata["steppe.latent_space"],
            kind=metadata["steppe.kind"],
            version=metadata.get("steppe.version"),
            config=json.loads(metadata["steppe.model_config"]),
            source_latent_space=metadata.get("steppe.source_latent_space", ""),
        )
    vae = metadata.get("vae")
    if "model_config" in metadata:
        architecture = metadata.get("architecture")
        if architecture in DEVELOPMENT_TRANSLATORS:
            source_latent_space, latent_space, kind = DEVELOPMENT_TRANSLATORS[architecture]
            if vae != source_latent_space:
                return None
            return ModelInfo(
                name=name,
                latent_space=latent_space,
                kind=kind,
                version=None,
                config=json.loads(metadata["model_config"]),
                source_latent_space=source_latent_space,
            )
    return None


__all__ = ["KIND_FLOW", "KIND_SINGLE_STEP", "ModelInfo", "parse_model_info", "read_metadata"]
