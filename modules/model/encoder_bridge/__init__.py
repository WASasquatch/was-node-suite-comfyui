"""Text encoder bridges: one encoder's hidden states mapped into another encoder's space.

A bridge is a ``.safetensors`` file in ``models/text_encoder_bridges`` holding affine maps fitted
in closed form from paired hidden states, plus the target's own tokenizer description.
"""

from __future__ import annotations

__all__ = ["FOLDER"]

#: The model folder bridges are listed from and saved to.
FOLDER = "text_encoder_bridges"
