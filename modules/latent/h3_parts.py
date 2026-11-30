"""MiniMax H3 prompt sections encoded apart and joined into one conditioning.

A conditioning is ComfyUI's list of ``[tensor, options]`` entries, the tensor ``[1, tokens, dim]``.
"""

from __future__ import annotations

import torch

__all__ = ["TAGS", "join", "tags_of", "tokens"]

#: Option holding one tag per token: 1 for text, 0 for a picture's tokens.
TAGS = "minimax_token_tags"

#: Options whose lists run on from one section into the next.
LISTS = ("minimax_refs", "minimax_keyframes")


def tokens(conditioning) -> int:
    """Tokens in a conditioning's first entry, or 0 for an empty one."""
    return int(conditioning[0][0].shape[1]) if conditioning else 0


def tags_of(entry) -> torch.Tensor:
    """One tag per token of a conditioning entry: 1 for text, 0 for a picture."""
    tags = entry[1].get(TAGS)
    count = entry[0].shape[1]
    if torch.is_tensor(tags) and tags.numel() == count:
        return tags.reshape(-1).to(torch.long).cpu()
    return torch.ones(count, dtype=torch.long)


def join(conditioning, section):
    """A conditioning with a section's tokens after its own.

    Args:
        conditioning: The prompt so far. Its options are kept.
        section: The section to add. Its first entry is used, and its references follow the
            prompt's own.

    Returns:
        The joined conditioning, one entry per entry of ``conditioning``.

    Raises:
        ValueError: Either is empty, or their token widths differ.
    """
    if not conditioning or not section:
        raise ValueError("Conditioning Stem Join needs a conditioning and a section; one is empty.")
    added = section[0]
    joined = []
    for entry in conditioning:
        if entry[0].shape[-1] != added[0].shape[-1]:
            raise ValueError(
                f"Conditioning Stem Join: the prompt's tokens are {entry[0].shape[-1]} wide and the "
                f"section's {added[0].shape[-1]}. Encode both with the same text encoder.")
        options = dict(entry[1])
        options[TAGS] = torch.cat([tags_of(entry), tags_of(added)]).reshape(1, -1)
        for name in LISTS:
            more = added[1].get(name)
            if more:
                options[name] = list(options.get(name) or ()) + list(more)
        for name, value in added[1].items():
            options.setdefault(name, value)
        joined.append([torch.cat([entry[0], added[0].to(entry[0])], dim=1), options])
    return joined
