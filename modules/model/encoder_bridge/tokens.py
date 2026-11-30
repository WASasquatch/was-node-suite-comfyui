"""Token streams of two tokenizers lined up by the text they cover, and target tokenizers rebuilt.

A stream's ends are counted in bytes that are not whitespace, which two tokenizers of one text
agree on.
"""

from __future__ import annotations

import importlib
import re
import sys
from bisect import bisect_left
from functools import lru_cache

__all__ = [
    "Vocabulary",
    "build_tokenizer",
    "emphasis",
    "forced_alignment",
    "hf_tokenizer",
    "same_tokens",
    "solid_ends",
    "text_alignment",
    "tokenizer_spec",
]

#: Bytes that count as whitespace when two streams are lined up.
WHITESPACE = frozenset(b" \t\n\r\x0b\x0c")

#: A SentencePiece byte-fallback piece, as ``<0x0A>``.
_BYTE_PIECE = re.compile(r"<0x([0-9A-Fa-f]{2})>")

#: The SentencePiece word-start mark.
_WORD_START = "▁"

#: The byte-level BPE space mark.
_SPACE_MARK = "Ġ"

#: Spoken lines and quoted text, in UTF-8 bytes.
_EMPHASIS = re.compile(
    rb'<d>.*?</d>|"[^"\n]*"|\xe2\x80\x9c[^\n]*?\xe2\x80\x9d', re.S)

_MODULE = re.compile(r"comfy\.text_encoders\.[A-Za-z0-9_]+")
_CLASS = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

#: Probe texts two tokenizers must split identically to share token ids.
PROBES = (
    "A red fox trots across a snowfield at dawn, its breath puffing in the cold air.",
    "integrated_multimodal_description: [Shot 1] At 00:02.500, she turns left.\n\nover 3,250 m!",
    "1girl, (silver hair:1.2), red eyes → café über naïve",
    "一只猫坐在窗台上，阳光照在它的身上。",
    "夕焼けの海辺を歩く二人。\tTabs\tand    spaces.",
)


@lru_cache(maxsize=1)
def _byte_decoder() -> dict[str, int]:
    """The byte-level BPE alphabet, from its printable character back to the byte."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(0xA1, 0xAC + 1))
        + list(range(0xAE, 0xFF + 1))
    )
    chars = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {chr(char): byte for byte, char in zip(printable, chars)}


def hf_tokenizer(tokenizer):
    """The Hugging Face tokenizer inside one of core's single-encoder tokenizers, or ``None``."""
    name = getattr(tokenizer, "clip", None)
    inner = getattr(tokenizer, name, None) if isinstance(name, str) else None
    return getattr(inner, "tokenizer", None)


class Vocabulary:
    """The bytes and the kind of every token id of one Hugging Face tokenizer."""

    def __init__(self, hf) -> None:
        self.hf = hf
        special = {int(i) for i in (getattr(hf, "all_special_ids", None) or [])}
        added = getattr(hf, "get_added_vocab", None)
        if callable(added):
            special.update(int(i) for i in added().values())
        self.special = frozenset(special)
        probe = hf.convert_ids_to_tokens(hf.encode(" a b", add_special_tokens=False))
        self.byte_level = any(isinstance(piece, str) and piece.startswith(_SPACE_MARK) for piece in probe)
        self._pieces: dict[int, bytes] = {}

    def piece(self, token_id: int) -> bytes:
        """The bytes one token id stands for. Special tokens stand for none."""
        token_id = int(token_id)
        found = self._pieces.get(token_id)
        if found is not None:
            return found
        if token_id in self.special:
            found = b""
        else:
            text = self.hf.convert_ids_to_tokens(token_id)
            found = _piece_bytes(text, self.byte_level) if isinstance(text, str) else b""
        self._pieces[token_id] = found
        return found

    def encode(self, text: str) -> list[int]:
        """``text`` as token ids, with no special tokens added."""
        return list(self.hf.encode(text, add_special_tokens=False))


def _piece_bytes(text: str, byte_level: bool) -> bytes:
    """The bytes a vocabulary entry spells."""
    match = _BYTE_PIECE.fullmatch(text)
    if match:
        return bytes([int(match.group(1), 16)])
    if byte_level:
        decoder = _byte_decoder()
        if all(char in decoder for char in text):
            return bytes(decoder[char] for char in text)
    return text.replace(_WORD_START, " ").encode("utf-8")


def solid_ends(pieces) -> list[int]:
    """For each piece, the count of non-whitespace bytes from the stream start through it."""
    total, ends = 0, []
    for piece in pieces:
        total += sum(1 for byte in piece if byte not in WHITESPACE)
        ends.append(total)
    return ends


def same_tokens(source: Vocabulary, target: Vocabulary) -> bool:
    """Whether two tokenizers give every probe text the same ids."""
    return all(source.encode(text) == target.encode(text) for text in PROBES)


def text_alignment(target_ids, target: Vocabulary, source: Vocabulary, start_token=None, fallback=0):
    """The source stream for a target stream, and the source row each target row reads.

    Args:
        target_ids: The target's token ids.
        target: The target's vocabulary.
        source: The source's vocabulary.
        start_token: An id the source puts first, such as a BOS, or ``None``.
        fallback: The id the source stream holds when the text is empty.

    Returns:
        ``(source_ids, index)``: index ``j`` is the source row whose span ends where target row
        ``j`` ends, or the last one before it for a special token.
    """
    pieces = [target.piece(token) for token in target_ids]
    text = b"".join(pieces).decode("utf-8", errors="replace")
    body = source.encode(text) if text.strip() else []
    lead = [int(start_token)] if start_token is not None else []
    if not body and not lead:
        return [int(fallback)], [0] * len(pieces)
    source_ids = lead + body
    offset = len(lead)
    source_ends = solid_ends(source.piece(token) for token in body)
    target_ends = solid_ends(pieces)
    total_source = source_ends[-1] if source_ends else 0
    total_target = target_ends[-1] if target_ends else 0
    if total_source and total_target and total_source != total_target:
        target_ends = [round(end * total_source / total_target) for end in target_ends]
    index = []
    last = len(body) - 1
    for end in target_ends:
        if end <= 0 or not body:
            index.append(0)
        else:
            index.append(offset + min(bisect_left(source_ends, end), last))
    return source_ids, index


def forced_alignment(target_ids, target: Vocabulary, source: Vocabulary, start_token=None, fallback=0):
    """The source stream built one target token at a time, and the source row each target row reads.

    Args:
        target_ids: The target's token ids.
        target: The target's vocabulary.
        source: The source's vocabulary.
        start_token: An id the source puts first, such as a BOS, or ``None``.
        fallback: The id the source stream holds when the text is empty.

    Returns:
        ``(source_ids, index)``: every target token's text is encoded on its own, so index ``j``
        is the last source row of target token ``j``, or the row before it for a special token.
    """
    source_ids = [int(start_token)] if start_token is not None else []
    index = [0] * len(target_ids)
    waiting, pending = [], b""

    def flush(text: str) -> None:
        source_ids.extend(source.encode(text))
        for row in waiting:
            index[row] = max(len(source_ids) - 1, 0)

    for row, token in enumerate(target_ids):
        piece = target.piece(token)
        if not piece:
            index[row] = max(len(source_ids) - 1, 0)
            continue
        pending += piece
        waiting.append(row)
        try:
            text = pending.decode("utf-8")
        except UnicodeDecodeError:
            continue
        flush(text)
        waiting, pending = [], b""
    if waiting:
        flush(pending.decode("utf-8", errors="replace"))
    if not source_ids:
        return [int(fallback)], [0] * len(target_ids)
    return source_ids, index


def emphasis(pieces) -> list[bool]:
    """Which tokens lie in spoken or quoted text: inside ``<d>...</d>`` or double quotes.

    Args:
        pieces: Each token's bytes, in order.
    """
    pieces = list(pieces)
    text = b"".join(pieces)
    spans = [match.span() for match in _EMPHASIS.finditer(text)]
    flags, at, cursor = [], 0, 0
    for piece in pieces:
        end = at + len(piece)
        while cursor < len(spans) and spans[cursor][1] <= at:
            cursor += 1
        flags.append(bool(piece) and cursor < len(spans) and spans[cursor][0] < end)
        at = end
    return flags


def tokenizer_spec(tokenizer) -> str:
    """The importable name of a core tokenizer class, as ``comfy.text_encoders.minimax.MiniMaxH3Tokenizer``.

    Returns:
        The first class in its order of bases defined at the top of a ``comfy.text_encoders``
        module, or ``""`` when there is none.
    """
    for cls in type(tokenizer).__mro__:
        if _MODULE.fullmatch(cls.__module__ or "") and _CLASS.fullmatch(cls.__qualname__ or ""):
            return f"{cls.__module__}.{cls.__qualname__}"
    return ""


def build_tokenizer(spec: str, tokenizer_data: dict):
    """A core tokenizer rebuilt from :func:`tokenizer_spec` and its saved state.

    Raises:
        ValueError: ``spec`` names no tokenizer class in ``comfy.text_encoders``.
    """
    module_name, _, name = str(spec).rpartition(".")
    if not _MODULE.fullmatch(module_name) or not _CLASS.fullmatch(name):
        raise ValueError(f"`{spec}` is not a ComfyUI text encoder tokenizer")
    module = sys.modules.get(module_name) or importlib.import_module(module_name)
    cls = vars(module).get(name)
    import comfy.sd1_clip

    if not isinstance(cls, type) or not issubclass(cls, comfy.sd1_clip.SD1Tokenizer):
        raise ValueError(f"`{spec}` is not a ComfyUI text encoder tokenizer")
    import folder_paths

    return cls(embedding_directory=folder_paths.get_folder_paths("embeddings"), tokenizer_data=tokenizer_data)
