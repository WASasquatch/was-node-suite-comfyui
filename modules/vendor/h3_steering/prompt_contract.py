"""MiniMax H3 prompt section names, summary task tags and retention markers."""

from __future__ import annotations

import re

LEGAL_TASK_TAGS: frozenset[str] = frozenset({
    "keyframe completion",
    "reference generation",
    "video editing",
    "video continuation",
    "audio reuse",
    "audio reference",
})
VISUAL_RETENTION_MARKERS: frozenset[str] = frozenset({
    "fully_preserved",
    "partially_preserved",
    "attribute_transfer",
    "weak_reference",
})
AUDIO_RETENTION_MARKERS: frozenset[str] = frozenset({
    "fully_copy",
    "partially_copy",
    "reference",
    "weak_reference",
})
ALL_RETENTION_MARKERS: frozenset[str] = VISUAL_RETENTION_MARKERS | AUDIO_RETENTION_MARKERS
ALL_SECTIONS: tuple[str, ...] = (
    "integrated_multimodal_description",
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)
SECTION_HEADER_RE = re.compile(rf"(?:^|\n)[ \t]*({'|'.join(ALL_SECTIONS)}):")
