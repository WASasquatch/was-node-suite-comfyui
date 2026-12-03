"""A MiniMax H3 advertising prompt assembled from a shot described as JSON.

Shot keys: ``opening``, ``beats`` as ``{"from", "to", "action"}`` in seconds, ``ending``, ``speech``,
``soundscape``, ``music``; ``motion`` and ``reveal`` text is read too.
"""

from __future__ import annotations

import json
import re

__all__ = ["HOLD", "PACE", "SPEAKERS", "SECONDS_A_WORD", "action_seconds", "assemble", "beats_of", "captions",
           "parse_plan"]

#: Seconds one spoken word takes at a natural pace.
SECONDS_A_WORD = 0.4

#: The sentence that sets the shot's playback speed.
PACE = "All movement plays at natural, real-time speed."
HOLD = "The closing pose stays in frame with small, natural movement."

#: What the shot JSON's speaker may be.
SPEAKERS = ("narrator", "on_screen", "none")

SINGLE = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
PAIR = ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the "
        "0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the {seconds:.2f}-second mark "
        "of the target video.")


def parse_plan(text: str) -> dict:
    """The JSON object in ``text``, a code fence or words around it allowed.

    Raises:
        ValueError: No JSON object can be read.
    """
    text = str(text or "").strip()
    start, stop = text.find("{"), text.rfind("}")
    if start < 0 or stop <= start:
        raise ValueError("the shot plan holds no JSON object")
    plan = json.loads(text[start:stop + 1])
    if not isinstance(plan, dict):
        raise ValueError("the shot plan is not a JSON object")
    return plan


_CLOCK = r"(?<![\d.:])(\d{1,2}):([0-5]\d)(?![\d:])"
_CLOCK_RANGE = re.compile(_CLOCK + r"\s*(?:to|-|–)\s*" + _CLOCK)
_CLOCK_ALONE = re.compile(_CLOCK + r"(?!\s*(?:to\s+\d|seconds))")


def _clock_seconds(match: re.Match) -> str:
    """A ``m:ss`` clock time as seconds with two decimals."""
    return f"{int(match.group(1)) * 60 + int(match.group(2)):.2f}"


def _seconds(text: str) -> str:
    """``text`` with ``m:ss`` clock times read as seconds."""
    text = _CLOCK_RANGE.sub(lambda m: f"{int(m.group(1)) * 60 + int(m.group(2)):.2f} to "
                                      f"{int(m.group(3)) * 60 + int(m.group(4)):.2f} seconds", text)
    return _CLOCK_ALONE.sub(lambda m: _clock_seconds(m) + " seconds", text)


def _sentence(text) -> str:
    """``text`` as one sentence ending in a full stop, or empty."""
    text = _seconds(re.sub(r"\s+", " ", str(text or "")).strip())
    if not text or text.upper() == "N/A":
        return ""
    return text if text[-1] in ".!?" else text + "."


_WORD = re.compile(r"[a-z0-9']+")
_SMALL = frozenset("a an the and or of to in on at by with its it is are as from into onto over under that this".split())


_MEANING_CLAUSE = re.compile(
    r",\s*(?:showing how|showing that|conveying|emphasi[sz]ing|evoking|symboli[sz]ing|suggesting|"
    r"creating a sense of|giving a sense of|highlighting the (?:idea|promise|feeling))[^.!?]*", re.IGNORECASE)
_MEANING_SENTENCE = re.compile(r"\b(?:a sense of|conveys?|symboli[sz]es|represents the|the promise of)\b",
                               re.IGNORECASE)


def _plain(sentence: str) -> str:
    """``sentence`` without a trailing clause that explains what it means, or empty when it only explains."""
    sentence = _MEANING_CLAUSE.sub("", sentence).strip()
    if not sentence or _MEANING_SENTENCE.search(sentence):
        return ""
    return sentence if sentence[-1] in ".!?" else sentence + "."


def _stem(word: str) -> str:
    """``word`` with a common ending taken off, so catch and catching count as one."""
    for ending in ("ing", "ed", "es", "s"):
        if len(word) > len(ending) + 3 and word.endswith(ending):
            return word[: -len(ending)]
    return word


def _words(sentence: str) -> frozenset:
    """The sentence's content words, lowercased and stemmed."""
    words = (re.sub(r"'s$", "", w) for w in _WORD.findall(sentence.lower()))
    return frozenset(_stem(w) for w in words if w not in _SMALL)


def _repeats(words: frozenset, other: frozenset, overlap: float) -> bool:
    """Whether a sentence shares at least four content words with an earlier one, and ``overlap`` of its own."""
    shared = len(words & other)
    return shared >= 4 and shared >= overlap * len(words)


def _filtered(parts: list, overlap: float = 0.75) -> list:
    """``parts`` with explanations of meaning and every sentence that mostly repeats an earlier one removed.

    Args:
        parts: Section texts, in reading order.
        overlap: Share of the shorter sentence's content words at which a sentence counts as a repeat.

    Returns:
        One text per section, in the same order; a section left with nothing is an empty string.
    """
    seen, kept = [], []
    for part in parts:
        sentences = []
        for sentence in re.split(r"(?<=[.!?])\s+", part):
            sentence = _plain(sentence)
            words = _words(sentence)
            if not words:
                continue
            if any(_repeats(words, other, overlap) for other in seen):
                continue
            seen.append(words)
            sentences.append(sentence)
        kept.append(" ".join(sentences))
    return kept


def _distinct(parts: list, overlap: float = 0.75) -> list:
    """The sections :func:`_filtered` leaves with something in them."""
    return [part for part in _filtered(parts, overlap) if part]


_LEAD_TIME = re.compile(
    r"^(?:at|from|by|between|around)\s+\d+(?:\.\d+)?\s*(?:seconds?\b|secs?\b|s\b)?"
    r"(?:\s*(?:to|and|-|–)\s*\d+(?:\.\d+)?)?\s*(?:seconds?\b|secs?\b|s\b)?\s*[,:]?\s*",
    re.IGNORECASE)
_LOWERED = frozenset("The A An She He They It Her His Their Its Both Each One Two".split())


def _number(value, fallback: float) -> float:
    """``value`` as seconds: a number, or the first number in a text."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    found = re.search(r"\d+(?:\.\d+)?", _seconds(str(value or "")))
    return float(found.group()) if found else fallback


def action_seconds(seconds: float, end_hold: float = 0.0) -> float:
    """Seconds of the spot the beats and the spoken line have, with ``end_hold`` seconds kept at the end."""
    return max(1.0, float(seconds) - max(0.0, float(end_hold or 0.0)))


def beats_of(plan: dict, seconds: float) -> list[tuple[float, float, str]]:
    """The shot's timed beats, in order and inside the spot's length.

    Args:
        plan: The shot JSON.
        seconds: The spot's length.

    Returns:
        ``(start, end, action)`` per beat. Times past the spot's length are scaled into it, and a beat
        with no end runs to the next beat's start.
    """
    return _beats(plan, seconds)[0]


def _beats(plan: dict, seconds: float) -> tuple[list[tuple[float, float, str]], float]:
    """The beats of :func:`beats_of` and the factor their times were scaled by."""
    raw = plan.get("beats")
    beats = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        action = _LEAD_TIME.sub("", re.sub(r"\s+", " ", str(item.get("action") or "")).strip())
        if action:
            beats.append([_number(item.get("from"), -1.0), _number(item.get("to"), -1.0), action])
    if not beats:
        return [], 1.0
    for index, beat in enumerate(beats):
        if beat[0] < 0:
            beat[0] = beats[index - 1][1] if index else 0.0
    beats.sort(key=lambda beat: beat[0])
    for index, beat in enumerate(beats):
        following = beats[index + 1][0] if index + 1 < len(beats) else max(float(seconds), beat[0])
        if beat[1] <= beat[0]:
            beat[1] = following
    longest = max(beat[1] for beat in beats)
    scale = float(seconds) / longest if longest > float(seconds) > 0 else 1.0
    return [(round(start * scale, 2), round(end * scale, 2), action) for start, end, action in beats], scale


def _mid_sentence(text: str) -> str:
    """``text`` with a leading article or pronoun lowercased, to follow a comma."""
    first, _, rest = text.partition(" ")
    return f"{first.lower()} {rest}" if first in _LOWERED else text


def _beat(start: float, end: float, action: str) -> str:
    """One beat as a sentence opening on its seconds."""
    return _sentence(f"From {start:.2f} to {end:.2f} seconds, {_mid_sentence(action)}")


_OFF_SCREEN = re.compile(r"\b(?:narrator|narration|voice-?over|announcer|off[- ]screen)\b", re.IGNORECASE)


def _speaker(speech: dict, voice_override: str = "") -> str:
    """Who speaks: ``on_screen``, ``narrator`` or ``none``; a voice given as a narrator's is always ``narrator``."""
    speech = speech if isinstance(speech, dict) else {}
    if _OFF_SCREEN.search(str(voice_override or "")):
        return "narrator"
    return str(speech.get("speaker") or "").strip().lower()


def _speech(speech: dict, seconds: float, line_override: str, voice_override: str,
            language_override: str, scale: float = 1.0, own_line: bool = True, beats=()) -> tuple[float, str]:
    """When the spoken line starts, and the sentence carrying it.

    Args:
        speech: The shot JSON's ``speech``.
        seconds: Seconds the line ends inside.
        line_override: The line spoken in place of the shot's own.
        voice_override: The voice used in place of the shot's own.
        language_override: The language used in place of the shot's own.
        scale: Factor the beats' times were scaled by, applied to the line's start.
        own_line: The shot's own line is spoken when ``line_override`` is empty.
        beats: The shot's beats; an on-screen line is moved off any that keeps the mouth busy.

    Returns:
        ``(start, sentence)``, or ``(0.0, "")`` when no one speaks.
    """
    speech = speech if isinstance(speech, dict) else {}
    line = str(line_override or (speech.get("line") if own_line else "") or "").strip()
    speaker = _speaker(speech, voice_override)
    if not line or (speaker == "none" and not line_override):
        return 0.0, ""
    language = str(language_override or speech.get("language") or "English").strip()
    voice = str(voice_override or speech.get("voice") or "a clear, warm delivery").strip().rstrip(".")
    length = max(1.0, len(line.split()) * SECONDS_A_WORD)
    start = _number(speech.get("timing"), -1.0) * scale
    if start < 0:
        start = max(0.0, float(seconds) - length - 1.0)
    start = round(max(0.0, min(start, float(seconds) - length - 0.2)), 2)
    if speaker == "on_screen" and beats:
        start = _clear_start(seconds, start, length, beats)
    lead = f"From {start:.2f} to {min(float(seconds), start + length):.2f} seconds, "
    if speaker == "on_screen":
        named = _mid_sentence(re.sub(r"\s+", " ", str(speech.get("who") or "")).strip().rstrip(".")
                              or "the person on screen")
        if named[:1].islower() and not re.match(r"(?:the|a|an|her|his|their|she|he|they)\b", named):
            named = f"the {named}"
        who = f"{named} (S1) faces the camera, lips clearly forming each word, and says in {voice},"
    elif re.search(r"\b(narrator|voice|announcer|speaker)\b", voice, re.IGNORECASE):
        who = f"(S1), {voice} heard off screen, says,"
    else:
        who = f"(S1), an off-screen narrator with {voice}, says,"
    return start, f"{lead}{who} <d>[{language}] {line}</d>"


_MOUTH_BUSY = re.compile(r"\b(?:sips?|sipping|drinks?|drinking|swallows?|gulps?|eats?|eating|bites?|biting|chews?|"
                         r"licks?|kiss(?:es)?|blows?|to (?:her|his|their) (?:lips|mouth))\b", re.IGNORECASE)


def _clear_start(seconds: float, start: float, length: float, beats: list) -> float:
    """Where an on-screen line can start so it misses every beat that keeps the mouth busy.

    Args:
        seconds: The spot's length.
        start: Where the line would start.
        length: Seconds the line takes.
        beats: The shot's beats from :func:`beats_of`.

    Returns:
        ``start`` unchanged when the mouth is free; otherwise the end of the busy beat, or the latest
        start before it when the line no longer fits after.
    """
    for begin, end, action in beats:
        if _MOUTH_BUSY.search(action) and start < end and start + length > begin:
            after = end
            if after + length <= float(seconds):
                start = after
            elif begin - length >= 0:
                start = begin - length
    return round(start, 2)


_PRINTED = r"(?:on-?screen\s+)?(?:text|words?|title|caption|subtitle|lettering|letters|slogan|tagline|phrase|line)\b"
_PRINT_CLAUSE = re.compile(r"(?:[,;]\s*|\s+)(?:as|while|and|with|where)\s+(?:the\s+|a\s+)?" + _PRINTED, re.IGNORECASE)
_PRINT_NOUN = re.compile(r"\b" + _PRINTED, re.IGNORECASE)
_QUOTES = "\"'‘’“”"
_WORD = re.compile(r"\w+")


def _quoted(text: str, words: list) -> tuple | None:
    """``(start, end)`` of ``words`` standing inside quotes in ``text``, quotes included, or None."""
    tokens = list(_WORD.finditer(text))
    wanted = [word.lower() for word in words]
    for first in range(len(tokens) - len(wanted) + 1):
        if [token.group().lower() for token in tokens[first:first + len(wanted)]] != wanted:
            continue
        before = text[:tokens[first].start()].rstrip()
        stop = tokens[first + len(wanted) - 1].end()
        after = text[stop:]
        skipped = len(after) - len(after.lstrip(" .,!?;:…"))
        if before and before[-1] in _QUOTES and skipped < len(after) and after[skipped] in _QUOTES:
            return len(before) - 1, stop + skipped + 1
    return None


def _heard_only(text: str, line: str) -> str:
    """``text`` without any clause or sentence that prints the spoken ``line`` on screen."""
    words = _WORD.findall(str(line or ""))
    text = str(text or "")
    if not words or not text:
        return text
    for _pass in range(8):
        found = _quoted(text, words)
        if not found:
            break
        starts = [stop.end() for stop in re.finditer(r"[.!?]\s+", text[:found[0]])]
        begin = starts[-1] if starts else 0
        close = re.search(r"[.!?](?=\s|$)", text[found[1]:])
        end = found[1] + close.end() if close else len(text)
        lead = text[begin:found[0]]
        clauses = list(_PRINT_CLAUSE.finditer(lead))
        if clauses:
            text = text[:begin + clauses[-1].start()].rstrip(" ,;") + "." + text[end:]
        elif _PRINT_NOUN.search(lead):
            text = text[:begin].rstrip() + (" " if begin else "") + text[end:].lstrip()
        else:
            break
    return text.strip()


_SPEAKING = re.compile(r"\b(?:mouths?|lips)\b[^,.;]*\b(?:mov\w+|form\w+|shap\w+)|"
                       r"\b(?:speaks?|speaking|spoken|says|saying|talks?|talking|mouths|mouthing|"
                       r"delivers?\s+(?:the|her|his|their)\s+line|delivering\s+(?:the|her|his|their)\s+line)\b",
                       re.IGNORECASE)


_AS_SPEAKING = re.compile(r"\s+(?:(?:as|while)\s+(?:she|he|they)\s+(?:speaks?|talks?|says?|delivers?)\b[^,.;]*|"
                          r"and\s+(?:begins?|starts?)\s+(?:to\s+speak|to\s+talk|speaking|talking)\b)", re.IGNORECASE)


def _silent(text: str) -> str:
    """``text`` without the clauses that have someone on screen speak."""
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+", _AS_SPEAKING.sub("", str(text or "").strip())):
        clauses = [clause for clause in re.split(r",\s*", sentence.rstrip(".!?")) if not _SPEAKING.search(clause)]
        clauses = [clause for clause in clauses if clause.strip()]
        if clauses:
            joined = ", ".join(clauses)
            kept.append(joined[:1].upper() + joined[1:] + ".")
    return " ".join(kept)


def _voice_over_only(plan: dict) -> dict:
    """The shot JSON with nobody on screen speaking, for a line a narrator says."""
    cleaned = dict(plan)
    for key in ("ending", "motion", "reveal"):
        if isinstance(cleaned.get(key), str):
            cleaned[key] = _silent(cleaned[key])
    if isinstance(cleaned.get("beats"), list):
        cleaned["beats"] = [
            dict(beat, action=_silent(beat.get("action"))) if isinstance(beat, dict) else beat
            for beat in cleaned["beats"]
        ]
        cleaned["beats"] = [beat for beat in cleaned["beats"] if not isinstance(beat, dict) or beat.get("action")]
    return cleaned


def _line_unprinted(plan: dict, line: str) -> dict:
    """The shot JSON with the spoken ``line`` taken out of anything it is shown as on screen."""
    if not str(line or "").strip():
        return plan
    cleaned = dict(plan)
    for key in ("opening", "ending", "motion", "reveal"):
        if isinstance(cleaned.get(key), str):
            cleaned[key] = _heard_only(cleaned[key], line)
    if isinstance(cleaned.get("beats"), list):
        cleaned["beats"] = [
            dict(beat, action=_heard_only(beat.get("action"), line)) if isinstance(beat, dict) else beat
            for beat in cleaned["beats"]
        ]
    return cleaned


def _stamp(seconds: float) -> str:
    """Seconds as a SubRip time, ``00:00:05,250``."""
    whole = max(0, int(round(seconds * 1000)))
    return f"{whole // 3600000:02d}:{whole // 60000 % 60:02d}:{whole // 1000 % 60:02d},{whole % 1000:03d}"


def captions(plan: dict, seconds: float, spoken_line: str = "", plan_line: bool = True,
             end_hold: float = 0.0, voice: str = "") -> str:
    """The spoken line as SubRip captions, timed as :func:`assemble` times it.

    Args:
        plan: The shot JSON.
        seconds: The spot's length.
        spoken_line: The line to speak, used in place of the shot JSON's.
        plan_line: The shot JSON's own line is spoken when ``spoken_line`` is empty.
        end_hold: Seconds at the end the line stays out of.
        voice: The voice used in place of the shot JSON's.

    Returns:
        One cue per sentence of the line, each given its share of the line's time by its words; empty
        when no one speaks.
    """
    speech = plan.get("speech") if isinstance(plan.get("speech"), dict) else {}
    line = str(spoken_line or (speech.get("line") if plan_line else "") or "").strip()
    seconds = action_seconds(seconds, end_hold)
    beats, scale = _beats(plan, seconds)
    start, spoken = _speech(speech, seconds, spoken_line, voice, "", scale, plan_line, beats)
    if not spoken:
        return ""
    parts = [part for part in re.split(r"(?<=[.!?…])\s+", line) if part.strip()]
    cues, at = [], start
    for number, part in enumerate(parts, start=1):
        end = min(float(seconds), at + max(0.6, len(part.split()) * SECONDS_A_WORD))
        cues.append(f"{number}\n{_stamp(at)} --> {_stamp(end)}\n{part.strip()}")
        at = end
    return "\n\n".join(cues)


def assemble(plan: dict, seconds: float, two_frames: bool, spoken_line: str = "", voice: str = "",
             language: str = "", plan_line: bool = True, end_hold: float = 0.0) -> str:
    """The finished MiniMax H3 prompt for one shot.

    Args:
        plan: The shot JSON :func:`parse_plan` read.
        seconds: The spot's length.
        two_frames: A last frame is wired, so the pair alignment line opens the prompt.
        spoken_line: The line to speak, used in place of the shot JSON's; empty keeps that one.
        voice: The voice, used in place of the shot JSON's; empty keeps that one.
        language: The line's language, used in place of the shot JSON's; empty keeps that one.
        plan_line: The shot JSON's own line is spoken when ``spoken_line`` is empty.
        end_hold: Seconds at the end kept for an end card: the beats and the line finish before them,
            and the ending is timed across them.

    Returns:
        The alignment line and the three fields, separated by blank lines. The description reads the
        opening, the pace, each beat on its seconds with the spoken line at its own, then the ending.

    Raises:
        ValueError: The shot JSON has neither beats nor motion.
    """
    speech = plan.get("speech") if isinstance(plan.get("speech"), dict) else {}
    line = spoken_line or (speech.get("line") if plan_line else "")
    plan = _line_unprinted(plan, line)
    if str(line or "").strip() and _speaker(speech, voice) == "narrator":
        plan = _voice_over_only(plan)
    length = action_seconds(seconds, end_hold)
    beats, scale = _beats(plan, length)
    if not beats and not _sentence(plan.get("motion")):
        raise ValueError("the shot plan has no beats")
    start, spoken = _speech(plan.get("speech"), length, spoken_line, voice, language, scale, plan_line, beats)
    if beats:
        opening, *middle, ending = _filtered([
            _sentence(plan.get("opening")), *[_beat(*beat) for beat in beats], _sentence(plan.get("ending"))])
        timed = [(beat[0], text) for beat, text in zip(beats, middle) if text]
        if spoken:
            timed.append((start + 0.001, spoken))
        if length < float(seconds):
            ending = _beat(length, float(seconds), ending or HOLD)
        parts = [opening, PACE, *[text for _, text in sorted(timed, key=lambda item: item[0])], ending]
    else:
        parts = _distinct([_sentence(plan.get(key)) for key in ("opening", "motion", "reveal", "ending")])
        if spoken:
            parts.append(spoken)
    description = " ".join(part for part in parts if part)
    sound = _sentence(plan.get("soundscape")) or "N/A"
    music = _sentence(plan.get("music")) or "N/A"
    first = PAIR.format(seconds=float(seconds)) if two_frames else SINGLE
    return "\n\n".join([
        first,
        f"integrated_multimodal_description: [Shot 1] {description}",
        f"overall_soundscape: {sound}",
        f"non_diegetic_music: {music}",
    ])
