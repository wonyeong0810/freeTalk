"""Text utilities for the speaking pipeline: incremental sentence chunking, TTS cleanup, heard-text truncation."""

from __future__ import annotations

import re
from typing import Iterable, Mapping

ABBREVIATIONS = frozenset(
    {"mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.", "e.g.", "i.e.",
     "a.m.", "p.m.", "u.s.", "u.k.", "no.", "approx."}
)

_SENTENCE_END = re.compile(r"[.!?…]+[\"')\]]*\s+")
_CLAUSE_BREAK = re.compile(r"[,;:—]\s+")
_EMPHASIS = re.compile(r"(\*\*|__)(.+?)\1")
_STAGE_DIRECTION = re.compile(r"\*[^*]+\*|\[[^\]]*\]|\([^)]*\)")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.!?;:])")
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F900-\U0001F9FF‍️]+"
)
_MARKDOWN = re.compile(r"[#*_`~>|]")


class SentenceChunker:
    """Splits a streaming LLM reply into speakable chunks as early as possible.

    A chunk is emitted at each sentence end; a long first sentence is also split at a
    clause break so the first audio starts sooner.
    """

    def __init__(self, first_clause_words: int = 10, max_clause_words: int = 24):
        self._buf = ""
        self._emitted = 0
        self.first_clause_words = first_clause_words
        self.max_clause_words = max_clause_words

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        while True:
            chunk = self._next_chunk()
            if chunk is None:
                break
            out.append(chunk)
        return out

    def flush(self) -> list[str]:
        rest = self._buf.strip()
        self._buf = ""
        return [rest] if rest else []

    def _next_chunk(self) -> str | None:
        for m in _SENTENCE_END.finditer(self._buf):
            candidate = self._buf[: m.end()].strip()
            last = candidate.split()[-1].lower() if candidate.split() else ""
            if last in ABBREVIATIONS:
                continue
            self._buf = self._buf[m.end():]
            self._emitted += 1
            return candidate
        limit = self.first_clause_words if self._emitted == 0 else self.max_clause_words
        if len(self._buf.split()) > limit:
            breaks = list(_CLAUSE_BREAK.finditer(self._buf))
            if breaks:
                m = breaks[-1]
                candidate = self._buf[: m.end()].strip()
                if len(candidate.split()) >= 4:
                    self._buf = self._buf[m.end():]
                    self._emitted += 1
                    return candidate
        return None


def clean_for_tts(text: str) -> str:
    """Remove things that should not be spoken: stage directions, emoji, markdown."""
    text = _EMPHASIS.sub(r"\2", text)
    text = _STAGE_DIRECTION.sub(" ", text)
    text = _EMOJI.sub(" ", text)
    text = _MARKDOWN.sub("", text)
    return _SPACE_BEFORE_PUNCT.sub(r"\1", " ".join(text.split()))


def heard_text(chunks: Iterable[tuple[int, str, int]], played: Mapping[int, int]) -> tuple[str, bool]:
    """Reconstruct what the learner actually heard before playback stopped.

    chunks: (chunk_id, text, n_samples) in playback order.
    played: chunk_id -> samples rendered.
    Returns (text, complete) where complete is False if a chunk was cut mid-way.
    """
    parts: list[str] = []
    for cid, text, n in chunks:
        p = played.get(cid, 0)
        if n > 0 and p >= n:
            parts.append(text)
            continue
        if p > 0 and n > 0:
            words = text.split()
            k = int(round(len(words) * p / n))
            if k > 0:
                parts.append(" ".join(words[:k]))
            return " ".join(parts), False
        break
    return " ".join(parts), True
