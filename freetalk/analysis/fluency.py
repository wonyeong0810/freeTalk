"""Fluency metrics computed deterministically from word timestamps (never estimated by the LLM)."""

from __future__ import annotations

import re
import statistics
from typing import Any

from ..turn import FILLERS, INCOMPLETE_END_WORDS

PAUSE_MIN = 0.25  # seconds; standard threshold for silent pauses in fluency research
LONG_PAUSE = 1.0
BOUNDARY_PUNCT = ".,!?;:"


def norm_word(text: str) -> str:
    return re.sub(r"[^\w'\-]", "", text.lower()).strip("-'")


def is_filler(text: str) -> bool:
    return norm_word(text) in FILLERS


def is_fragment(text: str) -> bool:
    """Whisper marks cut-off words as 'wor-' in verbatim mode."""
    t = text.strip()
    return t.endswith("-") and bool(norm_word(t))


def mattr(tokens: list[str], window: int = 25) -> float | None:
    """Moving-average type-token ratio: lexical diversity that does not depend on text length."""
    if not tokens:
        return None
    if len(tokens) < window:
        return len(set(tokens)) / len(tokens)
    ratios = [len(set(tokens[i : i + window])) / window for i in range(len(tokens) - window + 1)]
    return sum(ratios) / len(ratios)


def find_repetitions(words: list[str]) -> list[str]:
    """Immediate repetitions of a word or two-word phrase ('I I went', 'I went I went')."""
    seq = [norm_word(w) for w in words if not is_filler(w) and not is_fragment(w)]
    seq = [w for w in seq if w]
    reps: list[str] = []
    i = 0
    while i < len(seq) - 1:
        if i + 3 < len(seq) and seq[i : i + 2] == seq[i + 2 : i + 4]:
            reps.append(" ".join(seq[i : i + 2]))
            i += 4
        elif seq[i] == seq[i + 1]:
            reps.append(seq[i])
            i += 2
        else:
            i += 1
    return reps


def _context(words: list[dict], i: int, before: int = 6, after: int = 4) -> tuple[str, str]:
    left = " ".join(w["text"] for w in words[max(0, i - before + 1) : i + 1])
    right = " ".join(w["text"] for w in words[i + 1 : i + 1 + after])
    return left, right


def analyze_fluency(utterances: list[dict[str, Any]], response_latencies: list[float] | None = None) -> dict[str, Any]:
    """utterances: [{"id", "words": [{"text", "start", "end", "prob"}]}] with absolute times."""
    speaking_time = 0.0
    pause_time = 0.0
    n_words = 0
    filler_counts: dict[str, int] = {}
    runs: list[int] = []
    pauses: list[dict[str, Any]] = []
    repetitions: list[dict[str, Any]] = []
    fragments: list[dict[str, Any]] = []
    content_tokens: list[str] = []
    syllables = 0  # Hangul syllables (Korean speech rate is measured in syllables per minute)

    for u in utterances:
        ws = u["words"]
        if not ws:
            continue
        speaking_time += max(0.0, ws[-1]["end"] - ws[0]["start"])
        run = 0
        for i, w in enumerate(ws):
            if is_filler(w["text"]):
                key = norm_word(w["text"])
                filler_counts[key] = filler_counts.get(key, 0) + 1
                if run:
                    runs.append(run)
                run = 0
            elif is_fragment(w["text"]):
                fragments.append({"utterance": u["id"], "t": w["start"], "text": w["text"]})
            else:
                n_words += 1
                run += 1
                syllables += sum(1 for ch in w["text"] if "가" <= ch <= "힣")
                token = norm_word(w["text"])
                if token:
                    content_tokens.append(token)
            if i + 1 < len(ws):
                gap = ws[i + 1]["start"] - w["end"]
                if gap >= PAUSE_MIN:
                    pause_time += gap
                    if run:
                        runs.append(run)
                    run = 0
                    # ASR punctuation alone is not enough: "I think that. ⏸ the weather" is mid-clause.
                    ends_clause = (w["text"].rstrip()[-1:] in BOUNDARY_PUNCT
                                   and norm_word(w["text"]) not in INCOMPLETE_END_WORDS)
                    kind = "boundary" if ends_clause else "mid_clause"
                    left, right = _context(ws, i)
                    pauses.append({"utterance": u["id"], "t": round(w["end"], 2), "duration": round(gap, 2),
                                   "kind": kind, "before": left, "after": right})
        if run:
            runs.append(run)
        for rep in find_repetitions([w["text"] for w in ws]):
            repetitions.append({"utterance": u["id"], "text": rep})

    n_fillers = sum(filler_counts.values())
    phonation = max(1e-6, speaking_time - pause_time)
    mid = [p for p in pauses if p["kind"] == "mid_clause"]
    long_pauses = sorted((p for p in pauses if p["duration"] >= LONG_PAUSE), key=lambda p: -p["duration"])
    lat = [x for x in (response_latencies or []) if 0 <= x < 30]

    def per100(x: int) -> float | None:
        return round(x * 100 / n_words, 1) if n_words else None

    return {
        "words": n_words,
        "speaking_time_s": round(speaking_time, 1),
        "wpm": round(n_words / (speaking_time / 60), 1) if speaking_time > 0 else None,
        "articulation_wpm": round(n_words / (phonation / 60), 1) if n_words else None,
        "spm": round(syllables / (speaking_time / 60), 1) if syllables and speaking_time > 0 else None,
        "mean_length_of_run": round(statistics.mean(runs), 2) if runs else None,
        "pauses": len(pauses),
        "mid_clause_pauses": len(mid),
        "mid_clause_pause_mean_s": round(statistics.mean(p["duration"] for p in mid), 2) if mid else None,
        "long_pauses": len(long_pauses),
        "long_pause_list": long_pauses[:15],
        "fillers": n_fillers,
        "fillers_per_100": per100(n_fillers),
        "filler_breakdown": dict(sorted(filler_counts.items(), key=lambda kv: -kv[1])),
        "repetitions": len(repetitions),
        "repetition_list": repetitions[:20],
        "fragments": len(fragments),
        "fragment_list": fragments[:20],
        "unique_words": len(set(content_tokens)),
        "mattr": round(mattr(content_tokens), 3) if content_tokens else None,
        "response_latency_mean_s": round(statistics.mean(lat), 2) if lat else None,
        "response_latency_median_s": round(statistics.median(lat), 2) if lat else None,
    }
