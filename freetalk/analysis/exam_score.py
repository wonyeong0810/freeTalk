"""Estimated test score for exam-mode sessions (IELTS Academic, TOEFL iBT, TOEIC Speaking).

Read-aloud and listen-and-repeat accuracy is computed in code; the rubric scores come from the LLM, given the
questions, the verbatim answers and the measured fluency, grammar and pronunciation numbers.
"""

from __future__ import annotations

import json
import math
from difflib import SequenceMatcher
from typing import Any

from ..llm import LLMClient
from .fluency import is_filler, norm_word

RUBRICS: dict[str, dict[str, Any]] = {
    "ielts": {
        "scale": "IELTS band 0-9 in steps of 0.5",
        "criteria": ["Fluency and Coherence", "Lexical Resource", "Grammatical Range and Accuracy",
                     "Pronunciation"],
        "min": 0, "max": 9, "step": 0.5,
        "guide": "Use the public IELTS Speaking band descriptors. Overall = mean of the four criteria, rounded "
                 "to the nearest 0.5. Short answers without development lower Fluency and Coherence. "
                 "Part 2 should last close to two minutes.",
    },
    "toefl": {
        "scale": "TOEFL iBT Speaking band 1-6 in steps of 0.5 (2026 scale)",
        "criteria": ["Listen and Repeat", "Delivery", "Language Use", "Topic Development"],
        "min": 1, "max": 6, "step": 0.5,
        "guide": "Listen and Repeat is mostly the measured repeat accuracy. Interview answers are judged on "
                 "clear, fluid delivery, range and accuracy of grammar and vocabulary, and full, connected "
                 "answers to each question within 45 seconds.",
    },
    "toeic": {
        "scale": "TOEIC Speaking score 0-200 in steps of 10 (proficiency level 1-8)",
        "criteria": ["Pronunciation and Intonation", "Relevance and Completeness", "Grammar and Vocabulary",
                     "Opinion Development"],
        "min": 0, "max": 200, "step": 10,
        "guide": "Criteria scores use 0-200 as well. Read-aloud items reflect pronunciation and the measured "
                 "read accuracy. Questions 8-10 must use the correct details from the information shown. "
                 "Question 11 needs a clear opinion with reasons and an example.",
    },
}

SYSTEM = """You are an experienced, strict but fair speaking examiner. Estimate the learner's score for the test
described in the input, using the official public rubric for that test. The answers are verbatim speech-recognition
transcripts (fillers and repetitions included); speech-recognition errors on unusual words are possible.
Base the score on the evidence: the answers, how long they spoke, unanswered questions, and the measured numbers.
Write every comment in Korean, concrete and short, quoting the learner's words where useful. Reply with JSON only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "overall": {"type": "number"},
        "criteria": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "score": {"type": "number"}, "comment_ko": {"type": "string"}},
            "required": ["name", "score", "comment_ko"]}},
        "questions": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "comment_ko": {"type": "string"}, "better_answer": {"type": "string"}},
            "required": ["id", "comment_ko", "better_answer"]}},
        "advice_ko": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["overall", "criteria", "questions", "advice_ko"],
}


def _tokens(text: str) -> list[str]:
    return [w for w in (norm_word(t) for t in text.split()) if w and not is_filler(w)]


def reference_accuracy(reference: str, said: str) -> float:
    """Share of reference words the learner produced in order (0-100)."""
    ref, got = _tokens(reference), _tokens(said)
    if not ref:
        return 0.0
    matched = sum(b.size for b in SequenceMatcher(a=ref, b=got, autojunk=False).get_matching_blocks())
    return round(100 * matched / len(ref), 1)


def answers_by_step(exam: dict[str, Any], transcript_turns: list[dict[str, Any]],
                    utterances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per answer step: question, verbatim answer (or none), spoken time, accuracy for repeat tasks."""
    qid_of = {t["id"]: t.get("qid") for t in transcript_turns if t["role"] == "user"}
    said: dict[str, list[dict[str, Any]]] = {}
    for u in utterances:
        if qid_of.get(u["id"]):
            said.setdefault(qid_of[u["id"]], []).append(u)
    rows = []
    for s in exam["steps"]:
        if not s["limit_s"]:
            continue
        us = said.get(s["id"], [])
        text = " ".join(u["text"] for u in us).strip()
        row = {"id": s["id"], "part": s["part"], "question": s["question"], "limit_s": s["limit_s"],
               "answer": text, "spoken_s": round(sum(u["end"] - u["start"] for u in us), 1),
               "utterances": [u["id"] for u in us]}
        if s.get("reference"):
            row["reference"] = s["reference"]
            row["accuracy_pct"] = reference_accuracy(s["reference"], text)
        rows.append(row)
    return rows


def _snap(v: float, rubric: dict[str, Any]) -> float:
    step = rubric["step"]
    v = min(rubric["max"], max(rubric["min"], float(v)))
    v = math.floor(v / step + 0.5) * step  # IELTS: .25 rounds up to .5, .75 to the next band
    return int(v) if float(v).is_integer() else v


def toeic_level(score: float) -> int:
    for lvl, lo in ((8, 190), (7, 160), (6, 130), (5, 110), (4, 80), (3, 60), (2, 40)):
        if score >= lo:
            return lvl
    return 1


async def score_exam(llm: LLMClient, exam: dict[str, Any], rows: list[dict[str, Any]], *,
                     fluency: dict[str, Any], accuracy: dict[str, Any], pronunciation: dict[str, Any] | None,
                     model: str | None, num_ctx: int, max_tokens: int, extra: dict | None = None,
                     fallback_extra: dict | None = None) -> dict[str, Any]:
    rubric = RUBRICS[exam["exam"]]
    repeat = [r["accuracy_pct"] for r in rows if "accuracy_pct" in r]
    payload = {
        "test": exam["label"], "scale": rubric["scale"], "criteria": rubric["criteria"], "guide": rubric["guide"],
        "answers": [{k: r[k] for k in ("id", "part", "question", "limit_s", "answer", "spoken_s", "accuracy_pct")
                     if k in r} for r in rows],
        "unanswered": [r["id"] for r in rows if not r["answer"]],
        "measured": {
            "words_per_minute": fluency.get("wpm"), "fillers_per_100_words": fluency.get("fillers_per_100"),
            "pauses_over_1s": fluency.get("long_pauses"), "mean_words_between_pauses": fluency.get("mean_length_of_run"),
            "grammar_errors_per_100_words": accuracy.get("errors_per_100_words"),
            "error_free_answers_pct": accuracy.get("error_free_ratio_pct"),
            "clear_words_pct": (pronunciation or {}).get("clear_ratio_pct"),
            "repeat_or_read_accuracy_pct": round(sum(repeat) / len(repeat), 1) if repeat else None,
        },
    }
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    try:
        out = await llm.complete_json(messages, SCHEMA, model=model, num_ctx=num_ctx, max_tokens=max_tokens,
                                      extra=extra)
    except Exception:  # noqa: BLE001
        if fallback_extra is None:
            raise
        out = await llm.complete_json(messages, SCHEMA, model=model, num_ctx=num_ctx, max_tokens=max_tokens,
                                      extra=fallback_extra)
    criteria = [{"name": c["name"], "score": _snap(c["score"], rubric), "comment_ko": c["comment_ko"]}
                for c in out.get("criteria", []) if c.get("name")]
    if exam["exam"] == "ielts" and criteria:
        overall = _snap(sum(c["score"] for c in criteria) / len(criteria), rubric)
    else:
        overall = _snap(out.get("overall", 0), rubric)
    comments = {q["id"]: q for q in out.get("questions", [])}
    result = {
        "exam": exam["exam"], "label": exam["label"], "scale": rubric["scale"], "overall": overall,
        "criteria": criteria, "advice_ko": out.get("advice_ko", []),
        "questions": [{**r, "comment_ko": comments.get(r["id"], {}).get("comment_ko", ""),
                       "better_answer": comments.get(r["id"], {}).get("better_answer", "")} for r in rows],
    }
    if exam["exam"] == "toeic":
        result["level"] = toeic_level(overall)
    return result
