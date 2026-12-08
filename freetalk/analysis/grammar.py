"""Grammar and expression analysis by the LLM, with validation against the actual transcript."""

from __future__ import annotations

import re
from typing import Any, Callable

from ..llm import LLMClient
from .fluency import is_filler, is_fragment, norm_word
from .pronunciation import replace_words

ERROR_TYPES = {
    "verb_tense": "시제",
    "verb_form": "동사 형태",
    "subject_verb_agreement": "주어-동사 수일치",
    "article": "관사",
    "preposition": "전치사",
    "plural": "단수/복수",
    "word_order": "어순",
    "word_choice": "단어 선택",
    "collocation": "어울리는 표현",
    "missing_word": "빠진 단어",
    "extra_word": "불필요한 단어",
    "pronoun": "대명사",
    "question_form": "의문문 형태",
    "negation": "부정문",
    "comparative": "비교급",
    "mispronounced": "발음",
    "other": "기타",
}

SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "errors": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "span": {"type": "string"},
                                "type": {"type": "string", "enum": list(ERROR_TYPES)},
                                "correction": {"type": "string"},
                                "explanation_ko": {"type": "string"},
                                "severity": {"type": "string", "enum": ["major", "minor"]},
                            },
                            "required": ["span", "type", "correction", "explanation_ko", "severity"],
                        },
                    },
                    "corrected": {"type": "string"},
                    "natural_alternative": {"type": "string"},
                    "self_corrections": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "errors", "corrected", "natural_alternative", "self_corrections"],
            },
        }
    },
    "required": ["items"],
}

SYSTEM = """You are an expert ESL teacher reviewing the SPOKEN English of a Korean learner, transcribed from a recorded conversation.
For each learner utterance, report real grammar and usage errors.

Rules:
- This is casual speech. Do NOT flag normal spoken features: contractions, sentence fragments that are natural in conversation ("Yeah, pretty good."), starting with "And"/"So", informal words.
- Do NOT flag punctuation or capitalization; they come from speech recognition.
- Names and non-English words are NOT errors: people, places, TV shows, games, brands and software (e.g. "Ollama", "League of Legends"), and Korean words (Hangul or romanized, e.g. "틈만 나면", "Teumman Namyeon"). Never flag, translate, respell or replace them, and keep them exactly as said in "corrected" and "natural_alternative" too.
- A word that makes no sense in context and cannot be a name (often a non-word such as "Burry", "pay melee") is usually a MISPRONOUNCED word written down by the speech recognizer. Korean speakers often say p for f, b for v, l for r (and r for l), s or t for th, d for th, j for z, and confuse long/short vowels. Find the word they most likely meant: it must SOUND almost the same (same number of syllables, same consonants except for these swaps), not merely fit the context ("Burry" -> "very", "pay melee" or "Pamelee" -> "family", "lice" -> "rice", "sink" -> "think"; "Pamelee" -> "parents" would be wrong because it does not sound like it), and report it with type "mispronounced", the heard word(s) as span and the intended word as correction. Use "mispronounced" only for this case.
- "span" must be copied EXACTLY from the utterance text (the smallest part that is wrong). "correction" replaces that span.
- "explanation_ko": one short sentence in Korean explaining why, so the learner can apply it next time. Write Korean in Hangul only: never use Chinese characters (한자) or Japanese.
- severity: "major" if it changes or obscures meaning or is a basic grammar rule; otherwise "minor".
- "corrected": the utterance with only the errors fixed (keep the learner's wording otherwise).
- "natural_alternative": how a native speaker would naturally say the same thing in conversation, keeping the learner's meaning and every name. Use an empty string if the utterance is already natural.
- "self_corrections": phrases in the RAW text where the learner restarted or corrected themselves (e.g. "I go- I went"). Empty list if none.
- Return an item for every utterance id, even if it has no errors."""


def clean_words(words: list[dict[str, Any]]) -> str:
    """Remove fillers, cut-off fragments and immediate repetitions so they are not reported as grammar errors."""
    kept: list[str] = []
    for w in words:
        t = w["text"].strip()
        if not t or is_filler(t) or is_fragment(t):
            continue
        if kept and norm_word(kept[-1]) == norm_word(t) and norm_word(t):
            kept[-1] = t
            continue
        kept.append(t)
    text = " ".join(kept)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([,.!?;:])(?=[,.!?;:])", "", text)
    return text.strip(" ,")


def _span_confidence(span: str, words: list[dict[str, Any]]) -> float | None:
    targets = {norm_word(t) for t in span.split() if norm_word(t)}
    probs = [w["prob"] for w in words if norm_word(w["text"]) in targets]
    return min(probs) if probs else None


def _words_only(s: str) -> list[str]:
    return re.sub(r"[^\w\s']", " ", s.lower()).split()


def validate(item: dict[str, Any], utt: dict[str, Any], low_conf: float) -> dict[str, Any]:
    text = utt["clean"]
    lower = text.lower()
    errors = []
    seen = set()
    for e in item.get("errors", []):
        span = (e.get("span") or "").strip()
        corr = (e.get("correction") or "").strip()
        if not span or span.lower() not in lower or _words_only(span) == _words_only(corr):
            continue  # hallucinated, or only punctuation/capitalization (decided by the ASR, not the learner)
        key = (span.lower(), corr.lower())
        if key in seen:
            continue
        seen.add(key)
        conf = _span_confidence(span, utt["words"])
        errors.append({
            "span": span,
            "correction": corr,
            "type": e.get("type") if e.get("type") in ERROR_TYPES else "other",
            "explanation_ko": (e.get("explanation_ko") or "").strip(),
            "severity": e.get("severity") if e.get("severity") in ("major", "minor") else "minor",
            "asr_confidence": round(conf, 2) if conf is not None else None,
            "uncertain": conf is not None and conf < low_conf,
        })
    natural = (item.get("natural_alternative") or "").strip()
    if natural.lower().strip(".!? ") == text.lower().strip(".!? "):
        natural = ""
    return {
        "id": utt["id"],
        "start": utt["start"],
        "end": utt["end"],
        "original": text,
        "raw": utt["text"],
        "errors": errors,
        "corrected": (item.get("corrected") or text).strip() if errors else text,
        "natural_alternative": natural,
        "self_corrections": [s for s in item.get("self_corrections", []) if isinstance(s, str) and s.strip()],
    }


async def analyze_grammar(llm: LLMClient, utterances: list[dict[str, Any]], *, model: str | None,
                          batch_size: int, low_conf: float, num_ctx: int, max_tokens: int = 8192,
                          extra: dict | None = None, fallback_extra: dict | None = None,
                          progress: Callable[[str], None] | None = None) -> list[dict[str, Any]]:
    """Each batch is tried with `extra` (e.g. thinking on), then once with `fallback_extra` (e.g. thinking off).
    Utterances whose batch fails both times are returned with failed=True, never as "no errors"."""
    for u in utterances:
        u["clean"] = clean_words(u["words"]) or u["text"]
    results: list[dict[str, Any]] = []
    todo = [u for u in utterances if len(u["clean"].split()) >= 2]
    for i in range(0, len(todo), batch_size):
        batch = todo[i : i + batch_size]
        lines = []
        for u in batch:
            lines.append(f'id: {u["id"]}\nAI said before: "{u.get("context", "")}"\n'
                         f'Learner (cleaned): "{u["clean"]}"\nLearner (raw, with hesitations): "{u["text"]}"')
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "\n\n".join(lines)}]
        by_id: dict[str, Any] | None = None
        for attempt, ex in enumerate((extra, extra if fallback_extra is None else fallback_extra)):
            try:
                data = await llm.complete_json(messages, SCHEMA, model=model, num_ctx=num_ctx,
                                               max_tokens=max_tokens, extra=ex)
                by_id = {str(it.get("id")): it for it in data.get("items", []) if isinstance(it, dict)}
                break
            except Exception as e:  # noqa: BLE001 - malformed or truncated output
                if progress and attempt == 0:
                    progress(f"  다시 시도하는 중 ({e})")
        for u in batch:
            item = validate((by_id or {}).get(u["id"], {}), u, low_conf)
            if by_id is None or u["id"] not in by_id:
                item["failed"] = True
            results.append(item)
    return results


SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "overall_ko": {"type": "string"},
        "strengths_ko": {"type": "array", "items": {"type": "string"}},
        "priorities_ko": {"type": "array", "items": {"type": "string"}},
        "fluency_comment_ko": {"type": "string"},
        "pronunciation_comment_ko": {"type": "string"},
    },
    "required": ["overall_ko", "strengths_ko", "priorities_ko", "fluency_comment_ko", "pronunciation_comment_ko"],
}

SUMMARY_SYSTEM = """You are an encouraging but honest English speaking coach for a Korean learner.
Write the feedback in natural Korean, in Hangul only: never use Chinese characters (한자) or Japanese.
Use ONLY the numbers and examples provided; never invent numbers. Never mention JSON field names (like unique_words);
use plain Korean terms instead: 필러 for um/uh, 말 속도, 쉼, 반복, 어휘 다양도.
Every example you give must be quoted from the learner's actual utterances or the error/pause examples provided; never make up example sentences the learner did not say.
- overall_ko: 2-3 sentences summarising this conversation.
- strengths_ko: 2-3 specific things the learner did well.
- priorities_ko: up to 3 concrete things to fix first, most important first, each with an example from the data. Give fewer if there are fewer real issues; do not pad with generic advice.
- fluency_comment_ko: 1-2 sentences interpreting the fluency numbers (speed, pauses, fillers, repetitions).
- pronunciation_comment_ko: 1-2 sentences on the pronunciation check (sounds that came out as other sounds, with the words). If no pronunciation data or no issues, say briefly that no typical confusion was found. A pronunciation issue may be one of the priorities if it repeats."""


async def summarize(llm: LLMClient, fluency: dict[str, Any], grammar: list[dict[str, Any]], *,
                    pronunciation: dict[str, Any] | None = None, model: str | None, num_ctx: int, max_tokens: int = 8192,
                    extra: dict | None = None, fallback_extra: dict | None = None) -> dict[str, Any]:
    grammar = [g for g in grammar if not g.get("failed")]
    # Words the recognizer wrote wrongly because of pronunciation ("Burry" for "very"): quote the intended
    # word, otherwise the summary praises or corrects a sentence the learner never said.
    misheard: dict[str, list[tuple[str, str]]] = {}
    for i in (pronunciation or {}).get("issues", []):
        if i.get("source") == "transcript":
            misheard.setdefault(i["utt"], []).append((i["heard_as"], i["word"]))

    def as_meant(g: dict[str, Any], text: str) -> str:
        for heard, word in misheard.get(g["id"], []):
            text = replace_words(text, heard, word)
        return text

    counts: dict[str, int] = {}
    examples = []
    for g in grammar:
        for e in g["errors"]:
            counts[e["type"]] = counts.get(e["type"], 0) + 1
            if len(examples) < 15:
                examples.append({"said": as_meant(g, g["original"]), "error": e["span"], "fix": e["correction"],
                                 "type": e["type"]})
    # unique_words is left out: the model kept calling that count "어휘 다양도" (that is mattr)
    flu = {k: v for k, v in fluency.items() if not k.endswith("_list") and k != "unique_words"}
    payload = {
        "learner_utterances": [as_meant(g, g["raw"]) for g in grammar],
        "natural_alternatives": [{"said": as_meant(g, g["original"]), "natural": g["natural_alternative"]}
                                 for g in grammar if g["natural_alternative"]][:10],
        "utterances": len(grammar),
        "utterances_without_errors": sum(1 for g in grammar if not g["errors"]),
        "error_counts_by_type": counts,
        "error_examples": examples,
        "fluency": flu,
        "long_pause_examples": [{"before": p["before"], "after": p["after"], "seconds": p["duration"]}
                                for p in fluency.get("long_pause_list", [])[:5]],
    }
    if pronunciation and "error" not in pronunciation:
        payload["pronunciation"] = {
            "words_checked": pronunciation.get("scored_words"),
            "words_with_issues": pronunciation.get("words_with_issues"),
            "sound_confusions": [{"sound": g["label"], "times": g["count"], "words": g["words"][:5]}
                                 for g in pronunciation.get("by_type", [])[:6]],
        }
    import json

    messages = [{"role": "system", "content": SUMMARY_SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    try:
        return await llm.complete_json(messages, SUMMARY_SCHEMA, model=model, num_ctx=num_ctx,
                                       max_tokens=max_tokens, extra=extra)
    except Exception:  # noqa: BLE001
        if fallback_extra is None:
            raise
        return await llm.complete_json(messages, SUMMARY_SCHEMA, model=model, num_ctx=num_ctx,
                                       max_tokens=max_tokens, extra=fallback_extra)
