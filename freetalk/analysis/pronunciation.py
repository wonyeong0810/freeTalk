"""Pronunciation check (post-session): phoneme-level scoring against the words the learner said.

1. The verbatim transcript's words are turned into reference phonemes with espeak (en-us).
2. A phoneme recognizer (wav2vec2, espeak phoneme vocabulary) gives per-frame phoneme probabilities.
3. The reference phonemes are force-aligned to the audio (CTC), so each phoneme gets its own frames.
4. For sounds Korean learners commonly confuse (r/l, f/p, v/b, th/s, z/j, long/short vowels ...), the
   intended phoneme is compared with its usual substitutes on those frames. Only a clear win of the
   substitute is reported, so native-like speech produces (almost) no findings.

The reference is what Whisper heard, so a mispronunciation Whisper itself wrote down as another word
(e.g. "sink" for "think") cannot be detected; this check is deliberately conservative.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

import numpy as np

from .fluency import is_filler, is_fragment

MODEL_ID = "facebook/wav2vec2-lv-60-espeak-cv-ft"
RATE = 16000
FRAME_S = 0.02  # wav2vec2 output stride (320 samples)

# intended phoneme -> substitutes typical for Korean speakers of English
CONFUSIONS: dict[str, list[str]] = {
    "ɹ": ["l"],
    "l": ["ɹ"],
    "f": ["p", "h"],
    "v": ["b"],
    "θ": ["s", "t"],
    "ð": ["d", "z"],
    "z": ["dʒ", "s"],
    "dʒ": ["z"],
    "s": ["ʃ"],
    "ʒ": ["dʒ"],
    "iː": ["ɪ"],
    "ɪ": ["iː"],
    "æ": ["ɛ"],
    "ʊ": ["uː"],
    "ɑː": ["oʊ", "ɔː"],
    "oʊ": ["ɔː", "o"],
}

NAMES = {
    "ɹ": "r", "l": "l", "f": "f", "p": "p", "h": "h", "v": "v", "b": "b", "θ": "th(θ)", "s": "s", "t": "t",
    "ð": "th(ð)", "d": "d", "z": "z", "dʒ": "j(dʒ)", "ʃ": "sh(ʃ)", "ʒ": "zh(ʒ)", "iː": "긴 '이'(iː)",
    "ɪ": "짧은 '이'(ɪ)", "æ": "'애'(æ)", "ɛ": "'에'(ɛ)", "ʊ": "짧은 '우'(ʊ)", "uː": "긴 '우'(uː)",
    "ɑː": "'아'(ɑ)", "oʊ": "'오우'(oʊ)", "ɔː": "'오'(ɔ)", "o": "'오'(o)",
}

TIPS: dict[tuple[str, str], str] = {
    ("ɹ", "l"): "r은 혀끝을 입천장에 대지 말고 뒤로 살짝 말아서 내세요.",
    ("l", "ɹ"): "l은 혀끝을 윗니 뒤 잇몸에 확실히 붙였다 떼세요.",
    ("f", "p"): "f는 윗니를 아랫입술에 가볍게 대고 바람을 내보내세요. 두 입술을 붙이면 p가 됩니다.",
    ("f", "h"): "f는 윗니를 아랫입술에 대고 바람을 내보내세요.",
    ("v", "b"): "v는 윗니를 아랫입술에 대고 목을 울리며 내세요. 두 입술을 붙이면 b가 됩니다.",
    ("θ", "s"): "th(θ)는 혀끝을 윗니와 아랫니 사이에 살짝 내밀고 바람을 내보내세요.",
    ("θ", "t"): "th(θ)는 혀로 막지 말고 혀끝을 이 사이에 둔 채 바람을 흘려보내세요.",
    ("ð", "d"): "th(ð)는 혀끝을 이 사이에 두고 목을 울리며 내세요.",
    ("ð", "z"): "th(ð)는 혀끝을 이 사이에 두고 목을 울리며 내세요.",
    ("z", "dʒ"): "z는 혀를 입천장에 붙이지 말고 '즈' 소리를 벌처럼 길게 울리세요.",
    ("z", "s"): "z는 s와 같은 자리에서 목을 울리며 내세요.",
    ("dʒ", "z"): "j(dʒ)는 혀를 입천장에 붙였다 떼며 '쥐'처럼 내세요.",
    ("s", "ʃ"): "s는 '쉬'가 되지 않게, 입술을 내밀지 말고 혀끝 쪽으로 바람을 내세요 (see/she 구분).",
    ("ʒ", "dʒ"): "zh(ʒ)는 혀를 붙이지 않고 '쥐'를 부드럽게 흘리듯 내세요.",
    ("iː", "ɪ"): "긴 '이'(iː)는 입꼬리를 양옆으로 당기고 길게 내세요 (sheep).",
    ("ɪ", "iː"): "짧은 '이'(ɪ)는 힘을 빼고 '이'와 '에' 중간으로 짧게 내세요 (ship).",
    ("æ", "ɛ"): "'애'(æ)는 입을 위아래로 크게 벌리고 내세요 (bad/bed 구분).",
    ("ʊ", "uː"): "짧은 '우'(ʊ)는 입술에 힘을 빼고 짧게 내세요 (full/fool 구분).",
    ("ɑː", "oʊ"): "'아'(ɑ)는 입을 크게 벌리고 내세요 (hot은 '핫'에 가깝습니다).",
    ("ɑː", "ɔː"): "'아'(ɑ)는 입술을 둥글게 하지 말고 크게 벌리세요.",
    ("oʊ", "ɔː"): "'오우'(oʊ)는 '오'에서 '우'로 입술을 움직이며 내세요 (go는 '고우').",
    ("oʊ", "o"): "'오우'(oʊ)는 '오'에서 '우'로 입술을 움직이며 내세요 (go는 '고우').",
}

MARGIN = 1.0  # substitute must be e^1 ≈ 2.7x more likely than the intended phoneme


def norm_token(word: str) -> str:
    return re.sub(r"[^a-z']", "", word.lower().strip("-"))


class G2P:
    """English words -> espeak phonemes (cached)."""

    def __init__(self) -> None:
        import espeakng_loader
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        from phonemizer.separator import Separator

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        self._backend = EspeakBackend("en-us", with_stress=False)
        self._sep = Separator(phone=" ", word="", syllable="")
        self._cache: dict[str, list[str]] = {}

    def __call__(self, words: list[str]) -> list[list[str]]:
        todo = sorted({w for w in words if w and w not in self._cache})
        if todo:
            for w, ph in zip(todo, self._backend.phonemize(todo, separator=self._sep, strip=True)):
                self._cache[w] = ph.split()
        return [self._cache.get(w, []) if w else [] for w in words]


class PhonemeModel:
    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        self.torch = torch
        self.device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCTC.from_pretrained(MODEL_ID, dtype=dtype).to(self.device).eval()
        self.dtype = dtype
        self.vocab: dict[str, int] = self.processor.tokenizer.get_vocab()
        self.blank = self.processor.tokenizer.pad_token_id

    def log_probs(self, audio: np.ndarray):
        torch = self.torch
        x = self.processor(audio, sampling_rate=RATE, return_tensors="pt").input_values
        with torch.no_grad():
            logits = self.model(x.to(self.device, self.dtype)).logits[0]
        return torch.log_softmax(logits.float(), dim=-1).cpu()

    def ids(self, phones: list[str]) -> list[int]:
        out = []
        for p in phones:
            if p in self.vocab:
                out.append(self.vocab[p])
            else:  # unknown multi-symbol phoneme: fall back to its parts
                out.extend(self.vocab[c] for c in p if c in self.vocab)
        return out


class PronunciationScorer:
    def __init__(self, device: str = "cuda"):
        self.g2p = G2P()
        self.model = PhonemeModel(device)

    def score_utterance(self, audio: np.ndarray, utt: dict[str, Any]) -> dict[str, Any] | None:
        """audio: the whole session at 16 kHz; utt: verbatim utterance with absolute word times."""
        import torch
        import torchaudio.functional as F

        m = self.model
        seg_start = max(0.0, utt["start"] - 0.15)
        seg = audio[int(seg_start * RATE): int((utt["end"] + 0.15) * RATE)]
        if len(seg) < RATE // 4:
            return None
        words = utt["words"]
        phones = self.g2p([norm_token(w["text"]) for w in words])
        targets: list[int] = []
        owners: list[tuple[int, str]] = []  # (word index, phoneme) per target
        for wi, ph in enumerate(phones):
            for p in ph:
                for tid in m.ids([p]):
                    targets.append(tid)
                    owners.append((wi, p))
        if not targets:
            return None
        lp = m.log_probs(seg)
        if lp.shape[0] < len(targets) * 2:
            return None
        try:
            ali, scores = F.forced_align(lp[None], torch.tensor([targets], dtype=torch.int32), blank=m.blank)
        except Exception:  # noqa: BLE001 - audio too short for the transcript, etc.
            return None
        spans = F.merge_tokens(ali[0], scores[0].exp())
        if len(spans) != len(targets):
            return None

        word_post: dict[int, list[float]] = {}
        word_frames: dict[int, list[int]] = {}
        issues = []
        for span, (wi, phone) in zip(spans, owners):
            frames = lp[span.start: span.end]
            target_lp = float(frames[:, span.token].mean())
            word_post.setdefault(wi, []).append(float(np.exp(target_lp)))
            word_frames.setdefault(wi, []).extend([span.start, span.end])
            w = words[wi]
            if phone not in CONFUSIONS or is_filler(w["text"]) or is_fragment(w["text"]):
                continue
            best_alt, best_lp = None, -1e9
            for alt in CONFUSIONS[phone]:
                if alt in m.vocab:
                    alt_lp = float(frames[:, m.vocab[alt]].mean())
                    if alt_lp > best_lp:
                        best_alt, best_lp = alt, alt_lp
            if best_alt is not None and best_lp - target_lp > MARGIN:
                issues.append({"wi": wi, "expected": phone, "heard": best_alt,
                               "strength": round(best_lp - target_lp, 2)})

        by_wi: dict[int, dict[str, Any]] = {}
        for wi, w in enumerate(words):
            if wi not in word_post or is_filler(w["text"]) or is_fragment(w["text"]):
                continue
            f = word_frames[wi]
            by_wi[wi] = {"word": w["text"].strip(" ,.!?"), "t": round(seg_start + min(f) * FRAME_S, 2),
                         "end": round(seg_start + max(f) * FRAME_S, 2),
                         "clarity": round(float(np.mean(word_post[wi])), 3), "phones": phones[wi]}
        out_words = list(by_wi.values())
        found = []
        for it in issues:
            ow = by_wi.get(it["wi"])
            if ow is None:
                continue
            found.append({"utt": utt["id"], "word": ow["word"], "t": ow["t"], "end": ow["end"],
                          "phones": ow["phones"], "expected": it["expected"], "heard": it["heard"],
                          "strength": it["strength"]})
        return {"words": out_words, "issues": found}


VOWEL_CHARS = set("aeiouəɪʊɛæɑɔʌɜɚᵻɐɒ")


def is_vowel(phone: str) -> bool:
    return any(c in VOWEL_CHARS for c in phone)


def sound_confusions(intended: list[str], heard: list[str]) -> tuple[list[tuple[str, str]], int]:
    """Compare phoneme strings of the intended word and of what was heard.

    Returns (known confusions as (expected, heard) pairs, number of other consonant differences).
    Vowel differences are tolerated (spelling-based transcripts of odd words are vague about vowels).
    """

    pairs: list[tuple[str, str]] = []
    other = 0
    for tag, i1, i2, j1, j2 in SequenceMatcher(a=intended, b=heard, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        a, b = intended[i1:i2], heard[j1:j2]
        if tag == "replace" and len(a) == len(b):
            for e, h in zip(a, b):
                if h in CONFUSIONS.get(e, []):
                    pairs.append((e, h))
                elif not (is_vowel(e) and is_vowel(h)):
                    other += 1
        else:
            other += sum(1 for x in a + b if not is_vowel(x))
    return pairs, other


def misheard_words(grammar: list[dict[str, Any]], utterances: list[dict[str, Any]], g2p: G2P
                   ) -> list[dict[str, Any]]:
    """Move "grammar" errors that are really mispronunciations into pronunciation issues (mutates grammar).

    The speech recognizer writes a mispronounced word as whatever it heard ("very" said as "bery" becomes
    "Burry"), so it reaches the grammar step as a strange word. The LLM marks such cases "mispronounced"
    with the intended word; a word_choice error whose sounds differ only by a typical confusion is
    treated the same way.
    """
    words_by_utt = {u["id"]: u["words"] for u in utterances}
    moved = []
    for g in grammar:
        keep, fixes = [], []
        for e in g["errors"]:
            heard_ph = [p for w in e["span"].split() for p in g2p([norm_token(w)])[0]]
            meant_ph = [p for w in e["correction"].split() for p in g2p([norm_token(w)])[0]]
            pairs, other = sound_confusions(meant_ph, heard_ph) if heard_ph and meant_ph else ([], 99)
            phonetic = bool(pairs) and other == 0
            if e["type"] == "mispronounced" or (e["type"] == "word_choice" and phonetic):
                t, end = _span_time(e["span"], words_by_utt.get(g["id"], []), g)
                for exp, heard in pairs or [("", "")]:
                    moved.append({"utt": g["id"], "word": e["correction"], "heard_as": e["span"], "t": t,
                                  "end": end, "phones": meant_ph, "expected": exp, "heard": heard,
                                  "strength": None, "source": "transcript"})
                fixes.append((e["span"], e["correction"]))
            else:
                keep.append(e)
        if fixes:
            g["errors"] = keep
            base = g["corrected"] if keep else g["original"]
            for span, correction in fixes:
                base = replace_words(base, span, correction)
            g["corrected"] = base
            g["natural_alternative"] = _drop_misheard_alternative(
                g.get("natural_alternative", ""), base, [c for _, c in fixes])
    return moved


def replace_words(text: str, span: str, correction: str) -> str:
    """Replace the misheard words in text with the intended words (case-insensitive, whole words)."""
    pattern = r"\b" + r"\s+".join(re.escape(t) for t in span.split()) + r"\b"
    return re.sub(pattern, lambda _: correction, text, count=1, flags=re.IGNORECASE)


def _drop_misheard_alternative(alternative: str, corrected: str, intended: list[str]) -> str:
    """Drop a "more natural" rewrite that only changes the misheard words.

    The LLM wrote the rewrite from the wrong transcript, so it either repeats the pronunciation fix
    ("Pamelee" → "family") or drops a word it could not read ("My Burry favorite" → "My favorite").
    Neither is an expression tip. A rewrite that also changes other words is kept.
    """
    if not alternative:
        return alternative
    base = [norm_token(t) for t in corrected.split() if norm_token(t)]
    alt = [norm_token(t) for t in alternative.split() if norm_token(t)]
    meant = {norm_token(t) for w in intended for t in w.split()}
    for tag, i1, i2, _j1, _j2 in SequenceMatcher(a=base, b=alt, autojunk=False).get_opcodes():
        if tag != "equal" and not (i2 > i1 and set(base[i1:i2]) <= meant):
            return alternative
    return ""


def _span_time(span: str, words: list[dict[str, Any]], g: dict[str, Any]) -> tuple[float, float]:
    toks = [norm_token(t) for t in span.split()]
    norm = [norm_token(w["text"]) for w in words]
    for i in range(len(norm) - len(toks) + 1):
        if norm[i: i + len(toks)] == toks:
            return words[i]["start"], words[i + len(toks) - 1]["end"]
    return g["start"], g["end"]


def summarize_pronunciation(results: list[dict[str, Any]], extra_issues: list[dict[str, Any]] = ()
                            ) -> dict[str, Any]:
    words = [w for r in results for w in r["words"]]
    # Acoustic findings on a word the recognizer wrote down wrongly compare against the wrong reference: drop them.
    misheard = {(i["utt"], norm_token(t)) for i in extra_issues for t in i["heard_as"].split()}
    issues = [i for r in results for i in r["issues"] if (i["utt"], norm_token(i["word"])) not in misheard]
    issues += list(extra_issues)
    for i in issues:
        if i["expected"]:
            i["label"] = f'{NAMES.get(i["expected"], i["expected"])} → {NAMES.get(i["heard"], i["heard"])}'
        else:
            i["label"] = "다른 단어처럼 들림"
        i["tip"] = TIPS.get((i["expected"], i["heard"]), "")
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for i in issues:
        g = groups.setdefault((i["expected"], i["heard"]), {
            "expected": i["expected"], "heard": i["heard"], "label": i["label"], "tip": i["tip"],
            "count": 0, "words": []})
        g["count"] += 1
        shown = f"{i['word']} ('{i['heard_as']}'로 들림)" if i.get("heard_as") else i["word"]
        if shown.lower() not in [w.lower() for w in g["words"]]:
            g["words"].append(shown)
    bad_words = {(i["utt"], i["t"]) for i in issues}
    n = max(len(words), len(bad_words))
    return {
        "scored_words": n,
        "words_with_issues": len(bad_words),
        "clear_ratio_pct": round(100 * (n - len(bad_words)) / n, 1) if n else None,
        "clarity_pct": round(100 * float(np.mean([w["clarity"] for w in words])), 1) if n else None,
        "issues": sorted(issues, key=lambda i: i["t"]),
        "by_type": sorted(groups.values(), key=lambda g: -g["count"]),
    }


def score_pronunciation(audio: np.ndarray, utterances: list[dict[str, Any]], scorer: PronunciationScorer
                        ) -> list[dict[str, Any]]:
    """Blocking (GPU); run it in a worker thread. Summarize with summarize_pronunciation()."""
    return [r for u in utterances if (r := scorer.score_utterance(audio, u)) is not None]
