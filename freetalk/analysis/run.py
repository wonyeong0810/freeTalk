"""Post-session analysis: verbatim re-transcription, fluency metrics, grammar analysis, report."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Callable

from ..audio import load_audio
from ..config import Config
from ..dialog import Transcript
from ..events import read_events
from ..llm import LLMClient
from . import report
from .fluency import analyze_fluency
from .grammar import analyze_grammar, summarize

# Priming Whisper with a disfluent prompt makes it keep fillers, repetitions and cut-off words.
VERBATIM_PROMPT = ("Umm, let me think like, hmm... Okay, here's what I'm, like, thinking. "
                   "I- I went to the, uh, the store, and, um, I bought, uh, some stuff.")


def retranscribe(user_wav: Path, transcript: Transcript, cfg: Config,
                 progress: Callable[[str], None] = print, asr: Any = None) -> list[dict[str, Any]]:
    """Blocking; run it in a worker thread. Pass `asr` to reuse an already loaded model of the same size."""
    from ..models import WhisperASR

    own = asr is None
    if own:
        progress(f"정밀 음성 인식 모델 로드 중 ({cfg.analysis.asr_model})")
        asr = WhisperASR(cfg.asr, model=cfg.analysis.asr_model)
    audio = load_audio(user_wav, 16000)
    utterances = []
    last_ai = ""
    users = [t for t in transcript.turns if t["role"] == "user"]
    for k, turn in enumerate(transcript.turns):
        if turn["role"] == "ai":
            last_ai = turn["text"]
            continue
        progress(f"내 발화 다시 듣는 중 ({len(utterances) + 1}/{len(users)})")
        a = max(0.0, turn["audio_start"] - 0.15)
        b = turn["audio_end"] + 0.35
        seg = audio[int(a * 16000) : int(b * 16000)]
        if len(seg) < 1600:
            continue
        res = asr.transcribe(seg, words=True, prompt=VERBATIM_PROMPT, beam_size=cfg.analysis.asr_beam_size)
        words = [{"text": w.text, "start": round(w.start + a, 3), "end": round(w.end + a, 3),
                  "prob": round(w.prob, 3)} for w in res.words if w.text]
        if not words:
            continue
        utterances.append({
            "id": turn["id"], "text": res.text, "realtime_text": turn["text"], "words": words,
            "start": words[0]["start"], "end": words[-1]["end"], "context": last_ai,
        })
    if own:
        del asr
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    return utterances


def response_latencies(events: list[dict[str, Any]], utterances: list[dict[str, Any]]) -> list[float]:
    """Seconds from the end of an AI turn to the learner's first word (excluding barge-ins)."""
    ends = [e["audio_t"] for e in events if e["type"] == "ai_speech_end" and "audio_t" in e]
    out = []
    for u in utterances:
        before = [t for t in ends if t <= u["start"]]
        if before:
            out.append(round(u["start"] - before[-1], 2))
    return out


def accuracy(grammar: list[dict[str, Any]], words: int) -> dict[str, Any]:
    failed = sum(1 for g in grammar if g.get("failed"))
    grammar = [g for g in grammar if not g.get("failed")]
    n = len(grammar)
    errors = sum(len(g["errors"]) for g in grammar)
    return {
        "utterances": n,
        "error_free_ratio_pct": round(100 * sum(1 for g in grammar if not g["errors"]) / n, 1) if n else None,
        "errors": errors,
        "major_errors": sum(1 for g in grammar for e in g["errors"] if e["severity"] == "major"),
        "errors_per_100_words": round(errors * 100 / words, 1) if words and not failed else None,
        "failed_utterances": failed,
    }


def previous_metrics(session_dir: Path) -> dict[str, Any] | None:
    sessions = sorted(p for p in session_dir.parent.iterdir() if p.is_dir() and p.name < session_dir.name)
    for p in reversed(sessions):
        f = p / "analysis.json"
        if f.exists():
            data = json.loads(f.read_text(encoding="utf-8"))
            return {"session": p.name, "fluency": {k: v for k, v in data["fluency"].items() if not k.endswith("_list")},
                    "accuracy": data["accuracy"]}
    return None


async def analyze_session(session_dir: Path, cfg: Config, progress: Callable[[str], None] = print,
                          asr: Any = None, asr_executor: Any = None) -> Path:
    """asr/asr_executor: reuse the live session's recognizer when it is the same model as the analysis one."""
    import asyncio

    meta = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
    transcript = Transcript.load(session_dir / "transcript.json")
    events = read_events(session_dir / "events.jsonl")

    reuse = asr if asr is not None and cfg.analysis.asr_model == cfg.asr.model else None
    loop = asyncio.get_running_loop()
    utterances = await loop.run_in_executor(
        asr_executor if reuse is not None else None,
        retranscribe, session_dir / "user.wav", transcript, cfg, progress, reuse)
    fluency = analyze_fluency(utterances, response_latencies(events, utterances))

    llm = LLMClient(cfg.llm)
    try:
        err = await llm.check()
        if err:
            raise RuntimeError(err)
        model = cfg.analysis.llm_model or cfg.llm.model
        progress("문법·표현 분석 중…")
        ac = cfg.analysis
        grammar = await analyze_grammar(llm, utterances, model=model, batch_size=ac.batch_size,
                                        low_conf=ac.low_confidence, num_ctx=ac.num_ctx,
                                        max_tokens=ac.max_tokens, extra=ac.llm_extra,
                                        fallback_extra=cfg.llm.extra, progress=progress)
        acc = accuracy(grammar, fluency["words"])
        progress("종합 피드백 작성 중…")
        try:
            summary = await summarize(llm, fluency, grammar, model=model, num_ctx=ac.num_ctx,
                                      max_tokens=ac.max_tokens, extra=ac.llm_extra,
                                      fallback_extra=cfg.llm.extra)
        except Exception as e:  # noqa: BLE001
            progress(f"  요약 생성 실패: {e}")
            summary = {}
    finally:
        await llm.aclose()

    analysis = {
        "session": {"id": session_dir.name, "started_at": meta["started_at"], "topic": meta["topic"],
                    "topic_label": meta.get("topic_label"), "level": meta["level"],
                    "duration_s": meta.get("duration_s", 0)},
        "fluency": fluency,
        "accuracy": acc,
        "grammar": grammar,
        "summary": summary,
        "utterances": utterances,
        "previous": previous_metrics(session_dir),
    }
    (session_dir / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    out = session_dir / "report.md"
    out.write_text(report.render(analysis), encoding="utf-8")
    return out
