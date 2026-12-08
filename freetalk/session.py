"""Live conversation sessions: model loading (kept warm between sessions) and one recorded session run."""

from __future__ import annotations

import asyncio
import gc
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .audio import FileMic, Playback, SoundDeviceMic, SoundDeviceOutput, VirtualOutput, WavWriter
from .config import Config, level_params
from .dialog import Conversation, Transcript, system_prompt
from .engine import CascadedEngine
from .exam import ExamEngine, build_script
from .events import EventLog, Listener
from .llm import LLMClient

Progress = Callable[[str], None]


class Models:
    """Speech models shared by every session (loading takes seconds, so keep them warm)."""

    def __init__(self) -> None:
        self.asr_ex = ThreadPoolExecutor(1, thread_name_prefix="asr")
        self.tts_ex = ThreadPoolExecutor(1, thread_name_prefix="tts")
        self.vad: Any = None
        self.asr: Any = None
        self.tts: Any = None
        self.tts_ko: Any = None  # Supertonic, loaded the first time a Korean session starts
        self._pron: Any = None

    @classmethod
    async def load(cls, cfg: Config, progress: Progress = print) -> "Models":
        from .models import KokoroTTS, WhisperASR
        from .vad import SileroVAD

        loop = asyncio.get_running_loop()
        m = cls()
        progress("음성 감지 모델 로드 중")
        m.vad = await loop.run_in_executor(None, SileroVAD, cfg.audio.mic_rate)
        progress("음성 인식 모델 로드 중")
        m.asr = await loop.run_in_executor(m.asr_ex, WhisperASR, cfg.asr)
        progress("음성 합성 모델 로드 중")
        m.tts = await loop.run_in_executor(m.tts_ex, KokoroTTS, cfg.tts)
        await asyncio.gather(loop.run_in_executor(m.asr_ex, m.asr.warmup),
                             loop.run_in_executor(m.tts_ex, m.tts.warmup))
        return m

    async def tts_for(self, cfg: Config, language: str) -> Any:
        if language != "ko":
            return self.tts
        if self.tts_ko is None:
            from .models import SupertonicTTS

            loop = asyncio.get_running_loop()
            tts = await loop.run_in_executor(self.tts_ex, SupertonicTTS, cfg.tts)
            await loop.run_in_executor(self.tts_ex, tts.warmup)
            self.tts_ko = tts
        return self.tts_ko

    def pronunciation_scorer(self) -> Any:
        """Loaded on first use (post-session analysis), then kept. Call from asr_ex (the GPU analysis thread)."""
        if self._pron is None:
            from .analysis.pronunciation import PronunciationScorer

            self._pron = PronunciationScorer()
        return self._pron

    def close(self) -> None:
        self.asr_ex.shutdown(wait=True)
        self.tts_ex.shutdown(wait=True)
        self.vad = self.asr = self.tts = self.tts_ko = self._pron = None
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


async def warm_llm(llm: LLMClient) -> None:
    """Make the server load the model and cache the prompt prefix before the learner waits on it."""
    async for _ in llm.stream_chat([{"role": "user", "content": "Say hi."}], max_tokens=1):
        break


def new_session_dir(cfg: Config) -> Path:
    d = Path(cfg.session.data_dir) / "sessions" / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    d.mkdir(parents=True, exist_ok=False)
    return d


class ConsolePrinter:
    """Live captions and latency info in the terminal (display only, no evaluation)."""

    def __call__(self, ev: dict[str, Any]) -> None:
        t = ev["type"]
        if t == "user_turn_end":
            print(f"\n[나] {ev['text']}")
        elif t == "ai_chunk":
            print(f"[AI] {ev['text']}")
        elif t == "ai_speech_start" and ev.get("kind") == "user":
            print(f"     (응답 {ev['voice_to_voice_ms'] / 1000:.2f}s: 턴 판정 대기 + 생성 {ev['latency_ms'] / 1000:.2f}s)")
        elif t == "barge_in":
            print(f"     (끼어듦: AI가 \"{ev['heard'][-40:]}\"까지 말하고 멈춤)")
        elif t == "backchannel" and ev.get("text"):
            print(f"     (맞장구로 판단: \"{ev['text']}\")")
        elif t == "user_continued":
            print("     (말을 이어가는 중이라 AI가 기다림)")
        elif t == "error":
            print(f"[오류] {ev['where']}: {ev['message']}")


def mic_level(frame: np.ndarray) -> float:
    """0..1 loudness for a level meter (-60 dBFS .. 0 dBFS)."""
    rms = float(np.sqrt(np.mean(np.square(frame)) + 1e-12))
    db = 20 * np.log10(rms)
    return max(0.0, min(1.0, (db + 60) / 60))


async def run_session(cfg: Config, models: Models, llm: LLMClient, *, input_wav: Path | None = None,
                      play: bool = True, stop: asyncio.Event | None = None,
                      listeners: Iterable[Listener] = (), on_level: Callable[[float], None] | None = None) -> Path:
    """Run one conversation until `stop` is set (or the input file ends). Returns the session folder."""
    loop = asyncio.get_running_loop()
    tts_speed, patience = level_params(cfg.session.level)
    language = cfg.session.language if not cfg.session.exam else "en"
    tts = await models.tts_for(cfg, language)
    tts.speed = cfg.tts.speed * tts_speed
    models.asr.language = language
    models.vad.reset()

    session_dir = new_session_dir(cfg)
    log = EventLog(session_dir / "events.jsonl")
    for listener in listeners:
        log.subscribe(listener)
    started_at = datetime.now().isoformat(timespec="seconds")
    mic_rec = WavWriter(session_dir / "user.wav", cfg.audio.mic_rate)
    ai_rec = WavWriter(session_dir / "ai.wav", cfg.audio.out_rate)
    playback = Playback(cfg.audio.out_rate)

    if input_wav is not None:
        mic: FileMic | SoundDeviceMic = FileMic(input_wav, cfg.audio.mic_rate, cfg.audio.frame_samples, recorder=mic_rec)
    else:
        mic = SoundDeviceMic(cfg.audio.mic_rate, cfg.audio.frame_samples, cfg.audio.input_device, recorder=mic_rec)
    if play:
        output: SoundDeviceOutput | VirtualOutput = SoundDeviceOutput(
            playback, cfg.audio.out_rate, cfg.audio.out_block, cfg.audio.output_device, recorder=ai_rec)
    else:
        output = VirtualOutput(playback, cfg.audio.out_rate, cfg.audio.out_block, recorder=ai_rec)

    transcript = Transcript()
    exam = cfg.session.exam or None
    engine: CascadedEngine | ExamEngine
    if exam:
        tts.speed = cfg.tts.speed  # examiners speak at normal speed
        script = build_script(exam)
        (session_dir / "exam.json").write_text(json.dumps(script.to_dict(), ensure_ascii=False, indent=2),
                                               encoding="utf-8")
        engine = ExamEngine(cfg, script, vad=models.vad, asr=models.asr, tts=tts, playback=playback,
                            log=log, transcript=transcript, asr_executor=models.asr_ex,
                            tts_executor=models.tts_ex)
    else:
        convo = Conversation(system_prompt(cfg.session.topic, cfg.session.level, cfg.session.ai_name, language),
                             max_turns=cfg.llm.max_history_turns)
        engine = CascadedEngine(cfg, vad=models.vad, asr=models.asr, tts=tts, llm=llm, playback=playback,
                                log=log, convo=convo, transcript=transcript, asr_executor=models.asr_ex,
                                tts_executor=models.tts_ex, patience=patience * cfg.session.patience_scale)

    meta = {"started_at": started_at, "topic": cfg.session.topic, "topic_label": cfg.session.topic_label,
            "level": cfg.session.level, "engine": "exam" if exam else "cascaded", "exam": exam,
            "language": language,
            "input": str(input_wav) if input_wav else "microphone", "config": asdict(cfg)}
    (session_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    stop = stop or asyncio.Event()
    frame_listener = None
    if on_level is not None:
        last = [0.0]

        def frame_listener(frame: np.ndarray) -> None:
            now = loop.time()
            if now - last[0] >= 0.066:
                last[0] = now
                on_level(mic_level(frame))

    log.emit("session_start", session=session_dir.name)
    output.start()
    mic.start()
    engine_task = loop.create_task(engine.run(mic.queue, frame_listener))
    waiters = [loop.create_task(stop.wait()), engine_task]
    if isinstance(mic, FileMic):
        waiters.append(loop.create_task(mic.done.wait()))
    try:
        await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        if engine_task.done() and not engine_task.cancelled() and engine_task.exception():
            raise engine_task.exception()
    finally:
        mic.close()
        engine.finish()
        await asyncio.sleep(0.1)
        output.close()
        for w in waiters:
            w.cancel()
        await engine.aclose()
        log.emit("session_end", session=session_dir.name)
        log.close()
        mic_rec.close()
        ai_rec.close()
        transcript.save(session_dir / "transcript.json")
        meta["duration_s"] = round(mic_rec.samples / cfg.audio.mic_rate, 1)
        (session_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return session_dir
