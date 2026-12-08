"""Model wrappers: faster-whisper ASR and Kokoro TTS. Both run synchronously; call them from worker threads."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from .config import ASRConfig, TTSConfig
from .turn import normalize

_HALLUCINATIONS = frozenset(
    {"thank you", "thanks for watching", "thank you for watching", "you", "bye",
     "subscribe", "please subscribe", "thank you very much",
     "시청해 주셔서 감사합니다", "시청해주셔서 감사합니다", "구독과 좋아요 부탁드립니다", "감사합니다", "구독"}
)


def _ensure_cuda_dlls() -> None:
    """On Windows, CTranslate2 needs cuBLAS/cuDNN DLLs; PyTorch's CUDA build ships them in torch/lib."""
    if os.name != "nt":
        return
    import torch

    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.isdir(lib):
        os.add_dll_directory(lib)
        os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")


@dataclass
class Word:
    text: str
    start: float
    end: float
    prob: float


@dataclass
class ASRResult:
    text: str
    words: list[Word] = field(default_factory=list)
    no_speech_prob: float = 0.0
    avg_logprob: float = 0.0


class WhisperASR:
    def __init__(self, cfg: ASRConfig, model: str | None = None):
        _ensure_cuda_dlls()
        from faster_whisper import WhisperModel

        self.cfg = cfg
        self.language = "en"  # set per session: "en" or "ko"
        self.model = WhisperModel(model or cfg.model, device=cfg.device, compute_type=cfg.compute_type)

    def transcribe(self, audio: np.ndarray, *, words: bool = False, prompt: str | None = None,
                   beam_size: int | None = None) -> ASRResult:
        segments, _info = self.model.transcribe(
            audio.astype(np.float32),
            language=self.language,
            beam_size=beam_size or self.cfg.beam_size,
            word_timestamps=words,
            without_timestamps=not words,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            vad_filter=False,
        )
        texts: list[str] = []
        out_words: list[Word] = []
        nsp: list[float] = []
        alp: list[float] = []
        for seg in segments:
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -0.8:
                continue
            texts.append(seg.text.strip())
            nsp.append(seg.no_speech_prob)
            alp.append(seg.avg_logprob)
            for w in seg.words or []:
                out_words.append(Word(w.word.strip(), float(w.start), float(w.end), float(w.probability)))
        text = " ".join(t for t in texts if t)
        result = ASRResult(text, out_words, max(nsp, default=1.0), min(alp, default=0.0))
        duration = len(audio) / 16000
        if normalize(text) in _HALLUCINATIONS and (result.no_speech_prob > 0.3 or result.avg_logprob < -0.7) and duration < 2.5:
            return ASRResult("")
        return result

    def text(self, audio: np.ndarray) -> str:
        prompt = self.cfg.prompt_ko if self.language == "ko" else self.cfg.prompt
        return self.transcribe(audio, prompt=prompt or None).text

    def warmup(self) -> None:
        self.transcribe(np.zeros(16000, dtype=np.float32))


class KokoroTTS:
    rate = 24000

    def __init__(self, cfg: TTSConfig):
        import warnings

        warnings.filterwarnings("ignore", category=UserWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        from kokoro import KPipeline

        self.cfg = cfg
        self.speed = cfg.speed
        self.pipe = KPipeline(lang_code=cfg.lang_code, repo_id="hexgrad/Kokoro-82M", device=cfg.device)

    def synth(self, text: str, voice: str | None = None, speed: float | None = None) -> np.ndarray:
        parts = []
        for _gs, _ps, audio in self.pipe(text, voice=voice or self.cfg.voice, speed=speed or self.speed):
            if audio is not None:
                parts.append(audio.detach().cpu().numpy().astype(np.float32))
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(parts) * self.cfg.volume

    def warmup(self) -> None:
        self.synth("Hello there.")


class SupertonicTTS:
    """Korean voice (Kokoro has no Korean). ONNX on the CPU; output resampled to the Kokoro rate."""

    rate = 24000

    def __init__(self, cfg: TTSConfig):
        from supertonic import TTS

        self.cfg = cfg
        self.speed = cfg.speed
        self.tts = TTS(model="supertonic-3")
        self._styles: dict[str, object] = {}

    def _style(self, voice: str):
        if voice not in self._styles:
            self._styles[voice] = self.tts.get_voice_style(voice)
        return self._styles[voice]

    def synth(self, text: str, voice: str | None = None, speed: float | None = None) -> np.ndarray:
        from .audio import resample

        wav, _dur = self.tts.synthesize(text, voice_style=self._style(voice or self.cfg.ko_voice), lang="ko",
                                        total_steps=self.cfg.ko_steps, speed=1.05 * (speed or self.speed),
                                        silence_duration=0.1)
        audio = np.asarray(wav, dtype=np.float32).reshape(-1)
        if not len(audio):
            return audio
        return resample(audio, self.tts.sample_rate, self.rate) * self.cfg.volume

    def warmup(self) -> None:
        self.synth("안녕하세요.")
