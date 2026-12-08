"""Configuration: dataclass defaults, optionally overridden by a TOML file."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any


@dataclass
class AudioConfig:
    input_device: int | str | None = None
    output_device: int | str | None = None
    mic_rate: int = 16000
    frame_samples: int = 512  # 32 ms at 16 kHz (Silero VAD frame size)
    out_rate: int = 24000  # Kokoro output rate
    out_block: int = 480  # 20 ms


@dataclass
class VADConfig:
    start_threshold: float = 0.5
    end_threshold: float = 0.35
    min_speech_ms: int = 96
    min_silence_ms: int = 192
    preroll_ms: int = 320


@dataclass
class TurnConfig:
    complete_silence_ms: int = 500
    default_silence_ms: int = 900
    incomplete_silence_ms: int = 2500
    max_utterance_s: float = 45.0
    help_after_s: float = 8.0
    # Start the reply (LLM + TTS) while still waiting out the end-of-turn silence; play it only if the turn ends.
    speculative: bool = True


@dataclass
class BargeInConfig:
    enabled: bool = True
    duck_gain: float = 0.18  # about -15 dB
    confirm_ms: int = 500  # at this length, check (ASR) whether it is a backchannel
    max_backchannel_ms: int = 1500  # longer than this is always an interruption
    fade_ms: int = 40
    max_duck_s: float = 2.5


@dataclass
class ASRConfig:
    model: str = "large-v3-turbo"
    device: str = "cuda"
    compute_type: str = "float16"
    beam_size: int = 1
    # Live recognition: a disfluent, mixed-language prompt makes Whisper write what was actually said
    # (fillers, broken grammar, Korean names) instead of a cleaned-up guess.
    prompt: str = "Um, so I, uh, I watched 런닝맨 with, like, my friend Minjun. It was, uh, it was so fun."
    prompt_ko: str = "음, 그러니까 저는, 어, 어제 친구랑 홍대에 갔는데요, 음, 진짜 재밌었어요."


@dataclass
class LLMConfig:
    backend: str = "ollama"  # "ollama" or "openai" (any OpenAI-compatible server)
    base_url: str = "http://127.0.0.1:11434"
    model: str = "gemma4:12b"
    api_key: str = ""
    temperature: float = 0.8
    max_tokens: int = 160
    num_ctx: int = 8192
    keep_alive: str = "30m"
    think: bool | None = False  # Ollama: disable reasoning output for low latency
    max_history_turns: int = 24
    # Extra request fields for conversation requests, e.g. {"chat_template_kwargs": {"enable_thinking": false}}
    extra: dict = field(default_factory=dict)
    # Optional: command that starts the LLM server when it is not already running (e.g. llama-server).
    server_command: list[str] = field(default_factory=list)
    server_log: str = "data/llm-server.log"


@dataclass
class TTSConfig:
    voice: str = "af_heart"
    lang_code: str = "a"
    device: str = "cuda"
    speed: float = 1.0
    volume: float = 0.9
    ko_voice: str = "F1"  # Supertonic voices: F1-F5, M1-M5
    ko_steps: int = 4  # Supertonic quality steps: more is better but slower (CPU ~0.1 s per step and sentence)


@dataclass
class AnalysisConfig:
    asr_model: str = "large-v3-turbo"
    asr_beam_size: int = 5
    llm_model: str | None = None  # None: same as llm.model
    batch_size: int = 6
    low_confidence: float = 0.55
    num_ctx: int = 16384
    max_tokens: int = 4096  # thinking budget + JSON; a runaway reply fails fast and falls back
    # Extra request fields for analysis requests, e.g. enable reasoning for better accuracy.
    llm_extra: dict = field(default_factory=dict)
    pronunciation: bool = True  # phoneme-level check of sounds Korean learners often confuse (r/l, f/p, th/s ...)


@dataclass
class SessionConfig:
    topic: str = "free talk about the learner's day and interests"
    topic_label: str = "자유 대화"
    level: str = "intermediate"  # beginner | intermediate | advanced
    data_dir: str = "data"
    ai_name: str = "Alex"
    patience_scale: float = 1.0  # multiplies how long we wait before treating a pause as the end of a turn
    exam: str = ""  # "" (free talk) | ielts | toefl | toeic
    language: str = "en"  # the language being practised: "en" (feedback in Korean) | "ko" (feedback in English)


@dataclass
class ModelChoice:
    """Which LLM profile to use. "default" is the [llm] section; others are [llm_profiles.<name>] or "ollama:<model>"."""
    chat: str = "default"
    analysis: str = "default"


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    turn: TurnConfig = field(default_factory=TurnConfig)
    barge_in: BargeInConfig = field(default_factory=BargeInConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    models: ModelChoice = field(default_factory=ModelChoice)
    # Extra LLMs selectable in the settings screen. Each entry overrides [llm] fields, plus optional
    # "label" and "analysis_extra" (request fields for post-session analysis with this model).
    llm_profiles: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        cfg = cls()
        if path is None:
            default = Path("freetalk.toml")
            path = default if default.exists() else None
        if path is not None:
            with open(path, "rb") as f:
                _merge(cfg, tomllib.load(f))
        return cfg


OLLAMA_URL = "http://127.0.0.1:11434"


@dataclass
class LLMProfile:
    name: str
    label: str
    llm: LLMConfig
    analysis_extra: dict


def llm_profile(cfg: Config, name: str) -> LLMProfile:
    """Resolve a profile name to a full LLM config. Unknown names fall back to the default [llm]."""
    if name.startswith("ollama:"):
        model = name.split(":", 1)[1]
        llm = replace(cfg.llm, backend="ollama", base_url=OLLAMA_URL, model=model, api_key="", think=False,
                      extra={}, server_command=[])
        return LLMProfile(name, f"{model} (Ollama)", llm, {"think": True})
    p = dict(cfg.llm_profiles.get(name) or {})
    if name == "default" or not p:
        return LLMProfile("default", f"{cfg.llm.model} (기본)", cfg.llm, cfg.analysis.llm_extra)
    label = p.pop("label", name)
    analysis_extra = p.pop("analysis_extra", {})
    return LLMProfile(name, label, replace(cfg.llm, **p), analysis_extra)


LEVELS = {
    # level: (TTS speed, turn-taking patience multiplier)
    "beginner": (0.88, 1.5),
    "intermediate": (0.97, 1.2),
    "advanced": (1.0, 1.0),
}


def level_params(level: str) -> tuple[float, float]:
    return LEVELS.get(level, LEVELS["intermediate"])


def _merge(obj: Any, data: dict) -> None:
    names = {f.name for f in fields(obj)}
    for key, value in data.items():
        if key not in names:
            raise ValueError(f"Unknown config key: {key}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(obj, key, value)
