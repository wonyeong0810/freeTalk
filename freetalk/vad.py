"""Voice activity detection: Silero VAD probabilities and a hysteresis tracker producing start/end events."""

from __future__ import annotations

import numpy as np

from .config import VADConfig


class SileroVAD:
    def __init__(self, rate: int = 16000):
        import torch
        from silero_vad import load_silero_vad

        torch.set_num_threads(1)
        self._torch = torch
        self.rate = rate
        self.model = load_silero_vad()

    def prob(self, frame: np.ndarray) -> float:
        with self._torch.no_grad():
            return float(self.model(self._torch.from_numpy(frame), self.rate).item())

    def reset(self) -> None:
        self.model.reset_states()


class VADTracker:
    """Turns per-frame speech probabilities into speech start/end events with hysteresis."""

    def __init__(self, cfg: VADConfig, frame_ms: float):
        self.cfg = cfg
        self.frame_ms = frame_ms
        self.speaking = False
        self.speech_ms = 0.0  # length of the current speech run
        self.silence_ms = 0.0  # time since speech ended (valid while not speaking)
        self._above = 0.0
        self._below = 0.0

    def update(self, p: float) -> str | None:
        c = self.cfg
        if not self.speaking:
            self.silence_ms += self.frame_ms
            if p >= c.start_threshold:
                self._above += self.frame_ms
                if self._above >= c.min_speech_ms:
                    self.speaking = True
                    self.speech_ms = self._above
                    self._below = 0.0
                    return "start"
            else:
                self._above = 0.0
        else:
            if p < c.end_threshold:
                self._below += self.frame_ms
                if self._below >= c.min_silence_ms:
                    self.speaking = False
                    self.silence_ms = self._below
                    self._above = 0.0
                    return "end"
            else:
                self._below = 0.0
            self.speech_ms += self.frame_ms
        return None
