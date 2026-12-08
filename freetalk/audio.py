"""Audio I/O: microphone sources, the playback buffer (gain/ducking/fade), output drivers and WAV recording."""

from __future__ import annotations

import asyncio
import queue
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

PlaybackListener = Callable[[str, int], None]  # (kind, chunk_id); kinds: chunk_start, chunk_end, drained, stopped


class WavWriter:
    """Writes float32 mono audio to a 16-bit WAV file on a background thread."""

    def __init__(self, path: Path, rate: int):
        self.rate = rate
        self.samples = 0
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._sf = sf.SoundFile(str(path), "w", rate, 1, "PCM_16")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def write(self, audio: np.ndarray) -> None:
        self.samples += len(audio)
        self._q.put(np.array(audio, dtype=np.float32, copy=True))

    def _run(self) -> None:
        while True:
            a = self._q.get()
            if a is None:
                break
            self._sf.write(np.clip(a, -1.0, 1.0))
        self._sf.close()

    def close(self) -> None:
        self._q.put(None)
        self._thread.join()


@dataclass
class _Chunk:
    id: int
    audio: np.ndarray
    pos: int = 0


class Playback:
    """Queue of AI speech chunks rendered block-by-block by an output driver.

    Thread-safe: enqueue/set_gain/stop are called from the event loop, render() from the
    audio thread. Listener callbacks run on the audio thread, outside the lock.
    """

    def __init__(self, rate: int, listener: PlaybackListener | None = None):
        self.rate = rate
        self.listener = listener
        self._lock = threading.Lock()
        self._chunks: deque[_Chunk] = deque()
        self._gain = 1.0
        self._target_gain = 1.0
        self._fade_total = 0
        self._fade_left = 0
        self._played: dict[int, int] = {}

    def enqueue(self, chunk_id: int, audio: np.ndarray) -> None:
        with self._lock:
            self._chunks.append(_Chunk(chunk_id, np.asarray(audio, dtype=np.float32)))

    def set_gain(self, gain: float) -> None:
        with self._lock:
            self._target_gain = gain

    def stop(self, fade_samples: int) -> None:
        """Fade out and drop everything queued."""
        with self._lock:
            if not self._chunks:
                self._target_gain = 1.0
                return
            self._fade_total = self._fade_left = max(1, fade_samples)

    def played(self) -> dict[int, int]:
        with self._lock:
            return dict(self._played)

    def is_idle(self) -> bool:
        with self._lock:
            return not self._chunks

    def render(self, n: int) -> np.ndarray:
        events: list[tuple[str, int]] = []
        out = np.zeros(n, dtype=np.float32)
        with self._lock:
            i = 0
            while i < n and self._chunks:
                c = self._chunks[0]
                if c.pos == 0:
                    events.append(("chunk_start", c.id))
                take = min(n - i, len(c.audio) - c.pos)
                out[i : i + take] = c.audio[c.pos : c.pos + take]
                c.pos += take
                self._played[c.id] = c.pos
                i += take
                if c.pos >= len(c.audio):
                    self._chunks.popleft()
                    events.append(("chunk_end", c.id))
                    if not self._chunks:
                        events.append(("drained", c.id))

            # Smooth gain change over this block (ducking / restore).
            env = np.linspace(self._gain, self._target_gain, n, dtype=np.float32)
            self._gain = self._target_gain

            if self._fade_left > 0:
                start = self._fade_left / self._fade_total
                steps = np.arange(n, dtype=np.float32)
                fade = np.clip(start - steps / self._fade_total, 0.0, 1.0)
                env *= fade
                self._fade_left = max(0, self._fade_left - n)
                if self._fade_left == 0:
                    last = self._chunks[0].id if self._chunks else -1
                    self._chunks.clear()
                    self._gain = self._target_gain = 1.0
                    events.append(("stopped", last))
            out *= env

        if self.listener:
            for kind, cid in events:
                self.listener(kind, cid)
        return out


class SoundDeviceOutput:
    """Plays a Playback through the sound card and records exactly what was played."""

    def __init__(self, playback: Playback, rate: int, block: int, device=None, recorder: WavWriter | None = None):
        import sounddevice as sd

        self.playback = playback
        self.recorder = recorder
        self._stream = sd.OutputStream(
            samplerate=rate, blocksize=block, channels=1, dtype="float32", device=device,
            latency="low", callback=self._callback,
        )

    def _callback(self, outdata, frames, time_info, status) -> None:
        audio = self.playback.render(frames)
        outdata[:, 0] = audio
        if self.recorder:
            self.recorder.write(audio)

    def start(self) -> None:
        self._stream.start()

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


class VirtualOutput:
    """Renders a Playback in real time without a sound card (replay mode / tests)."""

    def __init__(self, playback: Playback, rate: int, block: int, recorder: WavWriter | None = None):
        self.playback = playback
        self.rate = rate
        self.block = block
        self.recorder = recorder
        self._task: asyncio.Task | None = None

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        period = self.block / self.rate
        next_t = loop.time()
        while True:
            audio = self.playback.render(self.block)
            if self.recorder:
                self.recorder.write(audio)
            next_t += period
            await asyncio.sleep(max(0.0, next_t - loop.time()))

    def start(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self._run())

    def close(self) -> None:
        if self._task:
            self._task.cancel()


Frame = tuple[int, np.ndarray]  # (sample index in the mic stream, float32 samples)


class SoundDeviceMic:
    """Microphone frames pushed into an asyncio queue."""

    def __init__(self, rate: int, frame_samples: int, device=None, recorder: WavWriter | None = None):
        import sounddevice as sd

        self.queue: asyncio.Queue[Frame] = asyncio.Queue()
        self.recorder = recorder
        self._loop = asyncio.get_running_loop()
        self._idx = 0
        self._stream = sd.InputStream(
            samplerate=rate, blocksize=frame_samples, channels=1, dtype="float32", device=device,
            latency="low", callback=self._callback,
        )

    def _callback(self, indata, frames, time_info, status) -> None:
        audio = indata[:, 0].copy()
        if self.recorder:
            self.recorder.write(audio)
        idx = self._idx
        self._idx += frames
        self._loop.call_soon_threadsafe(self.queue.put_nowait, (idx, audio))

    def start(self) -> None:
        self._stream.start()

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


class FileMic:
    """Feeds a WAV file as if it were a microphone, in real time, then trailing silence."""

    def __init__(self, path: Path, rate: int, frame_samples: int, tail_s: float = 20.0,
                 recorder: WavWriter | None = None):
        audio = load_audio(path, rate)
        tail = np.zeros(int(tail_s * rate), dtype=np.float32)
        self.audio = np.concatenate([audio, tail])
        self.rate = rate
        self.frame_samples = frame_samples
        self.recorder = recorder
        self.queue: asyncio.Queue[Frame] = asyncio.Queue()
        self.done = asyncio.Event()
        self._task: asyncio.Task | None = None

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        period = self.frame_samples / self.rate
        next_t = loop.time()
        n = len(self.audio) // self.frame_samples
        for k in range(n):
            idx = k * self.frame_samples
            frame = self.audio[idx : idx + self.frame_samples].copy()
            if self.recorder:
                self.recorder.write(frame)
            self.queue.put_nowait((idx, frame))
            next_t += period
            await asyncio.sleep(max(0.0, next_t - loop.time()))
        self.done.set()

    def start(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self._run())

    def close(self) -> None:
        if self._task:
            self._task.cancel()


def resample(audio: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return audio.astype(np.float32)
    import torch
    import torchaudio.functional as AF

    t = torch.from_numpy(audio.astype(np.float32))
    return AF.resample(t, src, dst).numpy()


def load_audio(path: Path, rate: int) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return resample(audio.mean(axis=1), sr, rate)
