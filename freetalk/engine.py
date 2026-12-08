"""Real-time conversation engines.

`ConversationEngine` is the interface every engine implements. `CascadedEngine` is the
VAD -> turn detection -> ASR -> LLM -> TTS pipeline with barge-in handling. A full-duplex
speech-to-speech engine can be added later behind the same interface; post-session
analysis only depends on the recordings, events and transcript, not on the engine.
"""

from __future__ import annotations

import asyncio
import itertools
from collections import deque
from concurrent.futures import Executor
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

import numpy as np

from .audio import Frame, Playback
from .config import Config
from .dialog import KICKOFF, Conversation, Transcript, help_prompt
from .events import EventLog
from .text import SentenceChunker, clean_for_tts, heard_text
from .turn import classify_short_speech, required_silence_ms
from .vad import VADTracker


class ConversationEngine(Protocol):
    async def run(self, frames: asyncio.Queue[Frame]) -> None: ...


class VADModel(Protocol):
    def prob(self, frame: np.ndarray) -> float: ...


class ASRModel(Protocol):
    def text(self, audio: np.ndarray) -> str: ...


class TTSModel(Protocol):
    rate: int

    def synth(self, text: str) -> np.ndarray: ...


class LLMModel(Protocol):
    def stream_chat(self, messages: list[dict[str, str]]) -> Any: ...


class State(str, Enum):
    LISTENING = "listening"
    USER_SPEAKING = "user_speaking"
    ENDPOINTING = "endpointing"
    RESPONDING = "responding"
    AI_SPEAKING = "ai_speaking"
    DUCKING = "ducking"


@dataclass
class Response:
    kind: str  # "user" | "kickoff" | "help"
    t_trigger: float
    wait_ms: float = 0.0
    task: asyncio.Task | None = None
    chunks: list[tuple[int, str, int]] = field(default_factory=list)
    generation_done: bool = False
    playing: bool = False
    t_play: float = 0.0
    first_token_t: float | None = None
    held: bool = False  # speculative: audio is kept back until the turn is confirmed
    held_audio: list[tuple[int, str, np.ndarray]] = field(default_factory=list)
    spec_text: str = ""


class CascadedEngine:
    def __init__(self, cfg: Config, *, vad: VADModel, asr: ASRModel, tts: TTSModel, llm: LLMModel,
                 playback: Playback, log: EventLog, convo: Conversation, transcript: Transcript,
                 asr_executor: Executor | None = None, tts_executor: Executor | None = None,
                 patience: float = 1.0):
        self.cfg = cfg
        self.vad, self.asr, self.tts, self.llm = vad, asr, tts, llm
        self.playback = playback
        self.log = log
        self.convo = convo
        self.transcript = transcript
        self.asr_executor = asr_executor
        self.tts_executor = tts_executor
        self.patience = patience

        self._loop = asyncio.get_running_loop()
        playback.listener = lambda kind, cid: self._loop.call_soon_threadsafe(self._on_playback, kind, cid)

        a = cfg.audio
        self.rate = a.mic_rate
        self.frame_samples = a.frame_samples
        frame_ms = a.frame_samples * 1000 / a.mic_rate
        self.tracker = VADTracker(cfg.vad, frame_ms)
        self.preroll: deque[Frame] = deque(maxlen=max(1, int(cfg.vad.preroll_ms / frame_ms)))

        self.state = State.LISTENING
        self.mic_t = 0.0

        # current user utterance
        self.utt_frames: list[np.ndarray] = []
        self.utt_start_idx = 0
        self.utt_last_idx = -1
        self.pending_user: dict[str, Any] | None = None
        self._asr_epoch = 0
        self._asr_text: str | None = None
        self._force_endpoint = False

        # barge-in
        self.barge_frames: list[np.ndarray] = []
        self.barge_start_idx = 0
        self.barge_last_idx = -1
        self.duck_t = 0.0
        self._barge_epoch = 0
        self._classifying = False
        self._confirm_launched = False

        # AI response
        self.response: Response | None = None
        self._spec: Response | None = None

        self._chunk_ids = itertools.count(1)
        self._chunk_owner: dict[int, Response] = {}
        self.last_ai_end_mic_t: float | None = None
        self.help_given = False
        self._tasks: set[asyncio.Task] = set()

    # ------------------------------------------------------------------ main loop

    async def run(self, frames: asyncio.Queue[Frame], frame_listener=None) -> None:
        self.start_response("kickoff")
        while True:
            idx, frame = await frames.get()
            if frame_listener is not None:
                frame_listener(frame)
            self.on_frame(idx, frame)

    def on_frame(self, idx: int, frame: np.ndarray) -> None:
        self.mic_t = (idx + len(frame)) / self.rate
        ev = self.tracker.update(self.vad.prob(frame))
        self.preroll.append((idx, frame))
        s = self.state

        if s is State.LISTENING:
            if ev == "start":
                self._begin_user_speech()
            else:
                self._maybe_help()
        elif s is State.USER_SPEAKING:
            self._append(idx, frame)
            if ev == "end":
                self._set_state(State.ENDPOINTING)
                self._launch_asr()
            elif (self.utt_last_idx - self.utt_start_idx) / self.rate > self.cfg.turn.max_utterance_s:
                self._force_endpoint = True
                self._set_state(State.ENDPOINTING)
                self._launch_asr()
        elif s is State.ENDPOINTING:
            self._append(idx, frame)
            if ev == "start" and not self._force_endpoint:
                self._asr_epoch += 1
                self._asr_text = None
                self._drop_spec()
                self._set_state(State.USER_SPEAKING)
            else:
                self._check_endpoint()
        elif s is State.RESPONDING:
            if self.utt_frames:
                self._append(idx, frame)
            if ev == "start":
                self._yield_to_user()
        elif s is State.AI_SPEAKING:
            if ev == "start" and self.cfg.barge_in.enabled:
                self._duck()
        elif s is State.DUCKING:
            self.barge_frames.append(frame)
            self.barge_last_idx = idx
            self._duck_check(ev)

    # ------------------------------------------------------------------ user speech

    def _set_state(self, state: State) -> None:
        if state is not self.state:
            self.state = state
            self.log.emit("state", state=state.value)

    def _begin_user_speech(self) -> None:
        self.utt_frames = [f for _, f in self.preroll]
        self.utt_start_idx = self.preroll[0][0]
        self.utt_last_idx = self.preroll[-1][0]
        self._force_endpoint = False
        self.help_given = False
        self.log.emit("user_speech_start", audio_t=round(self.utt_start_idx / self.rate, 3))
        self._set_state(State.USER_SPEAKING)

    def _append(self, idx: int, frame: np.ndarray) -> None:
        if idx > self.utt_last_idx:
            self.utt_frames.append(frame)
            self.utt_last_idx = idx

    def _spawn(self, coro) -> asyncio.Task:
        task = self._loop.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _run_asr(self, audio: np.ndarray) -> str:
        try:
            return await self._loop.run_in_executor(self.asr_executor, self.asr.text, audio)
        except Exception as e:  # noqa: BLE001
            self.log.emit("error", where="asr", message=repr(e))
            return ""

    def _launch_asr(self) -> None:
        self._asr_epoch += 1
        epoch = self._asr_epoch
        self._asr_text = None
        audio = np.concatenate(self.utt_frames)

        async def job() -> None:
            text = await self._run_asr(audio)
            if epoch == self._asr_epoch and self.state is State.ENDPOINTING:
                self._asr_text = text
                self.log.emit("asr_partial", text=text)
                self._maybe_speculate(text)
                self._check_endpoint()

        self._spawn(job())

    def _check_endpoint(self) -> None:
        if self.state is not State.ENDPOINTING or self._asr_text is None:
            return
        text = self._asr_text.strip()
        if self._force_endpoint:
            self._finalize_user_turn(text) if text else self._discard_utterance()
            return
        if not text:
            if self.tracker.silence_ms >= self.cfg.turn.default_silence_ms:
                self._discard_utterance()
            return
        if self.tracker.silence_ms >= required_silence_ms(text, self.cfg.turn, self.patience):
            self._finalize_user_turn(text)

    def _discard_utterance(self) -> None:
        self._drop_spec()
        self.log.emit("noise_discarded")
        self.utt_frames = []
        self._force_endpoint = False
        self._set_state(State.LISTENING)

    def _finalize_user_turn(self, text: str) -> None:
        end_idx = self.utt_last_idx + self.frame_samples
        speech_end = end_idx / self.rate - (self.tracker.silence_ms / 1000 if not self.tracker.speaking else 0.0)
        self.pending_user = {"text": text, "audio_start": self.utt_start_idx / self.rate,
                             "audio_end": max(speech_end, self.utt_start_idx / self.rate), "t": self.log.now()}
        self._force_endpoint = False
        self.convo.add_user(text)
        wait_ms = self.tracker.silence_ms if not self.tracker.speaking else 0.0
        self.log.emit("user_turn_end", text=text, wait_ms=round(wait_ms))
        spec, self._spec = self._spec, None
        if spec is not None and spec.spec_text == text:
            self._promote_spec(spec, wait_ms)
        else:
            if spec is not None:
                self._cancel_spec(spec)
            self.start_response("user", wait_ms=wait_ms)

    def _commit_pending_user(self) -> None:
        if self.pending_user:
            p = self.pending_user
            self.transcript.add_user(p["text"], p["audio_start"], p["audio_end"], p["t"])
            self.pending_user = None
        self.utt_frames = []

    def _maybe_help(self) -> None:
        if (self.response is None and not self.help_given and self.last_ai_end_mic_t is not None
                and self.cfg.turn.help_after_s > 0
                and self.mic_t - self.last_ai_end_mic_t >= self.cfg.turn.help_after_s):
            self.help_given = True
            self.start_response("help")

    # ------------------------------------------------------------------ AI response

    def start_response(self, kind: str, wait_ms: float = 0.0) -> Response:
        if kind == "kickoff":
            self.convo.add_user(KICKOFF, hidden=True)
        elif kind == "help":
            self.convo.add_user(help_prompt(self.convo.last_assistant()), hidden=True)
        resp = Response(kind=kind, t_trigger=self.log.now(), wait_ms=wait_ms)
        self.response = resp
        self._set_state(State.RESPONDING)
        resp.task = self._spawn(self._respond(resp))
        return resp

    # ------------------------------------------------------------------ speculative reply

    def _maybe_speculate(self, text: str) -> None:
        """Start generating the reply during the end-of-turn wait; the audio is held until the turn ends."""
        if not self.cfg.turn.speculative or self._force_endpoint or not text.strip():
            return
        if self._spec is not None:
            if self._spec.spec_text == text:
                return
            self._drop_spec()
        if required_silence_ms(text, self.cfg.turn, self.patience) > self.cfg.turn.default_silence_ms:
            return  # sentence sounds unfinished: they will probably go on
        resp = Response(kind="user", t_trigger=self.log.now(), held=True, spec_text=text)
        self._spec = resp
        self.log.emit("spec_start", text=text)
        resp.task = self._spawn(self._respond(resp, self.convo.preview_messages(text)))

    def _cancel_spec(self, resp: Response) -> None:
        if resp.task and not resp.task.done():
            resp.task.cancel()
        self.log.emit("spec_dropped")

    def _drop_spec(self) -> None:
        if self._spec is not None:
            self._cancel_spec(self._spec)
            self._spec = None

    def _promote_spec(self, resp: Response, wait_ms: float) -> None:
        resp.t_trigger = self.log.now()
        resp.wait_ms = wait_ms
        resp.held = False
        self.response = resp
        self._set_state(State.RESPONDING)
        self.log.emit("spec_used", ready_chunks=len(resp.held_audio), done=resp.generation_done)
        held, resp.held_audio = resp.held_audio, []
        for cid, sentence, audio in held:
            self._deliver(resp, cid, sentence, audio)
        if resp.generation_done:
            self._maybe_finish(resp)

    def _deliver(self, resp: Response, cid: int, sentence: str, audio: np.ndarray) -> None:
        if resp.held:
            resp.held_audio.append((cid, sentence, audio))
            return
        resp.chunks.append((cid, sentence, len(audio)))
        self._chunk_owner[cid] = resp
        self.playback.enqueue(cid, audio)
        self.log.emit("ai_chunk", chunk=cid, text=sentence)

    async def _respond(self, resp: Response, messages: list[dict[str, str]] | None = None) -> None:
        if messages is None:
            messages = self.convo.llm_messages()
        chunker = SentenceChunker()
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def produce() -> None:
            try:
                async for delta in self.llm.stream_chat(messages):
                    if resp.first_token_t is None:
                        resp.first_token_t = self.log.now()
                        self.log.emit("llm_first_token", latency_ms=round((resp.first_token_t - resp.t_trigger) * 1000))
                    for sentence in chunker.feed(delta):
                        queue.put_nowait(sentence)
                for sentence in chunker.flush():
                    queue.put_nowait(sentence)
            finally:
                queue.put_nowait(None)

        async def synthesize() -> None:
            while (sentence := await queue.get()) is not None:
                sentence = clean_for_tts(sentence)
                if not sentence:
                    continue
                audio = await self._loop.run_in_executor(self.tts_executor, self.tts.synth, sentence)
                if len(audio) == 0:
                    continue
                self._deliver(resp, next(self._chunk_ids), sentence, audio)

        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(produce())
                tg.create_task(synthesize())
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            errors = e.exceptions if isinstance(e, BaseExceptionGroup) else [e]
            self.log.emit("error", where="respond", message="; ".join(repr(x) for x in errors))
        resp.generation_done = True
        if resp is self.response:
            self._maybe_finish(resp)

    def _on_playback(self, kind: str, cid: int) -> None:
        resp = self._chunk_owner.get(cid)
        if resp is None or resp is not self.response:
            return
        if kind == "chunk_start":
            if not resp.playing:
                self._on_ai_started(resp)
            self.log.emit("ai_chunk_playing", chunk=cid)
        elif kind == "drained":
            self._maybe_finish(resp)

    def _on_ai_started(self, resp: Response) -> None:
        resp.playing = True
        resp.t_play = self.log.now()
        if resp.kind == "user":
            self._commit_pending_user()
        latency = (resp.t_play - resp.t_trigger) * 1000
        self.log.emit("ai_speech_start", kind=resp.kind, latency_ms=round(latency),
                      voice_to_voice_ms=round(latency + resp.wait_ms))
        if self.state is State.RESPONDING:
            self._set_state(State.AI_SPEAKING)

    def _maybe_finish(self, resp: Response) -> None:
        if resp.generation_done and self.playback.is_idle():
            self._complete_response(resp)

    def _complete_response(self, resp: Response) -> None:
        if resp.kind == "user" and not resp.playing:
            self._commit_pending_user()
        text = " ".join(t for _, t, _ in resp.chunks)
        now = self.log.now()
        if text:
            self.convo.add_assistant(text)
            self.transcript.add_ai(text, resp.t_play or now, now)
        self.log.emit("ai_speech_end", kind=resp.kind, audio_t=round(self.mic_t, 3))
        self.response = None
        self.last_ai_end_mic_t = self.mic_t
        if self.state is State.DUCKING:
            # The AI finished while the learner was already talking: treat it as their turn.
            self.playback.set_gain(1.0)
            self._start_user_from_barge(None)
        else:
            self._set_state(State.LISTENING)

    def _cancel_response(self, resp: Response) -> None:
        if resp.task and not resp.task.done():
            resp.task.cancel()
        self.playback.stop(int(self.cfg.barge_in.fade_ms * self.cfg.audio.out_rate / 1000))
        self.response = None

    def _yield_to_user(self) -> None:
        """The learner started talking before any AI audio played: cancel and listen."""
        resp = self.response
        if resp is None:
            self._begin_user_speech()
            return
        self._cancel_response(resp)
        self.convo.pop_last_user()
        if resp.kind == "user":
            self.pending_user = None
            for i, f in self.preroll:
                self._append(i, f)
            self._force_endpoint = False
            self.log.emit("user_continued")
            self._set_state(State.USER_SPEAKING)
        else:
            self._begin_user_speech()

    # ------------------------------------------------------------------ barge-in

    def _duck(self) -> None:
        self.playback.set_gain(self.cfg.barge_in.duck_gain)
        self.barge_frames = [f for _, f in self.preroll]
        self.barge_start_idx = self.preroll[0][0]
        self.barge_last_idx = self.preroll[-1][0]
        self.duck_t = self.mic_t
        self._barge_epoch += 1
        self._classifying = False
        self._confirm_launched = False
        self.log.emit("duck")
        self._set_state(State.DUCKING)

    def _duck_check(self, ev: str | None) -> None:
        b = self.cfg.barge_in
        if self.tracker.speaking:
            if self.tracker.speech_ms >= b.max_backchannel_ms:
                self._interrupt(None)
            elif self.tracker.speech_ms >= b.confirm_ms and not self._confirm_launched:
                # Long enough to matter: check what was said while the AI keeps talking quietly.
                self._confirm_launched = True
                self._classify_barge(final=False)
            return
        if ev == "end":
            self._classify_barge(final=True)
        elif not self._classifying and self.mic_t - self.duck_t > b.max_duck_s:
            self._resume_from_duck("timeout", "")

    def _classify_barge(self, final: bool) -> None:
        self._barge_epoch += 1
        epoch = self._barge_epoch
        self._classifying = True
        audio = np.concatenate(self.barge_frames)

        async def job() -> None:
            text = await self._run_asr(audio)
            if epoch != self._barge_epoch or self.state is not State.DUCKING:
                return
            self._classifying = False
            kind = classify_short_speech(text)
            if not final:
                if kind != "backchannel":
                    self._interrupt(None if self.tracker.speaking else text)
                return  # a long "yeah..." stays ducked until it ends
            if self.tracker.speaking:
                return  # they started again; wait for the next decision point
            if kind == "interrupt":
                self._interrupt(text)
            else:
                self._resume_from_duck(kind, text)

        self._spawn(job())

    def _resume_from_duck(self, kind: str, text: str) -> None:
        self.playback.set_gain(1.0)
        self.log.emit("backchannel", kind=kind, text=text)
        self._set_state(State.AI_SPEAKING)

    def _interrupt(self, text: str | None) -> None:
        resp = self.response
        if resp is not None:
            heard, complete = heard_text(resp.chunks, self.playback.played())
            planned = " ".join(t for _, t, _ in resp.chunks)
            self._cancel_response(resp)
            if heard:
                self.convo.add_assistant(planned, heard=heard if not complete or planned != heard else None)
                self.transcript.add_ai(heard, resp.t_play, self.log.now(), interrupted=True, planned=planned)
            self.log.emit("barge_in", heard=heard, complete=complete)
            self.last_ai_end_mic_t = self.mic_t
        self._start_user_from_barge(text)

    def _start_user_from_barge(self, text: str | None) -> None:
        self._barge_epoch += 1
        self._classifying = False
        self.utt_frames = list(self.barge_frames)
        self.utt_start_idx = self.barge_start_idx
        self.utt_last_idx = self.barge_last_idx
        self._force_endpoint = False
        self.help_given = False
        self.log.emit("user_speech_start", audio_t=round(self.utt_start_idx / self.rate, 3), barge_in=True)
        if self.tracker.speaking:
            self._set_state(State.USER_SPEAKING)
        else:
            self._set_state(State.ENDPOINTING)
            if text is None:
                self._launch_asr()
            else:
                self._asr_epoch += 1
                self._asr_text = text
                self._check_endpoint()

    def finish(self) -> None:
        """Session is ending: record whatever the AI had said so far."""
        resp = self.response
        if resp is None:
            if self.pending_user:
                self._commit_pending_user()
            return
        if resp.kind == "user" and not resp.playing:
            self._commit_pending_user()
        if resp.playing:
            heard, complete = heard_text(resp.chunks, self.playback.played())
            if heard:
                self.transcript.add_ai(heard, resp.t_play, self.log.now(), interrupted=not complete)
        self._cancel_response(resp)

    async def aclose(self) -> None:
        for t in list(self._tasks):
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

