"""Scripted replay tests for the real-time engine with fake models (no GPU, deterministic audio)."""

import asyncio

import numpy as np

from freetalk.audio import Playback
from freetalk.config import Config
from freetalk.dialog import Conversation, Transcript
from freetalk.engine import CascadedEngine, State
from freetalk.events import EventLog


class FakeVAD:
    def prob(self, frame):
        return 1.0 if float(np.max(frame)) > 0.5 else 0.0


class FakeASR:
    def __init__(self):
        self.text_value = ""

    def text(self, audio):
        return self.text_value


class FakeTTS:
    rate = 24000

    def synth(self, text):
        return np.full(len(text.split()) * 2400, 0.1, dtype=np.float32)  # 0.1 s per word


class FakeLLM:
    def __init__(self):
        self.replies: list[str] = []
        self.delay = 0.0

    async def stream_chat(self, messages):
        reply = self.replies.pop(0) if self.replies else "Okay."
        if self.delay:
            await asyncio.sleep(self.delay)
        for tok in reply.split(" "):
            yield tok + " "
            await asyncio.sleep(0)


LONG = ("one two three four five six seven eight nine ten. "
        "eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen.")


class Harness:
    def __init__(self):
        cfg = Config()
        cfg.turn.help_after_s = 0
        self.cfg = cfg
        self.asr = FakeASR()
        self.llm = FakeLLM()
        self.playback = Playback(24000)
        self.log = EventLog(None)
        self.events = []
        self.log.subscribe(self.events.append)
        self.convo = Conversation("sys")
        self.transcript = Transcript()
        self.engine = CascadedEngine(cfg, vad=FakeVAD(), asr=self.asr, tts=FakeTTS(), llm=self.llm,
                                     playback=self.playback, log=self.log, convo=self.convo,
                                     transcript=self.transcript)
        self.idx = 0

    async def frames(self, kind: str, n: int) -> None:
        for _ in range(n):
            frame = np.full(512, 0.9 if kind == "speech" else 0.0, dtype=np.float32)
            self.engine.on_frame(self.idx, frame)
            self.idx += 512
            self.playback.render(768)  # 32 ms of output at 24 kHz
            await asyncio.sleep(0.003)

    async def until(self, cond, max_frames: int = 600) -> None:
        for _ in range(max_frames):
            if cond():
                return
            await self.frames("silence", 1)
        raise AssertionError(f"condition not met; state={self.engine.state}, events={self.types()[-10:]}")

    def types(self):
        return [e["type"] for e in self.events]

    def turns(self, role):
        return [t for t in self.transcript.turns if t["role"] == role]


async def test_kickoff_then_listening():
    h = Harness()
    h.llm.replies = ["Hi there! How was your day?"]
    h.engine.start_response("kickoff")
    await h.until(lambda: h.engine.state is State.LISTENING and h.transcript.turns)
    assert h.turns("ai")[0]["text"] == "Hi there! How was your day?"
    assert h.convo.messages[0]["hidden"] and h.convo.messages[1]["role"] == "assistant"


async def test_complete_sentence_gets_a_reply():
    h = Harness()
    h.llm.replies = ["Nice! What did you see there?"]
    h.asr.text_value = "I went to the park."
    await h.frames("speech", 30)
    await h.until(lambda: h.engine.state is State.AI_SPEAKING)
    user = h.turns("user")[0]
    assert user["text"] == "I went to the park."
    assert user["audio_start"] == 0.0
    assert abs(user["audio_end"] - 30 * 0.032) < 0.07
    start = next(e for e in h.events if e["type"] == "ai_speech_start")
    assert start["voice_to_voice_ms"] >= 500  # waited for the complete-sentence silence


async def test_unfinished_sentence_waits_for_the_learner():
    h = Harness()
    h.asr.text_value = "I think that"
    await h.frames("speech", 20)
    await h.frames("silence", 40)  # 1.3 s: long enough for a finished sentence, not for "I think that"
    assert h.engine.state is State.ENDPOINTING
    h.asr.text_value = "I think that dogs are great."
    h.llm.replies = ["Me too!"]
    await h.frames("speech", 20)
    await h.until(lambda: h.engine.state is State.AI_SPEAKING)
    assert [t["text"] for t in h.turns("user")] == ["I think that dogs are great."]


async def test_barge_in_stops_ai_and_keeps_only_heard_text():
    h = Harness()
    h.llm.replies = [LONG]
    h.engine.start_response("kickoff")
    await h.until(lambda: h.engine.state is State.AI_SPEAKING)
    await h.frames("silence", 5)
    h.asr.text_value = "Wait, I have a question."
    await h.frames("speech", 25)
    assert "duck" in h.types() and "barge_in" in h.types()
    assert h.engine.state is State.USER_SPEAKING
    ai = h.turns("ai")[0]
    assert ai["interrupted"] is True
    assert 0 < len(ai["text"].split()) < 18
    last = h.convo.messages[-1]
    assert last["role"] == "assistant" and last["heard"] == ai["text"]
    assert not last["content"].endswith("—")  # history keeps whole sentences (cut-offs get imitated)
    await h.frames("silence", 5)
    assert h.playback.is_idle()
    h.convo.add_user("Wait, I have a question.")
    note = h.convo.llm_messages()[-1]["content"]
    assert note.startswith("(The learner interrupted you; they only heard:") and ai["text"] in note


async def test_backchannel_does_not_stop_ai():
    h = Harness()
    h.llm.replies = [LONG]
    h.engine.start_response("kickoff")
    await h.until(lambda: h.engine.state is State.AI_SPEAKING)
    await h.frames("silence", 3)
    h.asr.text_value = "yeah"
    await h.frames("speech", 6)
    assert h.engine.state is State.DUCKING
    await h.until(lambda: "backchannel" in h.types())
    assert h.engine.state is State.AI_SPEAKING
    await h.until(lambda: h.engine.state is State.LISTENING)
    ai = h.turns("ai")[0]
    assert ai["interrupted"] is False and ai["text"] == LONG
    assert "barge_in" not in h.types()


async def test_long_backchannel_is_checked_not_cut_off():
    h = Harness()
    h.llm.replies = [LONG + " " + LONG]
    h.engine.start_response("kickoff")
    await h.until(lambda: h.engine.state is State.AI_SPEAKING)
    h.asr.text_value = "Yeah, yeah."
    await h.frames("speech", 25)  # 0.8 s: past confirm_ms, below max_backchannel_ms
    assert h.engine.state is State.DUCKING and "barge_in" not in h.types()
    await h.until(lambda: "backchannel" in h.types())
    assert h.engine.state is State.AI_SPEAKING


async def test_very_long_speech_always_interrupts():
    h = Harness()
    h.llm.replies = [LONG + " " + LONG]
    h.engine.start_response("kickoff")
    await h.until(lambda: h.engine.state is State.AI_SPEAKING)
    h.asr.text_value = "Yeah, yeah."
    await h.frames("speech", 50)  # 1.6 s
    assert "barge_in" in h.types() and h.engine.state is State.USER_SPEAKING


async def test_learner_continues_while_ai_is_preparing_reply():
    h = Harness()
    h.llm.delay = 0.4
    h.llm.replies = ["unused", "Oh, what kind of dog?"]
    h.asr.text_value = "I went to the park."
    await h.frames("speech", 20)
    await h.until(lambda: h.engine.state is State.RESPONDING)
    h.asr.text_value = "I went to the park with my dog."
    await h.frames("speech", 15)
    assert "user_continued" in h.types()
    assert h.engine.state is State.USER_SPEAKING
    assert not any(m["role"] == "user" for m in h.convo.messages)
    await h.until(lambda: h.engine.state is State.AI_SPEAKING, max_frames=1500)
    assert [t["text"] for t in h.turns("user")] == ["I went to the park with my dog."]


class CountingLLM(FakeLLM):
    def __init__(self):
        super().__init__()
        self.calls: list[list[dict]] = []

    async def stream_chat(self, messages):
        self.calls.append(messages)
        async for tok in super().stream_chat(messages):
            yield tok


async def test_speculative_reply_is_ready_when_the_turn_ends():
    h = Harness()
    h.llm = h.engine.llm = CountingLLM()
    h.llm.replies = ["Nice! What did you see there?"]
    h.asr.text_value = "I went to the park."
    await h.frames("speech", 30)
    await h.until(lambda: h.engine.state is State.AI_SPEAKING)
    t = h.types()
    assert t.index("spec_start") < t.index("user_turn_end") < t.index("spec_used")
    assert len(h.llm.calls) == 1 and h.llm.calls[0][-1]["content"] == "I went to the park."
    used = next(e for e in h.events if e["type"] == "spec_used")
    assert used["ready_chunks"] >= 1  # audio was synthesized before the turn was confirmed
    start = next(e for e in h.events if e["type"] == "ai_speech_start")
    assert start["latency_ms"] < 100  # nothing left to wait for but the output buffer
    assert h.turns("ai") == [] or h.turns("ai")[0]["text"]
    await h.until(lambda: h.engine.state is State.LISTENING)
    assert h.turns("ai")[0]["text"] == "Nice! What did you see there?"
    assert [m["role"] for m in h.convo.messages] == ["user", "assistant"]


async def test_speculative_reply_is_dropped_when_the_learner_goes_on():
    h = Harness()
    h.llm = h.engine.llm = CountingLLM()
    h.llm.replies = ["Wrong guess.", "Oh, with your dog?"]
    h.asr.text_value = "I went to the park."
    await h.frames("speech", 30)
    await h.frames("silence", 9)  # past VAD end + ASR, before the 0.5 s turn wait is over
    assert "spec_start" in h.types() and h.engine.state is State.ENDPOINTING
    h.asr.text_value = "I went to the park with my dog."
    await h.frames("speech", 20)
    assert "spec_dropped" in h.types()
    await h.until(lambda: h.engine.state is State.LISTENING and h.turns("ai"))
    assert h.turns("ai")[0]["text"] == "Oh, with your dog?"
    assert [t["text"] for t in h.turns("user")] == ["I went to the park with my dog."]
    assert h.llm.calls[-1][-1]["content"] == "I went to the park with my dog."
    assert not any(e["type"] == "ai_chunk" and "Wrong" in e["text"] for e in h.events)


async def test_no_speculation_for_unfinished_sentences():
    h = Harness()
    h.asr.text_value = "I think that"
    await h.frames("speech", 20)
    await h.frames("silence", 30)
    assert "spec_start" not in h.types()

