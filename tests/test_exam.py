"""Exam mode: scripts, the timed examiner flow (fake models) and answer scoring helpers."""

import asyncio

import numpy as np

from freetalk.analysis.exam_score import RUBRICS, _snap, answers_by_step, reference_accuracy, toeic_level
from freetalk.audio import Playback
from freetalk.config import Config
from freetalk.dialog import Transcript
from freetalk.events import EventLog
from freetalk.exam import EXAMS, ExamEngine, ExamScript, Step, build_script
from tests.test_engine import FakeASR, FakeTTS, FakeVAD


def test_scripts_follow_the_test_format():
    ielts = build_script("ielts", seed=1)
    parts = [s.part for s in ielts.steps if s.limit_s]
    assert parts.count("Part 1") == 6 and parts.count("Part 3") == 4
    talk = next(s for s in ielts.steps if s.id == "p2_talk")
    assert (talk.prep_s, talk.limit_s) == (60, 120) and "You should say" in talk.show

    toefl = build_script("toefl", seed=1)
    assert sum(1 for s in toefl.steps if s.reference) == 7
    assert [s.limit_s for s in toefl.steps if s.id.startswith("iv_") and s.limit_s] == [45] * 4

    toeic = build_script("toeic", seed=1)
    limits = {s.id: (s.prep_s, s.limit_s) for s in toeic.steps if s.limit_s}
    assert limits["q1"] == (45, 45) and limits["q5"] == (3, 15) and limits["q7"] == (3, 30)
    assert limits["q11"] == (45, 60)
    assert set(EXAMS) == {"ielts", "toefl", "toeic"}


def test_reference_accuracy_ignores_fillers_and_case():
    assert reference_accuracy("The study rooms are on the second floor.",
                              "um the study rooms are on the, uh, second floor") == 100.0
    assert reference_accuracy("The study rooms are on the second floor.", "the rooms are on second floor") == 75.0


def test_score_rounding():
    ielts = RUBRICS["ielts"]
    assert _snap(6.25, ielts) == 6.5 and _snap(6.75, ielts) == 7 and _snap(6.1, ielts) == 6
    assert _snap(187, RUBRICS["toeic"]) == 190 and toeic_level(190) == 8 and toeic_level(125) == 5


def test_answers_are_matched_to_questions():
    exam = {"steps": [{"id": "q1", "part": "P", "question": "Q1?", "limit_s": 30, "reference": ""},
                      {"id": "x", "part": "P", "question": "", "limit_s": 0},
                      {"id": "q2", "part": "P", "question": "Q2?", "limit_s": 30, "reference": "Hello there."}]}
    turns = [{"id": "u001", "role": "user", "qid": "q2"}]
    utts = [{"id": "u001", "text": "hello there", "start": 1.0, "end": 2.5}]
    rows = answers_by_step(exam, turns, utts)
    assert [(r["id"], r["answer"], r["spoken_s"]) for r in rows] == [("q1", "", 0.0), ("q2", "hello there", 1.5)]
    assert rows[1]["accuracy_pct"] == 100.0


async def test_exam_engine_runs_prep_and_timed_answers():
    cfg = Config()
    script = ExamScript("toeic", "TOEIC", [
        Step("intro", "", say="Welcome."),
        Step("q1", "Part", say="Read this.", show="Text", prep_s=0.3, limit_s=1.0, question="Read."),
        Step("q2", "Part", say="Question two?", limit_s=5.0, timed=False, question="Q2?"),
        Step("end", "", say="Bye."),
    ])
    asr = FakeASR()
    asr.text_value = "my answer"
    playback, log, transcript = Playback(24000), EventLog(None), Transcript()
    events = []
    log.subscribe(events.append)
    engine = ExamEngine(cfg, script, vad=FakeVAD(), asr=asr, tts=FakeTTS(), playback=playback, log=log,
                        transcript=transcript)
    engine.NO_ANSWER_S = 0.5
    frames: asyncio.Queue = asyncio.Queue()
    task = asyncio.create_task(engine.run(frames))
    idx = 0
    for _ in range(2000):
        if task.done():
            break
        # the learner keeps talking through q1 (hits the time limit) and says nothing for q2
        last = next((e for e in reversed(events) if e["type"].startswith("exam_")), {})
        speak = last.get("type") == "exam_answer" and last.get("id") == "q1"
        await frames.put((idx, np.full(512, 0.9 if speak else 0.0, dtype=np.float32)))
        idx += 512
        playback.render(768)
        await asyncio.sleep(0.002)
    assert task.done() and task.exception() is None
    types = [e["type"] for e in events]
    assert types[0] == "exam_start" and types[-1] == "exam_done" and "exam_prep" in types
    ends = {e["id"]: e for e in events if e["type"] == "exam_answer_end"}
    assert ends["q1"]["timed_out"] and not ends["q2"]["timed_out"]  # q2: nothing said, moved on
    users = [t for t in transcript.turns if t["role"] == "user"]
    assert [(u["text"], u["qid"]) for u in users] == [("my answer", "q1")]
    assert "exam_no_answer" in types
