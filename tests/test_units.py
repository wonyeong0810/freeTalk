import numpy as np

from freetalk.analysis.fluency import analyze_fluency, find_repetitions, mattr
from freetalk.analysis.grammar import clean_words, validate
from freetalk.audio import Playback
from freetalk.config import TurnConfig, VADConfig
from freetalk.dialog import Conversation
from freetalk.text import SentenceChunker, clean_for_tts, heard_text
from freetalk.turn import classify_short_speech, required_silence_ms
from freetalk.vad import VADTracker

# ---------------------------------------------------------------- turn taking


def test_required_silence_depends_on_completeness():
    c = TurnConfig()
    assert required_silence_ms("I went to the park.", c) == c.complete_silence_ms
    assert required_silence_ms("I think that.", c) == c.incomplete_silence_ms  # ASR adds a period anyway
    assert required_silence_ms("Because the", c) == c.incomplete_silence_ms
    assert required_silence_ms("I was, um", c) == c.incomplete_silence_ms
    assert required_silence_ms("well, I guess,", c) == c.incomplete_silence_ms
    assert required_silence_ms("I went to the park", c) == c.default_silence_ms
    assert required_silence_ms("I went to the park.", c, patience=1.5) == int(c.complete_silence_ms * 1.5)


def test_classify_short_speech():
    assert classify_short_speech("Yeah.") == "backchannel"
    assert classify_short_speech("Mm-hmm.") == "backchannel"
    assert classify_short_speech("Oh, really?") == "backchannel"
    assert classify_short_speech("") == "noise"
    assert classify_short_speech("Wait.") == "interrupt"
    assert classify_short_speech("Sorry, what?") == "interrupt"
    assert classify_short_speech("I don't think so") == "interrupt"


def test_vad_tracker_hysteresis():
    t = VADTracker(VADConfig(min_speech_ms=96, min_silence_ms=192), 32)
    assert [t.update(1.0) for _ in range(3)] == [None, None, "start"]
    assert t.update(0.0) is None  # a short dip does not end speech
    assert t.update(1.0) is None
    events = [t.update(0.0) for _ in range(6)]
    assert events[-1] == "end" and events.count("end") == 1
    assert t.silence_ms == 192


# ---------------------------------------------------------------- text


def test_chunker_splits_sentences_and_keeps_abbreviations():
    c = SentenceChunker()
    out = []
    for tok in "Hi Dr. Kim! How are you? I'm fine".split(" "):
        out += c.feed(tok + " ")
    out += c.flush()
    assert out == ["Hi Dr. Kim!", "How are you?", "I'm fine"]


def test_chunker_splits_long_first_sentence_at_clause():
    c = SentenceChunker(first_clause_words=6)
    out = c.feed("Well, that sounds like a really fun weekend, honestly I would love to ")
    assert out and out[0].endswith(",")


def test_clean_for_tts():
    assert clean_for_tts("*laughs* That's **great**! 😀") == "That's great!"


def test_heard_text():
    chunks = [(1, "Hello there.", 1000), (2, "How was your day today?", 1000)]
    assert heard_text(chunks, {1: 1000, 2: 1000}) == ("Hello there. How was your day today?", True)
    assert heard_text(chunks, {1: 1000, 2: 400}) == ("Hello there. How was", False)
    assert heard_text(chunks, {1: 1000}) == ("Hello there.", True)


# ---------------------------------------------------------------- playback


def test_playback_events_gain_and_fade():
    events = []
    p = Playback(24000, listener=lambda k, c: events.append((k, c)))
    p.enqueue(1, np.ones(100, dtype=np.float32))
    p.enqueue(2, np.ones(100, dtype=np.float32))
    out = p.render(150)
    assert out[:100].min() == 1.0
    assert ("chunk_start", 1) in events and ("chunk_end", 1) in events and ("chunk_start", 2) in events
    p.set_gain(0.2)
    out = p.render(20)
    assert out[-1] < 0.25  # ramped down to the ducking gain
    p.stop(30)
    p.render(40)
    assert p.is_idle() and events[-1][0] == "stopped"
    assert p.played() == {1: 100, 2: 100}


# ---------------------------------------------------------------- conversation


def test_conversation_merges_consecutive_user_messages_and_starts_with_user():
    c = Conversation("sys", max_turns=1)
    c.add_user("hi", hidden=True)
    c.add_assistant("Hello!")
    c.add_user("I went")
    c.add_user("to the park")
    msgs = c.llm_messages()
    assert msgs[0]["role"] == "system"
    assert msgs[-1] == {"role": "user", "content": "I went to the park"}
    assert msgs[1]["role"] == "user"


# ---------------------------------------------------------------- analysis


def W(text, start, end, prob=0.95):
    return {"text": text, "start": start, "end": end, "prob": prob}


def test_fluency_metrics():
    words = [W("I", 0.0, 0.2), W("went", 0.2, 0.5), W("to", 0.5, 0.6), W("the,", 0.6, 0.8),
             W("um,", 0.9, 1.1), W("the", 2.4, 2.6), W("park.", 2.6, 3.0)]
    f = analyze_fluency([{"id": "u001", "words": words}], response_latencies=[0.8, 1.2])
    assert f["words"] == 6
    assert f["fillers"] == 1 and f["filler_breakdown"] == {"um": 1}
    assert f["long_pauses"] == 1 and f["long_pause_list"][0]["duration"] == 1.3
    assert f["long_pause_list"][0]["kind"] == "mid_clause"  # "the, um, ⏸ the park": a comma after a filler is not a boundary
    assert f["speaking_time_s"] == 3.0
    assert f["wpm"] == 120.0
    assert f["mean_length_of_run"] == 3.0  # runs: [I went to the] [the park]
    assert f["response_latency_mean_s"] == 1.0


def test_pause_after_asr_period_on_unfinished_word_is_mid_clause():
    words = [W("I", 0.0, 0.2), W("think", 0.2, 0.5), W("that.", 0.5, 0.8), W("The", 2.5, 2.7), W("weather.", 2.7, 3.0),
             W("Then", 4.5, 4.7), W("rain.", 4.7, 5.0)]
    kinds = [p["kind"] for p in analyze_fluency([{"id": "u1", "words": words}])["long_pause_list"]]
    assert sorted(kinds) == ["boundary", "mid_clause"]


def test_repetitions_and_mattr():
    assert find_repetitions("I I went to the the store".split()) == ["i", "the"]
    assert find_repetitions("I went I went home".split()) == ["i went"]
    assert mattr(["a", "b", "a", "b"], window=25) == 0.5


def test_clean_words_removes_disfluencies():
    words = [W("I", 0, 0), W("I", 0, 0), W("go-", 0, 0), W("uh,", 0, 0), W("went", 0, 0), W("home.", 0, 0)]
    assert clean_words(words) == "I went home."


def test_validate_drops_hallucinated_spans_and_flags_low_confidence():
    utt = {"id": "u1", "start": 1.0, "end": 2.0, "text": "Yesterday I go park.",
           "clean": "Yesterday I go park.",
           "words": [W("Yesterday", 0, 0), W("I", 0, 0), W("go", 0, 0, prob=0.3), W("park.", 0, 0)]}
    item = {"errors": [
        {"span": "go", "type": "verb_tense", "correction": "went", "explanation_ko": "과거", "severity": "major"},
        {"span": "goes to", "type": "verb_form", "correction": "x", "explanation_ko": "", "severity": "minor"},
        {"span": "park", "type": "made_up", "correction": "the park", "explanation_ko": "", "severity": "weird"},
    ], "corrected": "Yesterday I went to the park.", "natural_alternative": "", "self_corrections": []}
    r = validate(item, utt, low_conf=0.55)
    assert [e["span"] for e in r["errors"]] == ["go", "park"]
    assert r["errors"][0]["uncertain"] is True
    assert r["errors"][1]["type"] == "other" and r["errors"][1]["severity"] == "minor"


async def test_grammar_fallback_and_failure_marking():
    from freetalk.analysis.grammar import analyze_grammar
    from freetalk.analysis.run import accuracy
    from freetalk.llm import LLMError

    utt = {"id": "u001", "start": 0.0, "end": 1.0, "text": "I played guitar since I was a student.",
           "words": [{"text": w, "start": 0, "end": 0, "prob": 0.9} for w in "I played guitar since I was a student.".split()]}
    item = {"id": "u001", "errors": [{"span": "played", "correction": "have been playing", "type": "verb_tense",
                                      "explanation_ko": "", "severity": "major"}],
            "corrected": "I have been playing guitar since I was a student.", "natural_alternative": "",
            "self_corrections": []}

    class LLM:
        def __init__(self, ok_on):
            self.calls, self.ok_on = [], ok_on

        async def complete_json(self, messages, schema, *, extra=None, **kw):
            self.calls.append(extra)
            if extra in self.ok_on:
                return {"items": [item]}
            raise LLMError("truncated")

    think, nothink = {"t": True}, {"t": False}
    llm = LLM(ok_on=[nothink])
    res = await analyze_grammar(llm, [dict(utt)], model=None, batch_size=6, low_conf=0.5, num_ctx=1,
                                extra=think, fallback_extra=nothink)
    assert llm.calls == [think, nothink]
    assert res[0]["errors"][0]["correction"] == "have been playing" and not res[0].get("failed")

    res = await analyze_grammar(LLM(ok_on=[]), [dict(utt)], model=None, batch_size=6, low_conf=0.5, num_ctx=1,
                                extra=think, fallback_extra=nothink)
    assert res[0]["failed"] and res[0]["errors"] == []
    acc = accuracy(res, 8)
    assert acc["utterances"] == 0 and acc["error_free_ratio_pct"] is None and acc["failed_utterances"] == 1


def test_validate_ignores_punctuation_only_corrections():
    utt = {"id": "u1", "start": 0, "end": 1, "text": "Maybe rock music and, some jazz.",
           "clean": "Maybe rock music and, some jazz.", "words": []}
    item = {"errors": [{"span": "Maybe rock music and, some jazz.", "correction": "Maybe rock music and some jazz."},
                       {"span": "and, some", "correction": "And some"},
                       {"span": "rock music", "correction": "rock songs"}]}
    assert [e["correction"] for e in validate(item, utt, 0.5)["errors"]] == ["rock songs"]


def test_pronunciation_summary_groups_confusions():
    from freetalk.analysis.pronunciation import summarize_pronunciation

    words = [{"word": w, "t": i, "end": i + 0.3, "clarity": 0.8, "phones": []}
             for i, w in enumerate(["I", "like", "rock", "music", "very", "much"])]
    issues = [{"utt": "u1", "word": "rock", "t": 2, "end": 2.3, "phones": ["ɹ", "ɑː", "k"], "expected": "ɹ",
               "heard": "l", "strength": 2.0},
              {"utt": "u1", "word": "very", "t": 4, "end": 4.3, "phones": ["v", "ɛ", "ɹ", "i"], "expected": "v",
               "heard": "b", "strength": 1.5},
              {"utt": "u2", "word": "Rock", "t": 9, "end": 9.3, "phones": ["ɹ", "ɑː", "k"], "expected": "ɹ",
               "heard": "l", "strength": 1.2}]
    p = summarize_pronunciation([{"words": words, "issues": issues}])
    assert p["scored_words"] == 6 and p["words_with_issues"] == 3 and p["clear_ratio_pct"] == 50.0
    top = p["by_type"][0]
    assert (top["label"], top["count"], top["words"]) == ("r → l", 2, ["rock"]) and top["tip"]


def test_report_includes_pronunciation_section():
    from freetalk.analysis.report import render

    f = {k: 0 for k in ["wpm", "articulation_wpm", "mean_length_of_run", "mid_clause_pauses", "long_pauses",
                        "fillers", "fillers_per_100", "repetitions", "fragments", "unique_words", "mattr", "words"]}
    f.update(mid_clause_pause_mean_s=None, response_latency_mean_s=None, long_pause_list=[], repetition_list=[],
             fragment_list=[], filler_breakdown={})
    a = {"session": {"started_at": "2026-12-08T10:00:00", "topic": "t", "level": "intermediate", "duration_s": 60},
         "fluency": f, "accuracy": {"utterances": 1, "error_free_ratio_pct": 100, "errors_per_100_words": 0,
                                    "major_errors": 0}, "grammar": [], "summary": {},
         "pronunciation": {"scored_words": 4, "words_with_issues": 1, "clear_ratio_pct": 75.0, "issues": [],
                           "by_type": [{"label": "v → b", "count": 1, "words": ["very"], "tip": "윗니"}]}}
    md = render(a)
    assert "## 발음" in md and "**v → b** 1회: very" in md and "75.0%" in md


def test_mispronounced_words_move_from_grammar_to_pronunciation():
    from freetalk.analysis.pronunciation import G2P, misheard_words, sound_confusions

    g2p = G2P()
    pairs, other = sound_confusions(g2p(["very"])[0], g2p(["burry"])[0])
    assert pairs == [("v", "b")] and other == 0
    pairs, other = sound_confusions(g2p(["family"])[0], g2p(["pay"])[0] + g2p(["melee"])[0])
    assert ("f", "p") in pairs and other == 0
    assert sound_confusions(g2p(["parents"])[0], g2p(["pamelee"])[0])[1] > 0  # not a sound-alike

    words = [{"text": t, "start": i * 0.3, "end": i * 0.3 + 0.25} for i, t in enumerate("My Burry favorite band".split())]
    grammar = [{"id": "u1", "start": 0, "end": 1.2, "original": "My Burry favorite band", "corrected": "x",
                "errors": [{"span": "Burry", "correction": "very", "type": "word_choice"},
                           {"span": "band", "correction": "bands", "type": "plural"}]}]
    moved = misheard_words(grammar, [{"id": "u1", "words": words}], g2p)
    assert [(m["word"], m["heard_as"], m["expected"], m["heard"], m["t"]) for m in moved] == \
        [("very", "Burry", "v", "b", 0.3)]
    assert [e["span"] for e in grammar[0]["errors"]] == ["band"]


def test_misheard_words_fix_corrected_text_and_drop_rewrites_of_them():
    from freetalk.analysis.pronunciation import G2P, misheard_words

    def utt(uid, text, alt):
        return {"id": uid, "start": 0, "end": 2, "original": text, "corrected": text, "natural_alternative": alt,
                "errors": [{"span": "Burry" if "Burry" in text else "Pamelee",
                            "correction": "very" if "Burry" in text else "family", "type": "mispronounced"}]}

    grammar = [
        utt("u1", "My Burry favorite band is from England.", "My favorite band is from England."),  # dropped the word
        utt("u2", "I listen with my Pamelee in the car.", "I listen with my family in the car."),  # repeats the fix
        utt("u3", "I listen with my Pamelee in the car.", "I usually listen to it with my family while driving."),
    ]
    misheard_words(grammar, [{"id": g["id"], "words": []} for g in grammar], G2P())
    assert grammar[0]["corrected"] == "My very favorite band is from England."
    assert grammar[1]["corrected"] == "I listen with my family in the car."
    assert [g["natural_alternative"] for g in grammar] == \
        ["", "", "I usually listen to it with my family while driving."]


def test_acoustic_findings_on_misheard_words_are_dropped():
    from freetalk.analysis.pronunciation import summarize_pronunciation

    words = [{"word": "Pamelee", "t": 1, "end": 1.4, "clarity": 0.6, "phones": []}]
    acoustic = [{"utt": "u1", "word": "Pamelee", "t": 1, "end": 1.4, "phones": [], "expected": "iː", "heard": "ɪ",
                 "strength": 1.3}]
    moved = [{"utt": "u1", "word": "family", "heard_as": "Pamelee", "t": 1, "end": 1.4, "phones": [],
              "expected": "f", "heard": "p", "strength": None, "source": "transcript"}]
    p = summarize_pronunciation([{"words": words, "issues": acoustic}], moved)
    assert [g["label"] for g in p["by_type"]] == ["f → p"]


def test_llm_profiles_resolve_over_the_default():
    from freetalk.config import Config, llm_profile

    cfg = Config()
    cfg.llm.model, cfg.analysis.llm_extra = "bonsai", {"think": 1}
    cfg.llm_profiles = {"q": {"label": "Q", "model": "qwen", "base_url": "http://x:1", "analysis_extra": {"a": 1}}}
    d = llm_profile(cfg, "default")
    assert d.llm is cfg.llm and d.analysis_extra == {"think": 1}
    q = llm_profile(cfg, "q")
    assert (q.label, q.llm.model, q.llm.base_url, q.analysis_extra) == ("Q", "qwen", "http://x:1", {"a": 1})
    assert cfg.llm.model == "bonsai" and cfg.llm_profiles["q"]["label"] == "Q"  # not mutated
    o = llm_profile(cfg, "ollama:gemma4:12b")
    assert (o.llm.backend, o.llm.model, o.llm.server_command) == ("ollama", "gemma4:12b", [])
    assert llm_profile(cfg, "missing").name == "default"


# ------------------------------------------------------------ Korean-learner mode

def test_korean_unfinished_sentences_wait_longer():
    c = TurnConfig()
    assert required_silence_ms("어제 친구랑 홍대에 갔어요.", c) == c.complete_silence_ms
    assert required_silence_ms("어제 친구랑 홍대에 갔는데", c) == c.incomplete_silence_ms
    assert required_silence_ms("그래서 저는", c) == c.incomplete_silence_ms


def test_korean_short_speech_is_classified():
    assert classify_short_speech("음") == "backchannel"
    assert classify_short_speech("잠깐만요, 질문 있어요") == "interrupt"


def test_korean_grammar_schema_uses_korean_error_types():
    from freetalk.analysis.grammar import schema_for

    def enum(lang):
        return schema_for(lang)["properties"]["items"]["items"]["properties"]["errors"]["items"]["properties"]["type"]["enum"]

    assert "particle" in enum("ko") and "article" not in enum("ko")
    assert "article" in enum("en") and "particle" not in enum("en")


def test_korean_system_prompt_is_korean_only():
    from freetalk.dialog import system_prompt

    p = system_prompt("food", "beginner", "Jisu", language="ko")
    assert "Korean" in p and "지수" in p
    assert p != system_prompt("food", "beginner", "Jisu")


def test_korean_fluency_counts_syllables():
    words = [{"text": t, "start": i * 0.5, "end": i * 0.5 + 0.4, "prob": 0.9}
             for i, t in enumerate(["저는", "학생이에요."])]
    f = analyze_fluency([{"id": 1, "words": words}])
    assert f["spm"] and f["spm"] > 0


def test_korean_session_report_is_in_english():
    from freetalk.analysis.report import render

    f = {k: 0 for k in ["wpm", "articulation_wpm", "mean_length_of_run", "mid_clause_pauses", "long_pauses",
                        "fillers", "fillers_per_100", "repetitions", "fragments", "unique_words", "mattr", "words"]}
    f.update(spm=180, mid_clause_pause_mean_s=None, response_latency_mean_s=None, long_pause_list=[],
             repetition_list=[], fragment_list=[], filler_breakdown={})
    a = {"session": {"started_at": "2026-12-08T10:00:00", "topic": "t", "level": "beginner", "duration_s": 60,
                     "language": "ko"},
         "fluency": f, "accuracy": {"utterances": 1, "error_free_ratio_pct": 100, "errors_per_100_words": 0,
                                    "major_errors": 0}, "grammar": [], "summary": {}}
    md = render(a)
    assert md.startswith("# Korean conversation feedback") and "syllables/min" in md and "발음" not in md


def test_editions_fix_language_and_keep_data_apart():
    from argparse import Namespace
    from pathlib import Path

    from freetalk.cli import _load

    en = _load(Namespace(config=None, edition="en"))
    ko = _load(Namespace(config=None, edition="ko"))
    assert en.session.language == "en" and ko.session.language == "ko"
    assert Path(ko.session.data_dir) == Path(en.session.data_dir) / "ko"
