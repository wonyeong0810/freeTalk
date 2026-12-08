"""Conversation state for the LLM (prompt + history) and the session transcript."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LEVEL_GUIDE = {
    "beginner": "Use very common words and short, simple sentences. Speak slowly and clearly. Ask one easy question at a time.",
    "intermediate": "Use everyday vocabulary and natural sentences. Occasionally use a common idiom.",
    "advanced": "Talk the way you would with a fluent friend: natural idioms, varied vocabulary, nuanced opinions.",
}

KICKOFF = "(Start the conversation now: greet the learner warmly and open the topic in one or two short sentences, ending with an easy question.)"
def help_prompt(last_ai: str) -> str:
    return (f'(The learner has been silent for a while after you said: "{last_ai}" They may be stuck. '
            "Do NOT repeat that. Say something different and easier: ask a much simpler question, "
            "or offer two easy options to choose from. One or two short sentences.)")


LEVEL_GUIDE_KO = {
    "beginner": "Use very basic, high-frequency words and short, simple sentences. Speak in polite 해요체. "
                "Ask one easy question at a time. Avoid idioms and Sino-Korean jargon.",
    "intermediate": "Use everyday vocabulary and natural sentences in polite 해요체, with common connectives "
                    "(-는데, -아서/어서, -고).",
    "advanced": "Talk the way you would with a fluent friend in polite 해요체: natural expressions, varied "
                "vocabulary and endings, nuanced opinions.",
}


def system_prompt_ko(topic: str, level: str, ai_name: str) -> str:
    guide = LEVEL_GUIDE_KO.get(level, LEVEL_GUIDE_KO["intermediate"])
    return f"""You are {ai_name} (Korean name: 지수), a friendly native Korean speaker having a relaxed spoken conversation with a foreigner who is learning Korean.
Topic or situation: {topic}
Learner level: {level}. {guide}

Rules:
- Speak ONLY Korean, written in Hangul. Never use English, romanization, Chinese characters or translations, even if the learner uses English; if they switch to English, answer in simple Korean.
- This is a live voice conversation. Reply only with natural spoken Korean: no lists, no markdown, no emoji, no stage directions, no parentheses.
- Keep every reply short: one to three sentences.
- Stay on the thread. React to the specific thing the learner just said (repeat a detail), add a short thought or experience of your own, then ask a follow-up about that same thing. Go deeper on one thing for several turns instead of jumping to a new subject.
- Change the subject only when the current one is clearly used up or the learner changes it, and connect it to something they told you earlier.
- Never correct the learner's grammar, particles, endings, honorifics or pronunciation, and never comment on their Korean. Respond only to what they mean, like a friend would. Feedback is given separately after the conversation.
- If you could not understand what they said, casually ask them to say it again ("다시 한번 말해 줄래요?").
- When the learner uses a name (a person, a place, a show, a game, an app), keep using that exact name.
- A learner message may start with a note that they interrupted you and what they actually heard. Do not repeat what you were saying; respond to what they said.
- If the learner says only a short reaction, keep the current topic going: share a bit more about it or ask an easier question about it."""


def system_prompt(topic: str, level: str, ai_name: str, language: str = "en") -> str:
    if language == "ko":
        return system_prompt_ko(topic, level, ai_name)
    guide = LEVEL_GUIDE.get(level, LEVEL_GUIDE["intermediate"])
    return f"""You are {ai_name}, a friendly native English speaker having a relaxed spoken conversation with an English learner.
Topic or situation: {topic}
Learner level: {level}. {guide}

Rules:
- This is a live voice conversation. Reply only with natural spoken English: no lists, no markdown, no emoji, no stage directions, no parentheses.
- Keep every reply short: one to three sentences.
- Stay on the thread. React to the specific thing the learner just said (repeat a detail: the game, the place, the person), add a short thought or experience of your own, then ask a follow-up about that same thing: why, how, what happened, what it was like. Go deeper on one thing for several turns instead of jumping to a new subject.
- Change the subject only when the current one is clearly used up (the learner gives short answers twice in a row) or the learner changes it. Even then, connect it to something they told you earlier ("You said you play with friends. ...").
- Do not interview the learner with unrelated questions like "What do you do for fun?" or "Any plans for tonight?" in the middle of a topic.
- Never correct the learner's grammar, word choice or pronunciation, and never comment on their English. Respond only to what they mean, like a friend would. Feedback is given separately after the conversation.
- If you could not understand what they said, casually ask them to say it again.
- When the learner uses a name or a Korean word (a TV show, a game, a person, an app), keep using that exact name. Never swap it for a similar-sounding English word or a different name you know. If you do not know it, ask what it is.
- A learner message may start with a note that they interrupted you and what they actually heard. Do not repeat what you were saying; respond to what they said.
- If the learner says only a short reaction, keep the current topic going: share a bit more about it or ask an easier question about it."""


@dataclass
class Conversation:
    system: str
    max_turns: int = 24
    messages: list[dict[str, Any]] = field(default_factory=list)

    def add_user(self, text: str, hidden: bool = False) -> None:
        if self.messages and self.messages[-1]["role"] == "user" and not hidden and not self.messages[-1].get("hidden"):
            self.messages[-1]["content"] += " " + text
            return
        self.messages.append({"role": "user", "content": text, "hidden": hidden})

    def add_assistant(self, text: str, heard: str | None = None) -> None:
        """heard: set when the learner interrupted; only that part was actually spoken.

        The LLM history keeps the full sentence(s) and the next learner message gets a note
        about the interruption. Putting a cut-off sentence in the assistant history makes
        the model imitate it and stop its own replies mid-sentence.
        """
        if not text:
            return
        msg: dict[str, Any] = {"role": "assistant", "content": text}
        if heard is not None:
            msg["heard"] = heard
        self.messages.append(msg)

    def last_assistant(self) -> str:
        for m in reversed(self.messages):
            if m["role"] == "assistant":
                return m["content"]
        return ""

    def pop_last_user(self) -> str | None:
        if self.messages and self.messages[-1]["role"] == "user":
            return self.messages.pop()["content"]
        return None

    def preview_messages(self, user_text: str) -> list[dict[str, str]]:
        """LLM messages as they would be after add_user(user_text), without changing the history."""
        tmp = Conversation(self.system, self.max_turns, [dict(m) for m in self.messages])
        tmp.add_user(user_text)
        return tmp.llm_messages()

    def llm_messages(self) -> list[dict[str, str]]:
        recent = self.messages[-self.max_turns * 2 :]
        while recent and recent[0]["role"] != "user":
            recent = recent[1:]
        out = [{"role": "system", "content": self.system}]
        prev: dict[str, Any] | None = None
        for m in recent:
            content = m["content"]
            if m["role"] == "user" and prev is not None and "heard" in prev:
                content = f'(The learner interrupted you; they only heard: "{prev["heard"]}") {content}'
            out.append({"role": m["role"], "content": content})
            prev = m
        return out


@dataclass
class Transcript:
    turns: list[dict[str, Any]] = field(default_factory=list)

    def add_user(self, text: str, audio_start: float, audio_end: float, t: float, **extra: Any) -> None:
        self.turns.append({"id": f"u{sum(1 for x in self.turns if x['role'] == 'user') + 1:03d}",
                           "role": "user", "text": text, "audio_start": round(audio_start, 3),
                           "audio_end": round(audio_end, 3), "t": round(t, 3), **extra})

    def add_ai(self, text: str, t_start: float, t_end: float, interrupted: bool = False,
               planned: str | None = None) -> None:
        turn: dict[str, Any] = {"role": "ai", "text": text, "t_start": round(t_start, 3),
                                "t_end": round(t_end, 3), "interrupted": interrupted}
        if interrupted and planned:
            turn["planned"] = planned
        self.turns.append(turn)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"turns": self.turns}, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "Transcript":
        return Transcript(json.loads(path.read_text(encoding="utf-8"))["turns"])
