"""Speaking test modes (IELTS Academic, TOEFL iBT, TOEIC Speaking): a scripted examiner with prep and answer timers.

The examiner reads fixed prompts; the learner answers within the official time limits. Nothing is scored
during the test: answers are recorded and scored after the session like a normal conversation.
"""

from __future__ import annotations

import asyncio
import random
from concurrent.futures import Executor
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .audio import Playback
from .config import Config
from .dialog import Transcript
from .events import EventLog
from .text import SentenceChunker, clean_for_tts
from .vad import VADTracker

EXAMS = {
    "ielts": {"label": "IELTS Academic", "desc": "Part 1 인터뷰 · Part 2 큐카드 · Part 3 토론"},
    "toefl": {"label": "TOEFL iBT", "desc": "Listen and Repeat · Take an Interview"},
    "toeic": {"label": "TOEIC Speaking", "desc": "읽기 · 질문 응답 · 정보 활용 · 의견 말하기"},
}


@dataclass
class Step:
    id: str
    part: str  # shown in the UI, e.g. "Part 2"
    say: str = ""  # what the examiner says (spoken)
    show: str = ""  # text shown on screen (cue card, passage, schedule)
    show_title: str = ""
    prep_s: float = 0.0
    limit_s: float = 0.0  # 0: the examiner only speaks, no answer
    timed: bool = True  # timed tasks run to the limit unless the learner stops for a while
    reference: str = ""  # text the learner should reproduce (read aloud, listen and repeat)
    question: str = ""  # the question being answered, for scoring


@dataclass
class ExamScript:
    exam: str
    label: str
    steps: list[Step] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"exam": self.exam, "label": self.label, "steps": [asdict(s) for s in self.steps]}


# ---------------------------------------------------------------------------------------------- IELTS

IELTS_PART1 = [
    ("Let's talk about where you live.", ["Do you live in a house or an apartment?",
                                           "What do you like most about your neighbourhood?",
                                           "Is there anything you would like to change about the area?",
                                           "Do you think you will live there for a long time?"]),
    ("Let's talk about your work or studies.", ["Do you work or are you a student?",
                                                 "Why did you choose that job or subject?",
                                                 "What is the most difficult part of it?",
                                                 "What would you like to do in the future?"]),
    ("Let's talk about music.", ["How often do you listen to music?",
                                 "What kind of music do you like?",
                                 "Did you learn to play an instrument when you were a child?",
                                 "Do you prefer listening to music alone or with other people?"]),
    ("Let's talk about food.", ["What is your favourite food?",
                                "Do you often cook at home?",
                                "Is there any food you did not like as a child but like now?",
                                "Do you think people eat more healthily now than in the past?"]),
    ("Let's talk about weekends.", ["What do you usually do at the weekend?",
                                    "Do you prefer busy or relaxing weekends?",
                                    "What did you do last weekend?",
                                    "Are weekends different now from when you were younger?"]),
]

IELTS_PART2 = [
    {"card": "Describe a skill you learned that you found difficult.",
     "points": ["what the skill was", "when and how you learned it", "why it was difficult",
                "and explain how you feel about it now."],
     "rounding": "Do you think you will learn more skills like this in the future?",
     "part3_intro": "We've been talking about a skill you learned. Now I'd like to discuss learning in general.",
     "part3": ["What skills do you think children should learn at school?",
               "Is it better to learn a skill from a teacher or by yourself? Why?",
               "Why do some adults find it hard to learn new things?",
               "How do you think technology will change the way people learn in the future?"]},
    {"card": "Describe a place you visited that you would like to visit again.",
     "points": ["where it was", "when you went there", "what you did there",
                "and explain why you would like to go there again."],
     "rounding": "Do you usually travel with other people or alone?",
     "part3_intro": "We've been talking about a place you visited. Now let's discuss tourism.",
     "part3": ["Why do you think people like to travel to other countries?",
               "What are the good and bad effects of tourism on a city?",
               "Do you think travel will become more or less popular in the future?",
               "Should governments limit the number of tourists in popular places?"]},
    {"card": "Describe a person who has influenced you.",
     "points": ["who this person is", "how you know them", "what they did",
                "and explain why they have influenced you."],
     "rounding": "Do you still keep in touch with this person?",
     "part3_intro": "We've been talking about a person who influenced you. Now let's talk about role models.",
     "part3": ["What kind of people do young people look up to today?",
               "Do you think famous people have a responsibility to be good role models?",
               "How do parents influence their children's choices?",
               "Is the influence of friends stronger than the influence of family? Why?"]},
    {"card": "Describe a piece of technology you use every day.",
     "points": ["what it is", "how long you have used it", "what you use it for",
                "and explain how your life would be different without it."],
     "rounding": "Do you think you use it too much?",
     "part3_intro": "We've been talking about technology you use. Now let's discuss technology and society.",
     "part3": ["How has technology changed the way people communicate?",
               "Do older people find it harder to use new technology? Why?",
               "Are there any jobs that technology will never replace?",
               "Do you think people depend too much on their phones?"]},
]


def ielts_script(rng: random.Random) -> ExamScript:
    s = ExamScript("ielts", EXAMS["ielts"]["label"])
    add = s.steps.append
    add(Step("intro", "Part 1", say="Good morning. This is the speaking part of the IELTS test. "
                                    "In this first part, I'd like to ask you some questions about yourself."))
    n = 0
    for intro, qs in rng.sample(IELTS_PART1, 2):
        for k, q in enumerate(qs[:3]):
            n += 1
            say = f"{intro} {q}" if k == 0 else q
            add(Step(f"p1_{n}", "Part 1", say=say, limit_s=45, timed=False, question=q))
    c = rng.choice(IELTS_PART2)
    card = "\n".join([c["card"], "", "You should say:", *(f"• {p}" for p in c["points"])])
    add(Step("p2_card", "Part 2", say="Now I'm going to give you a topic, and I'd like you to talk about it "
                                      "for one to two minutes. You have one minute to think about what you're "
                                      "going to say. You can make some notes if you wish. Here is your topic.",
             show=card, show_title="Cue card"))
    add(Step("p2_talk", "Part 2", say="All right? Remember you have one to two minutes for this. "
                                      "I'll tell you when the time is up. Can you start speaking now, please?",
             show=card, show_title="Cue card", prep_s=60, limit_s=120, question=card))
    add(Step("p2_round", "Part 2", say=f"Thank you. {c['rounding']}", limit_s=30, timed=False,
             question=c["rounding"]))
    for k, q in enumerate(c["part3"]):
        say = f"Thank you. {c['part3_intro']} {q}" if k == 0 else q
        add(Step(f"p3_{k + 1}", "Part 3", say=say, limit_s=75, timed=False, question=q))
    add(Step("end", "", say="Thank you. That is the end of the speaking test."))
    return s


# ---------------------------------------------------------------------------------------------- TOEFL

TOEFL_REPEAT = [
    ["Welcome to the campus library.", "The study rooms are on the second floor.",
     "You can borrow up to ten books at a time.", "Please return your books before the due date.",
     "Printers are available next to the information desk.",
     "Group study rooms can be reserved online up to a week in advance.",
     "If you need help finding a book, ask a librarian at the front desk."],
    ["Welcome to the student fitness center.", "Please show your student card at the entrance.",
     "Lockers are free for all students.", "The swimming pool opens at seven in the morning.",
     "Towels can be rented at the front counter.",
     "Fitness classes are held every weekday evening in the main studio.",
     "Remember to clean the equipment with a wipe after you use it."],
    ["Welcome to the science building tour.", "The main lecture hall is on your left.",
     "Lab coats must be worn in all laboratories.", "Food and drinks are not allowed in the labs.",
     "The computer room is open until ten at night.",
     "Students can book time on the research equipment through the department website.",
     "Please follow the safety instructions posted on the wall of each room."],
]

TOEFL_INTERVIEW = [
    ("We're doing research on how students use technology for learning.",
     ["How do you usually use technology when you study?",
      "Some people say online classes are as good as classes in person. What do you think?",
      "What is one problem with using technology for learning, and how could it be solved?",
      "Should universities require all students to take a course on using technology responsibly? Why or why not?"]),
    ("We're doing research on how people spend their free time.",
     ["What do you usually do in your free time?",
      "Do you think it is better to spend free time alone or with other people? Why?",
      "Some people say students today have less free time than in the past. Do you agree?",
      "Should schools give students less homework so they have more free time? Explain your view."]),
    ("We're doing research on city life and the environment.",
     ["How do you usually get around in your city?",
      "What is one thing your city does well to protect the environment?",
      "Some people think cars should be banned from city centers. What is your opinion?",
      "Who should be more responsible for protecting the environment, governments or individuals? Why?"]),
]


def toefl_script(rng: random.Random) -> ExamScript:
    s = ExamScript("toefl", EXAMS["toefl"]["label"])
    add = s.steps.append
    add(Step("lr_intro", "Listen and Repeat",
             say="Listen and repeat. You will hear seven sentences. Repeat each sentence exactly as you hear it."))
    for k, sent in enumerate(rng.choice(TOEFL_REPEAT)):
        limit = 8 + 2 * (k >= 3) + 2 * (k >= 5)
        add(Step(f"lr_{k + 1}", "Listen and Repeat", say=sent, limit_s=limit, reference=sent, question=sent))
    intro, qs = rng.choice(TOEFL_INTERVIEW)
    add(Step("iv_intro", "Take an Interview",
             say=f"Now, take an interview. {intro} I'll ask you some questions. "
                 "You will have forty-five seconds to answer each question."))
    for k, q in enumerate(qs):
        add(Step(f"iv_{k + 1}", "Take an Interview", say=q, limit_s=45, question=q))
    add(Step("end", "", say="Thank you. This is the end of the speaking section."))
    return s


# ---------------------------------------------------------------------------------------------- TOEIC

TOEIC_READ = [
    "Thank you for calling Green Valley Dental Clinic. Our office is open from nine a.m. to six p.m., "
    "Monday through Friday. If you would like to make, change, or cancel an appointment, please press one. "
    "For all other questions, please stay on the line.",
    "Welcome to this week's edition of Business Today. In tonight's program, we will look at how small "
    "companies are using social media, online advertising, and customer reviews to grow. "
    "Later, we'll talk to the owner of a successful local bakery.",
    "Attention, shoppers. Our store will be closing in fifteen minutes. Please bring your final purchases "
    "to the registers at the front of the store. Don't forget that our weekend sale on furniture, "
    "kitchenware, and lighting starts tomorrow morning.",
    "Good morning, everyone, and welcome to the annual sales conference. Before we begin, please make sure "
    "your phones are switched off. Lunch will be served in the main hall at noon, and the afternoon "
    "sessions will start at one thirty.",
]

TOEIC_QUESTIONS = [
    ("Imagine that a marketing firm is doing research in your country. You have agreed to participate in a "
     "telephone interview about coffee shops.",
     ["How often do you go to a coffee shop, and who do you usually go with?",
      "What do you usually order at a coffee shop?",
      "If a new coffee shop opened near your home, what would make you want to visit it? Why?"]),
    ("Imagine that a friend is moving to your city. You are talking on the telephone about public "
     "transportation.",
     ["What kind of public transportation do you use most often?",
      "How long does it take you to get to work or school?",
      "Would you recommend that your friend buy a car in your city? Why or why not?"]),
]

TOEIC_INFO = [
    ("Westside Business Seminar\nSaturday, June 14 · Hilton Conference Center, Room B\n\n"
     "9:00 – 10:00   Opening talk: Starting a small business (Maria Lopez)\n"
     "10:15 – 11:30  Workshop: Online marketing basics\n"
     "11:30 – 12:30  Lunch (included)\n"
     "12:30 – 2:00   Panel: Getting a business loan — CANCELLED\n"
     "2:15 – 3:30    Workshop: Managing your finances (David Kim)\n\n"
     "Registration: $40 (members $25)",
     "Hi, I'm interested in the business seminar, but I don't have the schedule in front of me. "
     "Can you help me with a few questions?",
     ["Where is the seminar going to be held, and what time does it start?",
      "I heard there is a panel about business loans in the afternoon. Is that right?",
      "I'm especially interested in the workshops. Could you tell me about all the workshops on the schedule?"]),
    ("Job Interview Schedule — Brighton Hotel, Human Resources\nTuesday, March 3 · Meeting Room 2\n\n"
     "9:30 am    Sarah Chen — Front desk manager (5 years' experience)\n"
     "10:30 am   Tom Baker — Chef (interview moved to Thursday)\n"
     "11:30 am   Lena Park — Front desk assistant (2 years' experience)\n"
     "2:00 pm    James Wilson — Event coordinator (3 years' experience)\n"
     "3:00 pm    Amy Lee — Event coordinator (new graduate)",
     "Hi, this is Robert. I'm doing the interviews tomorrow, but I left the schedule at the office. "
     "I have a few questions.",
     ["Where will the interviews take place, and what time is the first one?",
      "I'll meet the chef candidate at ten thirty, right?",
      "Can you tell me about the people applying for the event coordinator position?"]),
]

TOEIC_OPINION = [
    "Do you agree or disagree with the following statement? It is better to work for a large company than "
    "for a small company. Give specific reasons and examples to support your opinion.",
    "Some people prefer to work from home, while others prefer to work in an office. Which do you prefer, "
    "and why? Give specific reasons and examples to support your opinion.",
    "What is the most important quality for a manager to have? Choose one of the following and explain why: "
    "good communication skills, experience in the field, or the ability to make quick decisions.",
]


def toeic_script(rng: random.Random) -> ExamScript:
    s = ExamScript("toeic", EXAMS["toeic"]["label"])
    add = s.steps.append
    for k, text in enumerate(rng.sample(TOEIC_READ, 2)):
        say = ("Questions one and two. In this part of the test, you will read aloud the text on the screen. "
               "You will have forty-five seconds to prepare, and then forty-five seconds to read the text aloud."
               if k == 0 else "Question two.")
        add(Step(f"q{k + 1}", "Read a text aloud", say=say, show=text, show_title=f"Question {k + 1}",
                 prep_s=45, limit_s=45, reference=text, question="Read the text aloud."))
    intro, qs = rng.choice(TOEIC_QUESTIONS)
    add(Step("q5_intro", "Respond to questions",
             say="Questions five to seven. In this part of the test, you will answer three questions. "
                 "You will have three seconds to prepare after you hear each question. You will have fifteen "
                 "seconds to respond to questions five and six, and thirty seconds to respond to question seven. "
                 + intro))
    for k, q in enumerate(qs):
        add(Step(f"q{k + 5}", "Respond to questions", say=q, show=intro, show_title=f"Question {k + 5}",
                 prep_s=3, limit_s=15 if k < 2 else 30, question=q))
    info, caller, iq = rng.choice(TOEIC_INFO)
    add(Step("q8_intro", "Respond using information",
             say="Questions eight to ten. In this part of the test, you will answer three questions based on the "
                 "information provided. You will have forty-five seconds to read the information before the "
                 "questions begin.", show=info, show_title="Information"))
    add(Step("q8_read", "Respond using information", show=info, show_title="Information", prep_s=45))
    for k, q in enumerate(iq):
        say = f"{caller} {q}" if k == 0 else q
        add(Step(f"q{k + 8}", "Respond using information", say=say, show=info, show_title=f"Question {k + 8}",
                 prep_s=3, limit_s=15 if k < 2 else 30, question=q))
    op = rng.choice(TOEIC_OPINION)
    add(Step("q11", "Express an opinion",
             say="Question eleven. In this part of the test, you will give your opinion about a specific topic. "
                 "You will have forty-five seconds to prepare and sixty seconds to speak. " + op,
             show=op, show_title="Question 11", prep_s=45, limit_s=60, question=op))
    add(Step("end", "", say="This is the end of the speaking test."))
    return s


def build_script(exam: str, seed: int | None = None) -> ExamScript:
    rng = random.Random(seed)
    return {"ielts": ielts_script, "toefl": toefl_script, "toeic": toeic_script}[exam](rng)


# ---------------------------------------------------------------------------------------------- engine

class ExamEngine:
    """Runs an ExamScript: examiner speech, prep countdown, timed recording of each answer.

    The learner cannot interrupt the examiner (like the real test). An answer ends at its time limit, or
    when the learner has stopped talking for a while (shorter for interview-style questions).
    """

    TURN_END_SILENCE_S = 2.5  # interview questions (IELTS Part 1/3): end of answer
    TIMED_END_SILENCE_S = 6.0  # timed tasks: the learner has clearly finished
    NO_ANSWER_S = 12.0  # interview questions: nothing said at all

    def __init__(self, cfg: Config, script: ExamScript, *, vad: Any, asr: Any, tts: Any, playback: Playback,
                 log: EventLog, transcript: Transcript, asr_executor: Executor | None = None,
                 tts_executor: Executor | None = None):
        self.cfg, self.script = cfg, script
        self.vad, self.asr, self.tts = vad, asr, tts
        self.playback, self.log, self.transcript = playback, log, transcript
        self.asr_executor, self.tts_executor = asr_executor, tts_executor
        self.rate = cfg.audio.mic_rate
        self.tracker = VADTracker(cfg.vad, cfg.audio.frame_samples * 1000 / cfg.audio.mic_rate)
        self.mic_t = 0.0
        self._loop = asyncio.get_running_loop()
        self._tick = asyncio.Event()
        self._drained = asyncio.Event()
        self._ids = iter(range(1, 1 << 30))
        self._rec: list[np.ndarray] | None = None
        self._rec_start = 0.0
        self._first_speech: float | None = None
        self._last_speech: float | None = None
        self._speaking_now: tuple[float, str] | None = None
        playback.listener = lambda kind, cid: self._loop.call_soon_threadsafe(self._on_playback, kind, cid)

    def _on_playback(self, kind: str, cid: int) -> None:
        if kind == "chunk_start":
            self.log.emit("ai_chunk_playing", chunk=cid)
        elif kind == "drained":
            self._drained.set()

    async def run(self, frames: asyncio.Queue, frame_listener=None) -> None:
        reader = self._loop.create_task(self._read(frames, frame_listener))
        try:
            await self._drive()
        finally:
            reader.cancel()

    async def _read(self, frames: asyncio.Queue, frame_listener) -> None:
        while True:
            idx, frame = await frames.get()
            if frame_listener is not None:
                frame_listener(frame)
            self.mic_t = (idx + len(frame)) / self.rate
            self.tracker.update(self.vad.prob(frame))
            if self._rec is not None:
                self._rec.append(frame)
                if self.tracker.speaking:
                    if self._first_speech is None:
                        self._first_speech = self.mic_t - len(frame) / self.rate
                    self._last_speech = self.mic_t
            self._tick.set()

    async def _until(self, cond) -> None:
        while not cond():
            self._tick.clear()
            await self._tick.wait()

    async def _drive(self) -> None:
        steps = list(self.script.steps)
        answers = [s for s in steps if s.limit_s]
        self.log.emit("exam_start", exam=self.script.exam, label=self.script.label, questions=len(answers))
        n = 0
        for step in steps:
            if step.limit_s:
                n += 1
            self.log.emit("exam_step", id=step.id, part=step.part, show=step.show, show_title=step.show_title,
                          number=n if step.limit_s else None, total=len(answers))
            if step.say:
                await self._say(step.say)
            if step.prep_s:
                self.log.emit("exam_prep", id=step.id, seconds=step.prep_s)
                start = self.mic_t
                await self._until(lambda: self.mic_t - start >= step.prep_s)
            if step.limit_s:
                await self._answer(step)
        self.log.emit("exam_done")

    async def _say(self, text: str) -> None:
        chunker = SentenceChunker()
        sentences = [*chunker.feed(text), *chunker.flush()]
        t_start = self.log.now()
        spoken = []
        self._drained.clear()
        for sentence in sentences:
            sentence = clean_for_tts(sentence)
            if not sentence:
                continue
            audio = await self._loop.run_in_executor(self.tts_executor, self.tts.synth, sentence)
            if len(audio) == 0:
                continue
            self._drained.clear()
            cid = next(self._ids)
            self.playback.enqueue(cid, audio)
            self.log.emit("ai_chunk", chunk=cid, text=sentence)
            spoken.append(sentence)
        if spoken:
            self.log.emit("state", state="ai_speaking")
            await self._drained.wait()
            self.transcript.add_ai(" ".join(spoken), t_start, self.log.now())
        self.log.emit("ai_speech_end", kind="exam", audio_t=round(self.mic_t, 3))

    async def _answer(self, step: Step) -> None:
        self._rec, self._rec_start = [], self.mic_t
        self._first_speech = self._last_speech = None
        start, t_wall = self.mic_t, self.log.now()
        self.log.emit("exam_answer", id=step.id, seconds=step.limit_s)
        self.log.emit("state", state="listening")
        end_silence = self.TIMED_END_SILENCE_S if step.timed else self.TURN_END_SILENCE_S

        def done() -> bool:
            if self.mic_t - start >= step.limit_s:
                return True
            if self._last_speech is None:
                return not step.timed and self.mic_t - start >= self.NO_ANSWER_S
            return not self.tracker.speaking and self.mic_t - self._last_speech >= end_silence

        await self._until(done)
        frames, self._rec = self._rec, None
        timed_out = self.mic_t - start >= step.limit_s
        self.log.emit("exam_answer_end", id=step.id, timed_out=timed_out,
                      spoken_s=round((self._last_speech or start) - (self._first_speech or start), 2))
        if self._first_speech is None or not frames:
            self.log.emit("exam_no_answer", id=step.id)
            return
        audio = np.concatenate(frames)
        a = max(0.0, self._first_speech - self._rec_start - 0.2)
        b = min(len(audio) / self.rate, (self._last_speech or self.mic_t) - self._rec_start + 0.3)
        try:
            text = await self._loop.run_in_executor(self.asr_executor, self.asr.text,
                                                    audio[int(a * self.rate): int(b * self.rate)])
        except Exception as e:  # noqa: BLE001
            self.log.emit("error", where="asr", message=repr(e))
            text = ""
        text = text.strip() or "(inaudible)"
        self.log.emit("user_turn_end", text=text, wait_ms=0)
        self.transcript.add_user(text, self._rec_start + a, self._rec_start + b, t_wall, qid=step.id)

    def finish(self) -> None:
        pass

    async def aclose(self) -> None:
        pass
