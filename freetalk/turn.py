"""Turn-taking decisions: when the learner has finished, and whether short speech over the AI is a backchannel."""

from __future__ import annotations

import re

from .config import TurnConfig

# A last word from this set means the sentence is very likely unfinished ("I think that...").
INCOMPLETE_END_WORDS = frozenset(
    """
    and but or so because cause since though although while if when whether then than
    the a an this that these those my your his her its our their some any every each no
    to of in on at for with from about into onto by as like around after before during
    is are was were am be been being have has had do does did can could would should will
    shall may might must not very really just more most much many too quite
    i you he she we they it there which who whom whose what where how why
    um uh er erm ah uhm hmm umm
    """.split()
)

FILLERS = frozenset({"um", "uh", "er", "erm", "ah", "uhm", "hmm", "mm", "umm", "uhh", "eh"})

BACKCHANNEL_PHRASES = frozenset(
    {
        "yeah", "yes", "yep", "yup", "uh-huh", "uh huh", "mm-hmm", "mhm", "mm hmm", "mm", "hmm",
        "okay", "ok", "right", "sure", "i see", "oh", "ah", "wow", "cool", "nice", "got it",
        "true", "exactly", "oh really", "really", "oh nice", "oh wow", "oh okay", "oh yeah",
        "yeah yeah", "okay okay", "uh", "um", "aha", "i know", "totally", "of course", "great",
    }
)
BACKCHANNEL_TOKENS = frozenset(w for p in BACKCHANNEL_PHRASES for w in p.split())

INTERRUPT_CUES = (
    "wait", "sorry", "excuse me", "hold on", "hang on", "no", "but", "actually", "what",
    "pardon", "huh", "can you", "could you", "sorry what",
)

_PUNCT = re.compile(r"[^\w'\- ]+")


def normalize(text: str) -> str:
    text = _PUNCT.sub(" ", text.lower())
    return " ".join(text.split())


def last_word(text: str) -> str:
    words = normalize(text).split()
    return words[-1] if words else ""


def required_silence_ms(text: str, cfg: TurnConfig, patience: float = 1.0) -> int:
    """How long the learner must stay silent before we treat the turn as finished.

    Learners pause mid-sentence to search for words, so an unfinished sentence gets a
    much longer grace period than a finished one.
    """
    t = text.strip()
    if not t:
        ms = cfg.default_silence_ms
    elif t.endswith(("...", "…", "-", "—", ",")) or last_word(t) in INCOMPLETE_END_WORDS:
        ms = cfg.incomplete_silence_ms
    elif t[-1] in ".!?":
        ms = cfg.complete_silence_ms
    else:
        ms = cfg.default_silence_ms
    return int(ms * patience)


def classify_short_speech(text: str) -> str:
    """Classify brief speech that occurred while the AI was talking.

    Returns "noise" (nothing recognisable), "backchannel" (keep talking) or "interrupt".
    """
    norm = normalize(text)
    if not norm:
        return "noise"
    for cue in INTERRUPT_CUES:
        if norm == cue or norm.startswith(cue + " "):
            return "interrupt"
    if norm in BACKCHANNEL_PHRASES:
        return "backchannel"
    tokens = norm.split()
    if len(tokens) <= 3 and all(t in BACKCHANNEL_TOKENS for t in tokens):
        return "backchannel"
    return "interrupt"
