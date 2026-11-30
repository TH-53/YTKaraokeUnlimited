# src/backend/lyrics/asr_verify.py
"""Does a lyrics candidate match what is actually sung?

A short stretch of the vocal stem is transcribed with Whisper and compared with
the candidate text. Whisper is unreliable on singing, so this is a *soft*
signal: only a near-zero overlap (a different song) reduces a candidate's score;
a good overlap never rejects anything and a poor transcript never rejects either.
"""
import re
from typing import List

_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def words_of(text: str) -> List[str]:
    return [w.casefold() for w in _WORD.findall(text or "")]


# Function words occur in every song and would make unrelated lyrics look similar.
_STOP = set("""the a an and or but of to in on at for with from by as is are was were be been am i me my mine you your
yours he him his she her it its we us our they them their this that these those not no so if then than just oh yeah
la na do don't dont can will would could should have has had get got up down out all""".split()) | set(
    "der die das und ich du ist ein eine nicht el la los las de que y en un una por con para es le les des et une je tu il elle est pas".split())


def asr_overlap(transcript: str, lyrics_text: str, min_words: int = 8) -> float | None:
    """Share of the transcript's distinct content words that occur in the lyrics.
    None when the transcript is too short to say anything."""
    heard = words_of(transcript)
    if len(heard) < min_words:
        return None
    lyric_set = set(words_of(lyrics_text))
    if not lyric_set:
        return 0.0
    distinct = set(heard)
    content = {w for w in distinct if w not in _STOP}
    if len(content) >= 4:                                    # enough real words: ignore the function words
        distinct = content
    return len(distinct & lyric_set) / len(distinct)


def asr_factor(overlap: float | None) -> float:
    """Score multiplier. Only clearly different texts are penalised."""
    if overlap is None or overlap >= 0.25:
        return 1.0
    if overlap < 0.08:
        return 0.5
    return 0.8
