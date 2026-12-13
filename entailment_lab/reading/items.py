"""26-letter alphabet bank and plain-text corpus for VB-MAPP Reading Level 3A and 3B."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LetterItem:
    """One alphabet letter with spoken name, uppercase glyph, lowercase glyph, and corpus text."""

    item_id: str
    uppercase: str
    lowercase: str
    spoken_name: str
    sentences: tuple[str, ...]


_RAW_ALPHABET: tuple[tuple[str, str, str], ...] = (
    ("A", "a", "ay"),
    ("B", "b", "bee"),
    ("C", "c", "cee"),
    ("D", "d", "dee"),
    ("E", "e", "ee"),
    ("F", "f", "eff"),
    ("G", "g", "gee"),
    ("H", "h", "aitch"),
    ("I", "i", "eye"),
    ("J", "j", "jay"),
    ("K", "k", "kay"),
    ("L", "l", "ell"),
    ("M", "m", "em"),
    ("N", "n", "en"),
    ("O", "o", "oh"),
    ("P", "p", "pee"),
    ("Q", "q", "cue"),
    ("R", "r", "ar"),
    ("S", "s", "ess"),
    ("T", "t", "tee"),
    ("U", "u", "you"),
    ("V", "v", "vee"),
    ("W", "w", "double-u"),
    ("X", "x", "ex"),
    ("Y", "y", "why"),
    ("Z", "z", "zee"),
)


def _build_letters() -> tuple[LetterItem, ...]:
    items: list[LetterItem] = []
    for upper, lower, spoken in _RAW_ALPHABET:
        sents = (
            f"the spoken letter name {spoken} matches uppercase {upper} and lowercase {lower} .",
            f"the uppercase letter {spoken} is written as {upper} .",
            f"the lowercase letter {spoken} is written as {lower} .",
        )
        items.append(
            LetterItem(
                item_id=f"letter_{lower}",
                uppercase=upper,
                lowercase=lower,
                spoken_name=spoken,
                sentences=sents,
            )
        )
    return tuple(items)


READING_LETTERS: tuple[LetterItem, ...] = _build_letters()


def build_reading_word_prediction_corpus(
    letters: tuple[LetterItem, ...] = READING_LETTERS,
) -> tuple[str, ...]:
    """Return plain-text sentences teaching spoken letter names to uppercase and lowercase glyphs."""
    corpus: list[str] = []
    for item in letters:
        corpus.extend(item.sentences)
    return tuple(corpus)
