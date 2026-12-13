"""VB-MAPP Reading Level 3A (uppercase) and Level 3B (lowercase) letter discrimination benchmark."""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import StrEnum

from entailment_lab.reading.items import (
    READING_LETTERS,
    LetterItem,
    build_reading_word_prediction_corpus,
)
from entailment_lab.vpmts.benchmark import format_choice_array


class ReadingRung(StrEnum):
    """VB-MAPP Level 3 Reading letter-discrimination rungs."""

    LEVEL_3A = "level_3a"
    LEVEL_3B = "level_3b"


@dataclass(frozen=True)
class ReadingRungSpec:
    """Exact difficulty specification for one Reading rung."""

    rung: ReadingRung
    label: str
    target_letters: int
    array_size: int
    letter_case: str  # "uppercase" or "lowercase"


READING_RUNG_SPECS: tuple[ReadingRungSpec, ...] = (
    ReadingRungSpec(
        rung=ReadingRung.LEVEL_3A,
        label="Level 3A (10 uppercase letters, array of 5)",
        target_letters=10,
        array_size=5,
        letter_case="uppercase",
    ),
    ReadingRungSpec(
        rung=ReadingRung.LEVEL_3B,
        label="Level 3B (10 lowercase letters, array of 5)",
        target_letters=10,
        array_size=5,
        letter_case="lowercase",
    ),
)

_SPEC_BY_RUNG: dict[ReadingRung, ReadingRungSpec] = {spec.rung: spec for spec in READING_RUNG_SPECS}


@dataclass(frozen=True)
class ReadingEpisode:
    """One model-agnostic VB-MAPP Reading letter-discrimination (LD) trial."""

    rung: ReadingRung
    item_id: str
    letter_case: str  # "uppercase" or "lowercase"
    spoken_name: str
    choices: tuple[str, ...]
    target_index: int
    target_letter: str
    messy: bool
    prompt: str


@dataclass(frozen=True)
class ReadingSuite:
    """Complete VB-MAPP Reading Level 3A/3B benchmark bundle."""

    seed: int
    trials_per_letter: int
    word_prediction_corpus: tuple[str, ...]
    teach_letters: tuple[LetterItem, ...]
    teach_episodes: tuple[ReadingEpisode, ...]
    eval_rungs: dict[ReadingRung, tuple[ReadingEpisode, ...]]


def _build_episode(
    spec: ReadingRungSpec,
    item: LetterItem,
    all_letters: tuple[LetterItem, ...],
    messy: bool,
    rng: random.Random,
) -> ReadingEpisode:
    if spec.letter_case == "uppercase":
        target = item.uppercase
        pool = [other.uppercase for other in all_letters if other.item_id != item.item_id]
        cue = f"Find the uppercase letter {item.spoken_name}."
    else:
        target = item.lowercase
        pool = [other.lowercase for other in all_letters if other.item_id != item.item_id]
        cue = f"Find the lowercase letter {item.spoken_name}."

    rng.shuffle(pool)
    distractors = pool[: spec.array_size - 1]
    tagged: list[tuple[str, bool]] = [(target, True), *((ch, False) for ch in distractors)]
    rng.shuffle(tagged)

    choices = tuple(ch for ch, _ in tagged)
    target_index = next(i for i, (_, is_target) in enumerate(tagged) if is_target)
    formatted_array = format_choice_array(choices, messy=messy, rng=rng)
    prompt = f"TASK: READING LETTER LD\nCUE: {cue}\nARRAY:\n{formatted_array}\nANSWER:"

    return ReadingEpisode(
        rung=spec.rung,
        item_id=item.item_id,
        letter_case=spec.letter_case,
        spoken_name=item.spoken_name,
        choices=choices,
        target_index=target_index,
        target_letter=target,
        messy=messy,
        prompt=prompt,
    )


def assert_reading_disjoint(suite: ReadingSuite) -> None:
    """Verify strict zero-leakage: brief teaching letters never overlap Reading eval rungs."""
    teach_ids = {item.item_id for item in suite.teach_letters}
    teach_ep_ids = {ep.item_id for ep in suite.teach_episodes}

    for rung, episodes in suite.eval_rungs.items():
        eval_ids = {ep.item_id for ep in episodes}
        overlap = teach_ids & eval_ids
        if overlap:
            raise AssertionError(f"Reading teaching letters leaked into {rung.value} eval: {sorted(overlap)}")
        ep_overlap = teach_ep_ids & eval_ids
        if ep_overlap:
            raise AssertionError(f"Reading teaching episodes leaked into {rung.value} eval: {sorted(ep_overlap)}")


def build_reading_suite(
    seed: int = 42,
    trials_per_letter: int = 5,
    brief_teach_count: int = 6,
    messy: bool = False,
    letters: tuple[LetterItem, ...] = READING_LETTERS,
) -> ReadingSuite:
    """Build deterministic Reading Level 3A (uppercase) and Level 3B (lowercase) benchmark suite."""
    if trials_per_letter < 1:
        raise ValueError("trials_per_letter must be >= 1")
    if brief_teach_count < 1 or len(letters) - brief_teach_count < 10:
        raise ValueError("Need at least 10 held-out letters for Reading evaluation.")

    rng = random.Random(seed)
    pool = list(letters)
    rng.shuffle(pool)
    teach_letters = tuple(pool[:brief_teach_count])
    held_out = tuple(pool[brief_teach_count:])

    teach_episodes: list[ReadingEpisode] = []
    for item in teach_letters:
        for spec in READING_RUNG_SPECS:
            teach_episodes.append(_build_episode(spec, item, letters, messy=False, rng=rng))

    eval_rungs: dict[ReadingRung, tuple[ReadingEpisode, ...]] = {}
    for spec in READING_RUNG_SPECS:
        candidates = list(held_out)
        rng.shuffle(candidates)
        selected = candidates[: spec.target_letters]
        episodes: list[ReadingEpisode] = []
        for item in selected:
            for _ in range(trials_per_letter):
                episodes.append(_build_episode(spec, item, letters, messy=messy, rng=rng))
        eval_rungs[spec.rung] = tuple(episodes)

    suite = ReadingSuite(
        seed=seed,
        trials_per_letter=trials_per_letter,
        word_prediction_corpus=build_reading_word_prediction_corpus(letters),
        teach_letters=teach_letters,
        teach_episodes=tuple(teach_episodes),
        eval_rungs=eval_rungs,
    )
    assert_reading_disjoint(suite)
    return suite
