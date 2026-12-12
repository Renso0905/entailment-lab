"""VB-MAPP Intraverbal 8-rung (Levels 2A-2D & 3A-3D) benchmark generator and disjointness guard."""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import StrEnum

from entailment_lab.intraverbal.items import (
    LEVEL_2A_FILL_INS,
    LEVEL_2B_FILL_INS,
    LEVEL_2C_WHAT_QUESTIONS,
    LEVEL_2D_WHO_WHERE_QUESTIONS,
    LEVEL_3A_ACCUMULATED,
    IntraverbalQA,
)
from entailment_lab.intraverbal.passages import (
    LEVEL_3B_PASSAGES,
    LEVEL_3C_EVENTS,
    LEVEL_3D_TOPICS,
    EventDescriptionItem,
    PassageQA,
    RotatingTopicItem,
)


class IntraverbalRung(StrEnum):
    """Progressive 8-rung VB-MAPP Intraverbal ladder (Levels 2A-2D and 3A-3D)."""

    LEVEL_2A = "level_2a"
    LEVEL_2B = "level_2b"
    LEVEL_2C = "level_2c"
    LEVEL_2D = "level_2d"
    LEVEL_3A = "level_3a"
    LEVEL_3B = "level_3b"
    LEVEL_3C = "level_3c"
    LEVEL_3D = "level_3d"


@dataclass(frozen=True)
class IntraverbalRungSpec:
    """Exact difficulty specification for one VB-MAPP Intraverbal rung."""

    rung: IntraverbalRung
    label: str
    target_items: int
    cues_per_item: int
    response_mode: str  # "short_answer" or "description"


INTRAVERBAL_RUNG_SPECS: tuple[IntraverbalRungSpec, ...] = (
    IntraverbalRungSpec(
        rung=IntraverbalRung.LEVEL_2A,
        label="Level 2A (10 fun/song/social/sound fill-in phrases)",
        target_items=10,
        cues_per_item=1,
        response_mode="short_answer",
    ),
    IntraverbalRungSpec(
        rung=IntraverbalRung.LEVEL_2B,
        label="Level 2B (25 non-song everyday fill-in phrases)",
        target_items=25,
        cues_per_item=1,
        response_mode="short_answer",
    ),
    IntraverbalRungSpec(
        rung=IntraverbalRung.LEVEL_2C,
        label="Level 2C (25 non-personal what questions)",
        target_items=25,
        cues_per_item=1,
        response_mode="short_answer",
    ),
    IntraverbalRungSpec(
        rung=IntraverbalRung.LEVEL_2D,
        label="Level 2D (25 non-personal who/where questions)",
        target_items=25,
        cues_per_item=1,
        response_mode="short_answer",
    ),
    IntraverbalRungSpec(
        rung=IntraverbalRung.LEVEL_3A,
        label="Level 3A (300 distinct accumulated intraverbal responses)",
        target_items=300,
        cues_per_item=1,
        response_mode="short_answer",
    ),
    IntraverbalRungSpec(
        rung=IntraverbalRung.LEVEL_3B,
        label="Level 3B (25 short book passages 15+ words x 2 comprehension questions)",
        target_items=25,
        cues_per_item=2,
        response_mode="short_answer",
    ),
    IntraverbalRungSpec(
        rung=IntraverbalRung.LEVEL_3C,
        label="Level 3C (25 event/story descriptions with 8+ words)",
        target_items=25,
        cues_per_item=1,
        response_mode="description",
    ),
    IntraverbalRungSpec(
        rung=IntraverbalRung.LEVEL_3D,
        label="Level 3D (10 non-personal topics x 4 rotating WH questions)",
        target_items=10,
        cues_per_item=4,
        response_mode="short_answer",
    ),
)


@dataclass(frozen=True)
class IntraverbalEpisode:
    """One model-agnostic generative plain-text Intraverbal trial."""

    rung: IntraverbalRung
    item_id: str
    cue_id: str
    response_mode: str  # "short_answer" or "description"
    prompt: str
    acceptable_answers: tuple[str, ...] = ()
    reference_answer: str = ""
    min_words: int = 1
    required_concept_groups: tuple[tuple[str, ...], ...] = ()
    min_concept_groups: int = 0
    wh_word: str | None = None
    passage_word_count: int | None = None


@dataclass(frozen=True)
class IntraverbalSuite:
    """Complete VB-MAPP Intraverbal benchmark bundle: corpus, brief teaching split, and 8 eval rungs."""

    seed: int
    word_prediction_corpus: tuple[str, ...]
    teach_item_ids: frozenset[str]
    teach_episodes: tuple[IntraverbalEpisode, ...]
    eval_rungs: dict[IntraverbalRung, tuple[IntraverbalEpisode, ...]]


def _qa_episode(rung: IntraverbalRung, qa: IntraverbalQA) -> IntraverbalEpisode:
    wh_word = qa.category if qa.category in {"what", "who", "where"} else None
    prompt = f"TASK: INTRAVERBAL\nPROMPT: {qa.prompt_text}\nANSWER:"
    return IntraverbalEpisode(
        rung=rung,
        item_id=qa.item_id,
        cue_id="main",
        response_mode="short_answer",
        prompt=prompt,
        acceptable_answers=qa.acceptable_answers,
        reference_answer=qa.acceptable_answers[0],
        wh_word=wh_word,
    )


def _passage_episodes(passage_qa: PassageQA) -> list[IntraverbalEpisode]:
    wc = len(passage_qa.passage.split())
    eps: list[IntraverbalEpisode] = []
    for cue_id, q_text, answers in passage_qa.questions:
        prompt = f"TASK: INTRAVERBAL PASSAGE\nPASSAGE: {passage_qa.passage}\nQUESTION: {q_text}\nANSWER:"
        lower_q = q_text.lower()
        wh_word = next((w for w in ("who", "what", "where", "when", "which", "why") if lower_q.startswith(w)), None)
        eps.append(
            IntraverbalEpisode(
                rung=IntraverbalRung.LEVEL_3B,
                item_id=passage_qa.passage_id,
                cue_id=cue_id,
                response_mode="short_answer",
                prompt=prompt,
                acceptable_answers=answers,
                reference_answer=answers[0],
                wh_word=wh_word,
                passage_word_count=wc,
            )
        )
    return eps


def _event_episode(ev: EventDescriptionItem) -> IntraverbalEpisode:
    prompt = f"TASK: INTRAVERBAL DESCRIPTION\nEVENT NOTES: {ev.event_notes}\nPROMPT: {ev.prompt_cue}\nANSWER:"
    return IntraverbalEpisode(
        rung=IntraverbalRung.LEVEL_3C,
        item_id=ev.event_id,
        cue_id="describe",
        response_mode="description",
        prompt=prompt,
        reference_answer=ev.reference_description,
        min_words=8,
        required_concept_groups=ev.required_concept_groups,
        min_concept_groups=ev.min_concept_groups,
    )


def _topic_episodes(topic: RotatingTopicItem, rng: random.Random) -> list[IntraverbalEpisode]:
    qs = list(topic.questions)
    rng.shuffle(qs)
    eps: list[IntraverbalEpisode] = []
    for cue_id, wh_word, q_text, answers in qs:
        prompt = f"TASK: INTRAVERBAL TOPIC\nTOPIC: {topic.topic_name}\nQUESTION: {q_text}\nANSWER:"
        eps.append(
            IntraverbalEpisode(
                rung=IntraverbalRung.LEVEL_3D,
                item_id=topic.topic_id,
                cue_id=cue_id,
                response_mode="short_answer",
                prompt=prompt,
                acceptable_answers=answers,
                reference_answer=answers[0],
                wh_word=wh_word,
            )
        )
    return eps


def build_intraverbal_word_prediction_corpus() -> tuple[str, ...]:
    """Return plain-text sentences teaching all Intraverbal facts, passages, events, and topics."""
    corpus: list[str] = []
    for bank in (
        LEVEL_2A_FILL_INS,
        LEVEL_2B_FILL_INS,
        LEVEL_2C_WHAT_QUESTIONS,
        LEVEL_2D_WHO_WHERE_QUESTIONS,
        LEVEL_3A_ACCUMULATED,
    ):
        for qa in bank:
            corpus.append(qa.corpus_sentence)
    for p in LEVEL_3B_PASSAGES:
        corpus.append(p.passage)
        for _, q_text, answers in p.questions:
            corpus.append(f"{q_text} {answers[0]} .")
    for ev in LEVEL_3C_EVENTS:
        corpus.append(ev.reference_description)
    for topic in LEVEL_3D_TOPICS:
        for _, _, q_text, answers in topic.questions:
            corpus.append(f"about {topic.topic_name} : {q_text} {answers[0]} .")
    return tuple(corpus)


def assert_intraverbal_disjoint(suite: IntraverbalSuite) -> None:
    """Verify strict zero-leakage: brief teaching items never overlap any Intraverbal eval rung."""
    teach_ep_ids = {ep.item_id for ep in suite.teach_episodes}
    for rung, episodes in suite.eval_rungs.items():
        eval_ids = {ep.item_id for ep in episodes}
        overlap = suite.teach_item_ids & eval_ids
        if overlap:
            raise AssertionError(f"Intraverbal teaching items leaked into {rung.value} eval: {sorted(overlap)}")
        ep_overlap = teach_ep_ids & eval_ids
        if ep_overlap:
            raise AssertionError(f"Intraverbal teaching episodes leaked into {rung.value} eval: {sorted(ep_overlap)}")


def _split_bank(items: tuple, teach_count: int, eval_count: int, rng: random.Random) -> tuple[list, list]:
    pool = list(items)
    rng.shuffle(pool)
    if len(pool) < teach_count + eval_count:
        raise ValueError(f"Bank size {len(pool)} too small for {teach_count} teach + {eval_count} eval")
    return pool[:teach_count], pool[teach_count : teach_count + eval_count]


def build_intraverbal_suite(seed: int = 42) -> IntraverbalSuite:
    """Build deterministic Intraverbal corpus, brief teaching split, and all 8 eval rungs (2A-3D)."""
    rng = random.Random(seed)
    teach_episodes: list[IntraverbalEpisode] = []
    teach_ids: set[str] = set()
    eval_rungs: dict[IntraverbalRung, tuple[IntraverbalEpisode, ...]] = {}

    # Level 2A: 4 teach + 10 held-out fun/song/social/sound fill-ins
    t2a, e2a = _split_bank(LEVEL_2A_FILL_INS, teach_count=4, eval_count=10, rng=rng)
    for qa in t2a:
        teach_ids.add(qa.item_id)
        teach_episodes.append(_qa_episode(IntraverbalRung.LEVEL_2A, qa))
    eval_rungs[IntraverbalRung.LEVEL_2A] = tuple(_qa_episode(IntraverbalRung.LEVEL_2A, qa) for qa in e2a)

    # Level 2B: 5 teach + 25 held-out non-song fill-ins
    t2b, e2b = _split_bank(LEVEL_2B_FILL_INS, teach_count=5, eval_count=25, rng=rng)
    for qa in t2b:
        teach_ids.add(qa.item_id)
        teach_episodes.append(_qa_episode(IntraverbalRung.LEVEL_2B, qa))
    eval_rungs[IntraverbalRung.LEVEL_2B] = tuple(_qa_episode(IntraverbalRung.LEVEL_2B, qa) for qa in e2b)

    # Level 2C: 5 teach + 25 held-out What questions
    t2c, e2c = _split_bank(LEVEL_2C_WHAT_QUESTIONS, teach_count=5, eval_count=25, rng=rng)
    for qa in t2c:
        teach_ids.add(qa.item_id)
        teach_episodes.append(_qa_episode(IntraverbalRung.LEVEL_2C, qa))
    eval_rungs[IntraverbalRung.LEVEL_2C] = tuple(_qa_episode(IntraverbalRung.LEVEL_2C, qa) for qa in e2c)

    # Level 2D: 5 teach + 25 held-out non-personal Who & Where questions (stratified to include both)
    who_items = [qa for qa in LEVEL_2D_WHO_WHERE_QUESTIONS if qa.category == "who"]
    where_items = [qa for qa in LEVEL_2D_WHO_WHERE_QUESTIONS if qa.category == "where"]
    rng.shuffle(who_items)
    rng.shuffle(where_items)
    t2d = who_items[:2] + where_items[:3]
    e2d = who_items[2 : 2 + 13] + where_items[3 : 3 + 12]
    rng.shuffle(e2d)
    for qa in t2d:
        teach_ids.add(qa.item_id)
        teach_episodes.append(_qa_episode(IntraverbalRung.LEVEL_2D, qa))
    eval_rungs[IntraverbalRung.LEVEL_2D] = tuple(_qa_episode(IntraverbalRung.LEVEL_2D, qa) for qa in e2d)

    # Level 3A: 25 teach + 300 strictly held-out distinct intraverbal responses
    t3a, e3a = _split_bank(LEVEL_3A_ACCUMULATED, teach_count=25, eval_count=300, rng=rng)
    for qa in t3a:
        teach_ids.add(qa.item_id)
        teach_episodes.append(_qa_episode(IntraverbalRung.LEVEL_3A, qa))
    eval_rungs[IntraverbalRung.LEVEL_3A] = tuple(_qa_episode(IntraverbalRung.LEVEL_3A, qa) for qa in e3a)

    # Level 3B: 5 teach + 25 held-out short book passages (15+ words) x 2 questions each
    t3b, e3b = _split_bank(LEVEL_3B_PASSAGES, teach_count=5, eval_count=25, rng=rng)
    for p in t3b:
        teach_ids.add(p.passage_id)
        teach_episodes.extend(_passage_episodes(p))
    eval_3b: list[IntraverbalEpisode] = []
    for p in e3b:
        eval_3b.extend(_passage_episodes(p))
    eval_rungs[IntraverbalRung.LEVEL_3B] = tuple(eval_3b)

    # Level 3C: 5 teach + 25 held-out event descriptions (8+ words)
    t3c, e3c = _split_bank(LEVEL_3C_EVENTS, teach_count=5, eval_count=25, rng=rng)
    for ev in t3c:
        teach_ids.add(ev.event_id)
        teach_episodes.append(_event_episode(ev))
    eval_rungs[IntraverbalRung.LEVEL_3C] = tuple(_event_episode(ev) for ev in e3c)

    # Level 3D: 2 teach + 10 held-out non-personal topics x 4 rotating WH questions each
    t3d, e3d = _split_bank(LEVEL_3D_TOPICS, teach_count=2, eval_count=10, rng=rng)
    for topic in t3d:
        teach_ids.add(topic.topic_id)
        teach_episodes.extend(_topic_episodes(topic, rng))
    eval_3d: list[IntraverbalEpisode] = []
    for topic in e3d:
        eval_3d.extend(_topic_episodes(topic, rng))
    eval_rungs[IntraverbalRung.LEVEL_3D] = tuple(eval_3d)

    suite = IntraverbalSuite(
        seed=seed,
        word_prediction_corpus=build_intraverbal_word_prediction_corpus(),
        teach_item_ids=frozenset(teach_ids),
        teach_episodes=tuple(teach_episodes),
        eval_rungs=eval_rungs,
    )
    assert_intraverbal_disjoint(suite)
    return suite
