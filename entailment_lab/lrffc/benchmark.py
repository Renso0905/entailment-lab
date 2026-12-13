"""VB-MAPP LRFFC 9-rung (Levels 2A-2D & 3A-3F) episode generator, formatters, and disjointness guard."""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import StrEnum

from entailment_lab.lrffc.items import (
    LRFFC_ITEMS,
    FfcType,
    LrffcCue,
    LrffcItem,
    build_lrffc_word_prediction_corpus,
)
from entailment_lab.lrffc.level3 import (
    LRFFC_ACCUMULATED_ITEMS,
    LRFFC_COMPOUND_ITEMS,
    LRFFC_TOPICS,
    AccumulatedLrffcItem,
    CompoundLrffcItem,
    LrffcTopic,
    build_lrffc_level3_corpus,
)


class LrffcRung(StrEnum):
    """Progressive 9-rung VB-MAPP LRFFC ladder (Levels 2A-2D and 3A, 3B, 3C, 3E, 3F)."""

    LEVEL_2A = "level_2a"
    LEVEL_2B = "level_2b"
    LEVEL_2C = "level_2c"
    LEVEL_2D = "level_2d"
    LEVEL_3A = "level_3a"
    LEVEL_3B = "level_3b"
    LEVEL_3C = "level_3c"
    LEVEL_3E = "level_3e"
    LEVEL_3F = "level_3f"


class PresentationStyle(StrEnum):
    """Plain-text presentation style for candidate words in an LRFFC trial."""

    CLEAN = "clean"
    MESSY = "messy"
    PASSAGE = "passage"


class LrffcFormatMode(StrEnum):
    """Suite-wide formatting configuration covering all three Level 2 presentation options."""

    CLEAN_ONLY = "clean_only"
    PROGRESSIVE_ARRAY = "progressive_array"
    PROGRESSIVE_WITH_BOOK = "progressive_with_book"


@dataclass(frozen=True)
class LrffcRungSpec:
    """Exact difficulty specification for one VB-MAPP LRFFC rung."""

    rung: LrffcRung
    label: str
    target_items: int
    array_size: int
    cues_per_item: int
    cue_kind: str


LRFFC_RUNG_SPECS: tuple[LrffcRungSpec, ...] = (
    LrffcRungSpec(
        rung=LrffcRung.LEVEL_2A,
        label="Level 2A (5 food/drink fill-ins, array of 5 with 4 non-food/non-drink)",
        target_items=5,
        array_size=5,
        cues_per_item=1,
        cue_kind="consumable_fill_in",
    ),
    LrffcRungSpec(
        rung=LrffcRung.LEVEL_2B,
        label="Level 2B (25 LRFFC fill-in statements, array of 8)",
        target_items=25,
        array_size=8,
        cues_per_item=1,
        cue_kind="fill_in",
    ),
    LrffcRungSpec(
        rung=LrffcRung.LEVEL_2C,
        label="Level 2C (25 verb-noun what/which/who questions, array of 10 or book passage)",
        target_items=25,
        array_size=10,
        cues_per_item=1,
        cue_kind="wh_question",
    ),
    LrffcRungSpec(
        rung=LrffcRung.LEVEL_2D,
        label="Level 2D (25 items x 3 independent Function/Feature/Class statements, array of 10)",
        target_items=25,
        array_size=10,
        cues_per_item=3,
        cue_kind="three_statements",
    ),
    LrffcRungSpec(
        rung=LrffcRung.LEVEL_3A,
        label="Level 3A (25 WH-questions, array of 10 with 3 similar distractors)",
        target_items=25,
        array_size=10,
        cues_per_item=1,
        cue_kind="wh_with_similar",
    ),
    LrffcRungSpec(
        rung=LrffcRung.LEVEL_3B,
        label="Level 3B (25 2-component LRFFC tasks from book passage, array of 10)",
        target_items=25,
        array_size=10,
        cues_per_item=1,
        cue_kind="two_component_book",
    ),
    LrffcRungSpec(
        rung=LrffcRung.LEVEL_3C,
        label="Level 3C (25 3-component WH-questions from book passage, array of 10)",
        target_items=25,
        array_size=10,
        cues_per_item=1,
        cue_kind="three_component_book",
    ),
    LrffcRungSpec(
        rung=LrffcRung.LEVEL_3E,
        label="Level 3E (25 topics x 4 rotating LRFFC questions from book passage, array of 10)",
        target_items=25,
        array_size=10,
        cues_per_item=4,
        cue_kind="rotating_topic_book",
    ),
    LrffcRungSpec(
        rung=LrffcRung.LEVEL_3F,
        label="Level 3F (1000 distinct accumulated LRFFC responses, array of 10)",
        target_items=1000,
        array_size=10,
        cues_per_item=1,
        cue_kind="accumulated_1000",
    ),
)

_SPEC_BY_RUNG: dict[LrffcRung, LrffcRungSpec] = {spec.rung: spec for spec in LRFFC_RUNG_SPECS}
_MESSY_SEPARATORS: tuple[str, ...] = ("   |  ", "  // ", "   ·   ", " ;  ", "   --  ", "\n    ", "\n ")
_DOMAIN_BROAD_TAGS: frozenset[str] = frozenset(
    {
        "food",
        "drink",
        "consumable",
        "liquid",
        "animal",
        "person",
        "helper",
        "vehicle",
        "tool",
        "clothing",
        "wearable",
        "furniture",
        "household",
    }
)

_BOOK_OPENERS: tuple[str, ...] = (
    "On the open page you spot {group}.",
    "Across the story page appear {group}.",
    "In the picture book scene are {group}.",
)
_BOOK_MIDDLES: tuple[str, ...] = (
    "Further down the page sit {group}.",
    "Beside them on the page rest {group}.",
    "Next across the scene appear {group}.",
)
_BOOK_CLOSERS: tuple[str, ...] = (
    "Near the bottom of the page wait {group}.",
    "At the corner of the scene lie {group}.",
    "Along the edge of the page are {group}.",
)


@dataclass(frozen=True)
class LrffcEpisode:
    """One model-agnostic VB-MAPP LRFFC choice trial."""

    rung: LrffcRung
    item_id: str
    cue_id: str
    cue_text: str
    ffc_type: FfcType
    wh_word: str | None
    conflict_tags: frozenset[str]
    choices: tuple[str, ...]
    target_index: int
    target_word: str
    presentation: PresentationStyle
    prompt: str
    similar_indices: tuple[int, ...] = ()
    partial_match_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class LrffcSuite:
    """Complete LRFFC benchmark bundle: corpus, brief teaching split, and all 9 eval rungs."""

    seed: int
    trials_per_item: int
    format_mode: LrffcFormatMode
    word_prediction_corpus: tuple[str, ...]
    teach_items: tuple[LrffcItem, ...]
    teach_compound_items: tuple[CompoundLrffcItem, ...]
    teach_topics: tuple[LrffcTopic, ...]
    teach_accumulated_items: tuple[AccumulatedLrffcItem, ...]
    teach_episodes: tuple[LrffcEpisode, ...]
    eval_rungs: dict[LrffcRung, tuple[LrffcEpisode, ...]]


def _join_prose_list(words: tuple[str, ...]) -> str:
    if len(words) == 1:
        return words[0]
    if len(words) == 2:
        return f"{words[0]} and {words[1]}"
    return ", ".join(words[:-1]) + f", and {words[-1]}"


def format_book_passage(choices: tuple[str, ...], rng: random.Random) -> str:
    """Embed shuffled choices into a neutral 2-3 sentence plain-text 'book' page without semantic leakage."""
    n = len(choices)
    if n <= 3:
        return rng.choice(_BOOK_OPENERS).format(group=_join_prose_list(choices))
    if n <= 6:
        split = (n + 1) // 2
        s1 = rng.choice(_BOOK_OPENERS).format(group=_join_prose_list(choices[:split]))
        s2 = rng.choice(_BOOK_CLOSERS).format(group=_join_prose_list(choices[split:]))
        return f"{s1}\n{s2}"

    c1 = (n + 2) // 3
    c2 = (n - c1 + 1) // 2
    s1 = rng.choice(_BOOK_OPENERS).format(group=_join_prose_list(choices[:c1]))
    s2 = rng.choice(_BOOK_MIDDLES).format(group=_join_prose_list(choices[c1 : c1 + c2]))
    s3 = rng.choice(_BOOK_CLOSERS).format(group=_join_prose_list(choices[c1 + c2 :]))
    return f"{s1}\n{s2}\n{s3}"


def format_lrffc_choices(choices: tuple[str, ...], style: PresentationStyle, rng: random.Random) -> str:
    """Format shuffled candidate words as a clean list, messy scattered text, or neutral book passage."""
    if style == PresentationStyle.CLEAN:
        return "\n".join(f"{idx + 1}. {word}" for idx, word in enumerate(choices))

    if style == PresentationStyle.PASSAGE:
        return format_book_passage(choices, rng)

    parts: list[str] = []
    lead_pad = " " * rng.randint(0, 5)
    parts.append(f"{lead_pad}{choices[0]}")
    for word in choices[1:]:
        sep = rng.choice(_MESSY_SEPARATORS)
        extra_pad = " " * rng.randint(0, 3)
        parts.append(f"{sep}{extra_pad}{word}")
    return "".join(parts)


def _format_prompt(cue_text: str, formatted_body: str, style: PresentationStyle) -> str:
    section = "PASSAGE" if style == PresentationStyle.PASSAGE else "ARRAY"
    return f"TASK: LRFFC\nCUE: {cue_text}\n{section}:\n{formatted_body}\nANSWER:"


def _resolve_presentation(
    rung: LrffcRung,
    format_mode: LrffcFormatMode,
    trial_counter: int,
) -> PresentationStyle:
    # Levels 3B, 3C, and 3E explicitly test book-passage selection per VB-MAPP Level 3.
    if rung in (LrffcRung.LEVEL_3B, LrffcRung.LEVEL_3C, LrffcRung.LEVEL_3E):
        return PresentationStyle.PASSAGE

    if format_mode == LrffcFormatMode.CLEAN_ONLY:
        return PresentationStyle.CLEAN

    if rung in (LrffcRung.LEVEL_2A, LrffcRung.LEVEL_2B):
        return PresentationStyle.CLEAN

    if format_mode == LrffcFormatMode.PROGRESSIVE_ARRAY:
        return PresentationStyle.MESSY

    if rung == LrffcRung.LEVEL_2C:
        return PresentationStyle.PASSAGE if (trial_counter % 2 == 1) else PresentationStyle.MESSY
    return PresentationStyle.MESSY


def _build_episode(
    *,
    rung: LrffcRung,
    array_size: int,
    item: LrffcItem,
    cue_id: str,
    cue: LrffcCue,
    all_items: tuple[LrffcItem, ...],
    style: PresentationStyle,
    rng: random.Random,
) -> LrffcEpisode:
    distractor_pool = [
        other.word
        for other in all_items
        if other.item_id != item.item_id and other.tags.isdisjoint(cue.conflict_tags)
    ]
    need = array_size - 1
    if len(distractor_pool) < need:
        raise ValueError(
            f"Not enough unambiguous distractors for {rung} / {item.item_id} ({cue_id}): "
            f"need {need}, found {len(distractor_pool)}"
        )

    rng.shuffle(distractor_pool)
    selected_distractors = distractor_pool[:need]
    tagged_choices: list[tuple[str, str]] = [(item.word, "target"), *((w, "unrelated") for w in selected_distractors)]
    rng.shuffle(tagged_choices)

    choices = tuple(w for w, _ in tagged_choices)
    target_index = next(i for i, (_, tag) in enumerate(tagged_choices) if tag == "target")
    formatted_body = format_lrffc_choices(choices, style=style, rng=rng)
    prompt = _format_prompt(cue.text, formatted_body, style=style)

    return LrffcEpisode(
        rung=rung,
        item_id=item.item_id,
        cue_id=cue_id,
        cue_text=cue.text,
        ffc_type=cue.ffc_type,
        wh_word=cue.wh_word,
        conflict_tags=cue.conflict_tags,
        choices=choices,
        target_index=target_index,
        target_word=item.word,
        presentation=style,
        prompt=prompt,
    )


def _build_l3a_episode(
    *,
    item: LrffcItem,
    all_items: tuple[LrffcItem, ...],
    style: PresentationStyle,
    rng: random.Random,
    array_size: int = 10,
    num_similar: int = 3,
) -> LrffcEpisode:
    """Level 3A: WH-question in an array of 10 containing exactly 3 same-domain similar distractors."""
    cue = item.wh_cue
    specific_tags = cue.conflict_tags - _DOMAIN_BROAD_TAGS
    if not specific_tags:
        specific_tags = cue.conflict_tags

    similar_pool = [
        other.word
        for other in all_items
        if other.item_id != item.item_id
        and other.domain == item.domain
        and other.tags.isdisjoint(specific_tags)
    ]
    unrelated_pool = [
        other.word
        for other in all_items
        if other.domain != item.domain and other.tags.isdisjoint(specific_tags)
    ]
    if len(similar_pool) < num_similar:
        raise ValueError(
            f"Level 3A needs {num_similar} similar distractors for {item.item_id}, found {len(similar_pool)}"
        )
    need_unrelated = array_size - 1 - num_similar
    if len(unrelated_pool) < need_unrelated:
        raise ValueError(
            f"Level 3A needs {need_unrelated} unrelated distractors for {item.item_id}, found {len(unrelated_pool)}"
        )

    rng.shuffle(similar_pool)
    rng.shuffle(unrelated_pool)
    tagged: list[tuple[str, str]] = [
        (item.word, "target"),
        *((w, "similar") for w in similar_pool[:num_similar]),
        *((w, "unrelated") for w in unrelated_pool[:need_unrelated]),
    ]
    rng.shuffle(tagged)

    choices = tuple(w for w, _ in tagged)
    target_index = next(i for i, (_, tag) in enumerate(tagged) if tag == "target")
    similar_indices = tuple(i for i, (_, tag) in enumerate(tagged) if tag == "similar")
    formatted_body = format_lrffc_choices(choices, style=style, rng=rng)
    prompt = _format_prompt(cue.text, formatted_body, style=style)

    return LrffcEpisode(
        rung=LrffcRung.LEVEL_3A,
        item_id=item.item_id,
        cue_id="wh_similar",
        cue_text=cue.text,
        ffc_type=cue.ffc_type,
        wh_word=cue.wh_word,
        conflict_tags=specific_tags,
        choices=choices,
        target_index=target_index,
        target_word=item.word,
        presentation=style,
        prompt=prompt,
        similar_indices=similar_indices,
    )


def _build_compound_episode(
    *,
    rung: LrffcRung,
    item: CompoundLrffcItem,
    all_compound_items: tuple[CompoundLrffcItem, ...],
    rng: random.Random,
    array_size: int = 10,
) -> LrffcEpisode:
    """Level 3B (2-component) or Level 3C (3-component) book-passage trial with partial-match lures."""
    if rung == LrffcRung.LEVEL_3B:
        cue_text = item.comp2_cue
        req_tags = item.comp2_required_tags
        cue_id = "comp2"
        wh_word = None
    else:
        cue_text = item.comp3_cue
        req_tags = item.comp3_required_tags
        cue_id = "comp3"
        wh_word = "which"

    # Partial-match lures match 1..k-1 required tags (strictly NOT all required tags!).
    partial_pool = [
        other.word
        for other in all_compound_items
        if other.item_id != item.item_id
        and bool(other.tags & req_tags)
        and not (req_tags <= other.tags)
    ]
    unrelated_pool = [
        other.word
        for other in all_compound_items
        if other.item_id != item.item_id and other.tags.isdisjoint(req_tags)
    ]
    rng.shuffle(partial_pool)
    rng.shuffle(unrelated_pool)

    num_partial = min(3, len(partial_pool))
    need_unrelated = array_size - 1 - num_partial
    if len(unrelated_pool) < need_unrelated:
        extra = partial_pool[num_partial : num_partial + (need_unrelated - len(unrelated_pool))]
        chosen_partial = partial_pool[:num_partial] + extra
        chosen_unrelated = unrelated_pool
    else:
        chosen_partial = partial_pool[:num_partial]
        chosen_unrelated = unrelated_pool[:need_unrelated]

    tagged: list[tuple[str, str]] = [
        (item.word, "target"),
        *((w, "partial") for w in chosen_partial),
        *((w, "unrelated") for w in chosen_unrelated),
    ]
    if len(tagged) != array_size:
        raise ValueError(f"Expected {array_size} choices for {rung} / {item.item_id}, got {len(tagged)}")
    rng.shuffle(tagged)

    choices = tuple(w for w, _ in tagged)
    target_index = next(i for i, (_, tag) in enumerate(tagged) if tag == "target")
    partial_indices = tuple(i for i, (_, tag) in enumerate(tagged) if tag == "partial")
    style = PresentationStyle.PASSAGE
    formatted_body = format_lrffc_choices(choices, style=style, rng=rng)
    prompt = _format_prompt(cue_text, formatted_body, style=style)

    return LrffcEpisode(
        rung=rung,
        item_id=item.item_id,
        cue_id=cue_id,
        cue_text=cue_text,
        ffc_type=FfcType.FEATURE,
        wh_word=wh_word,
        conflict_tags=req_tags,
        choices=choices,
        target_index=target_index,
        target_word=item.word,
        presentation=style,
        prompt=prompt,
        partial_match_indices=partial_indices,
    )


def _build_topic_episode(
    *,
    topic: LrffcTopic,
    q_idx: int,
    all_topics: tuple[LrffcTopic, ...],
    rng: random.Random,
    array_size: int = 10,
) -> LrffcEpisode:
    """Level 3E: one rotating topic question with the 3 sibling topic answers as lures in a book passage."""
    q = topic.questions[q_idx]
    sibling_words = [other_q.target_word for i, other_q in enumerate(topic.questions) if i != q_idx]
    used: set[str] = {q.target_word, *sibling_words}

    other_words = [
        oq.target_word
        for other_topic in all_topics
        if other_topic.topic_id != topic.topic_id
        for oq in other_topic.questions
        if oq.target_word not in used
    ]
    # Deduplicate while keeping randomness
    unique_others = list(dict.fromkeys(other_words))
    rng.shuffle(unique_others)
    need_unrelated = array_size - 1 - len(sibling_words)

    tagged: list[tuple[str, str]] = [
        (q.target_word, "target"),
        *((w, "partial") for w in sibling_words),
        *((w, "unrelated") for w in unique_others[:need_unrelated]),
    ]
    if len(tagged) != array_size:
        raise ValueError(f"Expected {array_size} choices for Level 3E {topic.topic_id}/{q.cue_id}")
    rng.shuffle(tagged)

    choices = tuple(w for w, _ in tagged)
    target_index = next(i for i, (_, tag) in enumerate(tagged) if tag == "target")
    partial_indices = tuple(i for i, (_, tag) in enumerate(tagged) if tag == "partial")
    style = PresentationStyle.PASSAGE
    formatted_body = format_lrffc_choices(choices, style=style, rng=rng)
    prompt = _format_prompt(q.cue_text, formatted_body, style=style)

    return LrffcEpisode(
        rung=LrffcRung.LEVEL_3E,
        item_id=topic.topic_id,
        cue_id=q.cue_id,
        cue_text=q.cue_text,
        ffc_type=q.ffc_type,
        wh_word=q.wh_word,
        conflict_tags=q.conflict_tags,
        choices=choices,
        target_index=target_index,
        target_word=q.target_word,
        presentation=style,
        prompt=prompt,
        partial_match_indices=partial_indices,
    )


def _build_accumulated_episode(
    *,
    acc_item: AccumulatedLrffcItem,
    cue_idx: int,
    all_acc_items: tuple[AccumulatedLrffcItem, ...],
    style: PresentationStyle,
    rng: random.Random,
    array_size: int = 10,
) -> LrffcEpisode:
    """Level 3F: one unique response from the 1,000-response accumulated LRFFC bank."""
    cue_text, ffc_type, conflict_tags = acc_item.cues[cue_idx]
    pool = [
        other.word
        for other in all_acc_items
        if other.item_id != acc_item.item_id and other.tags.isdisjoint(conflict_tags)
    ]
    need = array_size - 1
    if len(pool) < need:
        raise ValueError(f"Not enough distractors for Level 3F {acc_item.item_id} cue {cue_idx}")
    rng.shuffle(pool)

    tagged: list[tuple[str, bool]] = [(acc_item.word, True), *((w, False) for w in pool[:need])]
    rng.shuffle(tagged)
    choices = tuple(w for w, _ in tagged)
    target_index = next(i for i, (_, is_t) in enumerate(tagged) if is_t)
    formatted_body = format_lrffc_choices(choices, style=style, rng=rng)
    prompt = _format_prompt(cue_text, formatted_body, style=style)

    lower_cue = cue_text.lower()
    wh_word = next((w for w in ("what", "which", "who", "where") if lower_cue.startswith(w)), None)
    # Each distinct (item, cue) counts as 1 of the 1,000 distinct LRFFC responses.
    return LrffcEpisode(
        rung=LrffcRung.LEVEL_3F,
        item_id=f"{acc_item.item_id}__c{cue_idx}",
        cue_id=f"c{cue_idx}",
        cue_text=cue_text,
        ffc_type=ffc_type,
        wh_word=wh_word,
        conflict_tags=conflict_tags,
        choices=choices,
        target_index=target_index,
        target_word=acc_item.word,
        presentation=style,
        prompt=prompt,
    )


def _select_stratified(
    candidates: list[LrffcItem],
    target_count: int,
    key_fn,
    min_per_group: int,
    rng: random.Random,
) -> list[LrffcItem]:
    """Deterministically pick `target_count` items while guaranteeing coverage across every group."""
    groups: dict[object, list[LrffcItem]] = {}
    for item in candidates:
        groups.setdefault(key_fn(item), []).append(item)

    selected: list[LrffcItem] = []
    chosen_ids: set[str] = set()
    for group_key in sorted(groups.keys(), key=str):
        pool = list(groups[group_key])
        rng.shuffle(pool)
        take = min(min_per_group, len(pool), target_count - len(selected))
        for item in pool[:take]:
            selected.append(item)
            chosen_ids.add(item.item_id)

    remaining = [item for item in candidates if item.item_id not in chosen_ids]
    rng.shuffle(remaining)
    need = target_count - len(selected)
    selected.extend(remaining[:need])
    rng.shuffle(selected)
    return selected


def assert_lrffc_disjoint(suite: LrffcSuite) -> None:
    """Verify strict zero-leakage: brief teaching items/topics never overlap any LRFFC eval rung."""
    teach_ids: set[str] = (
        {item.item_id for item in suite.teach_items}
        | {item.item_id for item in suite.teach_compound_items}
        | {topic.topic_id for topic in suite.teach_topics}
        | {item.item_id for item in suite.teach_accumulated_items}
    )
    teach_ep_ids = {ep.item_id for ep in suite.teach_episodes}

    for rung, episodes in suite.eval_rungs.items():
        eval_ids = {ep.item_id for ep in episodes}
        # For Level 3F, item_id has format "{base_item_id}__c{idx}"
        eval_base_ids = {ep.item_id.split("__c", maxsplit=1)[0] for ep in episodes}

        overlap = (teach_ids & eval_ids) | (teach_ids & eval_base_ids)
        if overlap:
            raise AssertionError(f"Brief teaching items leaked into LRFFC {rung.value} eval: {sorted(overlap)}")
        ep_overlap = teach_ep_ids & eval_ids
        if ep_overlap:
            raise AssertionError(f"Brief teaching episodes leaked into LRFFC {rung.value} eval: {sorted(ep_overlap)}")


def build_lrffc_suite(
    seed: int = 42,
    trials_per_item: int = 5,
    brief_teach_count: int = 10,
    format_mode: LrffcFormatMode = LrffcFormatMode.PROGRESSIVE_WITH_BOOK,
    items: tuple[LrffcItem, ...] = LRFFC_ITEMS,
    trials_per_3f_cue: int = 1,
) -> LrffcSuite:
    """Build deterministic LRFFC corpus, brief teaching split, and all 9 VB-MAPP eval rungs (2A-3F)."""
    if trials_per_item < 1 or trials_per_3f_cue < 1:
        raise ValueError("trials_per_item and trials_per_3f_cue must be >= 1")
    if brief_teach_count < 1 or len(items) - brief_teach_count < 25:
        raise ValueError("Need at least 25 held-out items for LRFFC evaluation.")

    rng = random.Random(seed)

    # 1. Split base items (Level 2A-2D + 3A) round-robin across domains.
    by_domain: dict[str, list[LrffcItem]] = {}
    for item in items:
        by_domain.setdefault(item.domain, []).append(item)

    teach_list: list[LrffcItem] = []
    held_out_list: list[LrffcItem] = []
    domains = sorted(by_domain.keys())
    per_domain_idx = {d: 0 for d in domains}
    d_cursor = 0
    while len(teach_list) < brief_teach_count:
        dom = domains[d_cursor % len(domains)]
        d_items = by_domain[dom]
        if per_domain_idx[dom] < len(d_items):
            teach_list.append(d_items[per_domain_idx[dom]])
            per_domain_idx[dom] += 1
        d_cursor += 1
    for dom in domains:
        held_out_list.extend(by_domain[dom][per_domain_idx[dom] :])

    teach_items = tuple(teach_list)
    held_out_items = tuple(held_out_list)

    # 2. Split Level 3B/3C compound items (5 teach + 25 held-out).
    comp_pool = list(LRFFC_COMPOUND_ITEMS)
    rng.shuffle(comp_pool)
    teach_compound = tuple(comp_pool[:5])
    held_compound = tuple(comp_pool[5:])

    # 3. Split Level 3E topics (3 teach + 25 held-out).
    topic_pool = list(LRFFC_TOPICS)
    rng.shuffle(topic_pool)
    teach_topics = tuple(topic_pool[:3])
    held_topics = tuple(topic_pool[3:])

    # 4. Split Level 3F accumulated items (10 teach + 102 held-out -> 1,020 unique cues >= 1,000).
    acc_pool = list(LRFFC_ACCUMULATED_ITEMS)
    rng.shuffle(acc_pool)
    teach_acc = tuple(acc_pool[:10])
    held_acc = tuple(acc_pool[10:])

    # Brief teaching episodes across Level 2 & Level 3 formats.
    teach_episodes: list[LrffcEpisode] = []
    for idx, item in enumerate(teach_items):
        if item.consumable_cue is not None:
            teach_episodes.append(
                _build_episode(
                    rung=LrffcRung.LEVEL_2A,
                    array_size=_SPEC_BY_RUNG[LrffcRung.LEVEL_2A].array_size,
                    item=item,
                    cue_id="consumable",
                    cue=item.consumable_cue,
                    all_items=items,
                    style=PresentationStyle.CLEAN,
                    rng=rng,
                )
            )
        teach_episodes.append(
            _build_episode(
                rung=LrffcRung.LEVEL_2B,
                array_size=_SPEC_BY_RUNG[LrffcRung.LEVEL_2B].array_size,
                item=item,
                cue_id="fill_in",
                cue=item.fill_in_cue,
                all_items=items,
                style=PresentationStyle.CLEAN,
                rng=rng,
            )
        )
        teach_style = _resolve_presentation(LrffcRung.LEVEL_2C, format_mode, idx)
        teach_episodes.append(
            _build_episode(
                rung=LrffcRung.LEVEL_2C,
                array_size=_SPEC_BY_RUNG[LrffcRung.LEVEL_2C].array_size,
                item=item,
                cue_id="wh",
                cue=item.wh_cue,
                all_items=items,
                style=teach_style,
                rng=rng,
            )
        )
        for cue_id, cue in (
            ("class", item.class_cue),
            ("function", item.function_cue),
            ("feature", item.feature_cue),
        ):
            teach_episodes.append(
                _build_episode(
                    rung=LrffcRung.LEVEL_2D,
                    array_size=_SPEC_BY_RUNG[LrffcRung.LEVEL_2D].array_size,
                    item=item,
                    cue_id=cue_id,
                    cue=cue,
                    all_items=items,
                    style=_resolve_presentation(LrffcRung.LEVEL_2D, format_mode, idx),
                    rng=rng,
                )
            )
        teach_episodes.append(
            _build_l3a_episode(
                item=item,
                all_items=items,
                style=_resolve_presentation(LrffcRung.LEVEL_3A, format_mode, idx),
                rng=rng,
            )
        )

    for comp_item in teach_compound:
        teach_episodes.append(
            _build_compound_episode(
                rung=LrffcRung.LEVEL_3B,
                item=comp_item,
                all_compound_items=LRFFC_COMPOUND_ITEMS,
                rng=rng,
            )
        )
        teach_episodes.append(
            _build_compound_episode(
                rung=LrffcRung.LEVEL_3C,
                item=comp_item,
                all_compound_items=LRFFC_COMPOUND_ITEMS,
                rng=rng,
            )
        )

    for topic in teach_topics:
        for q_idx in range(4):
            teach_episodes.append(
                _build_topic_episode(topic=topic, q_idx=q_idx, all_topics=LRFFC_TOPICS, rng=rng)
            )

    for idx, acc in enumerate(teach_acc):
        teach_episodes.append(
            _build_accumulated_episode(
                acc_item=acc,
                cue_idx=idx % len(acc.cues),
                all_acc_items=LRFFC_ACCUMULATED_ITEMS,
                style=_resolve_presentation(LrffcRung.LEVEL_3F, format_mode, idx),
                rng=rng,
            )
        )

    eval_rungs: dict[LrffcRung, tuple[LrffcEpisode, ...]] = {}

    # Level 2A: 5 held-out food/drink items.
    l2a_spec = _SPEC_BY_RUNG[LrffcRung.LEVEL_2A]
    held_consumables = [item for item in held_out_items if item.consumable_cue is not None]
    if len(held_consumables) < l2a_spec.target_items:
        raise ValueError(
            f"Need at least {l2a_spec.target_items} held-out food/drink items for Level 2A, "
            f"got {len(held_consumables)}"
        )
    l2a_selected = _select_stratified(
        held_consumables,
        target_count=l2a_spec.target_items,
        key_fn=lambda it: it.domain,
        min_per_group=2,
        rng=rng,
    )
    l2a_eps: list[LrffcEpisode] = []
    trial_counter = 0
    for item in l2a_selected:
        assert item.consumable_cue is not None
        for _ in range(trials_per_item):
            style = _resolve_presentation(LrffcRung.LEVEL_2A, format_mode, trial_counter)
            l2a_eps.append(
                _build_episode(
                    rung=LrffcRung.LEVEL_2A,
                    array_size=l2a_spec.array_size,
                    item=item,
                    cue_id="consumable",
                    cue=item.consumable_cue,
                    all_items=items,
                    style=style,
                    rng=rng,
                )
            )
            trial_counter += 1
    eval_rungs[LrffcRung.LEVEL_2A] = tuple(l2a_eps)

    # Level 2B: 25 LRFFC fill-ins.
    l2b_spec = _SPEC_BY_RUNG[LrffcRung.LEVEL_2B]
    l2b_selected = _select_stratified(
        list(held_out_items),
        target_count=l2b_spec.target_items,
        key_fn=lambda it: it.fill_in_cue.ffc_type.value,
        min_per_group=4,
        rng=rng,
    )
    l2b_eps: list[LrffcEpisode] = []
    trial_counter = 0
    for item in l2b_selected:
        for _ in range(trials_per_item):
            style = _resolve_presentation(LrffcRung.LEVEL_2B, format_mode, trial_counter)
            l2b_eps.append(
                _build_episode(
                    rung=LrffcRung.LEVEL_2B,
                    array_size=l2b_spec.array_size,
                    item=item,
                    cue_id="fill_in",
                    cue=item.fill_in_cue,
                    all_items=items,
                    style=style,
                    rng=rng,
                )
            )
            trial_counter += 1
    eval_rungs[LrffcRung.LEVEL_2B] = tuple(l2b_eps)

    # Level 2C: 25 WH-questions (array of 10 or book passage).
    l2c_spec = _SPEC_BY_RUNG[LrffcRung.LEVEL_2C]
    l2c_selected = _select_stratified(
        list(held_out_items),
        target_count=l2c_spec.target_items,
        key_fn=lambda it: it.wh_cue.wh_word or "other",
        min_per_group=4,
        rng=rng,
    )
    l2c_eps: list[LrffcEpisode] = []
    trial_counter = 0
    for item in l2c_selected:
        for _ in range(trials_per_item):
            style = _resolve_presentation(LrffcRung.LEVEL_2C, format_mode, trial_counter)
            l2c_eps.append(
                _build_episode(
                    rung=LrffcRung.LEVEL_2C,
                    array_size=l2c_spec.array_size,
                    item=item,
                    cue_id="wh",
                    cue=item.wh_cue,
                    all_items=items,
                    style=style,
                    rng=rng,
                )
            )
            trial_counter += 1
    eval_rungs[LrffcRung.LEVEL_2C] = tuple(l2c_eps)

    # Level 2D: 25 items x 3 independent FFC statements.
    l2d_spec = _SPEC_BY_RUNG[LrffcRung.LEVEL_2D]
    l2d_selected = _select_stratified(
        list(held_out_items),
        target_count=l2d_spec.target_items,
        key_fn=lambda it: it.domain,
        min_per_group=2,
        rng=rng,
    )
    l2d_eps: list[LrffcEpisode] = []
    trial_counter = 0
    for item in l2d_selected:
        for cue_id, cue in (
            ("class", item.class_cue),
            ("function", item.function_cue),
            ("feature", item.feature_cue),
        ):
            for _ in range(trials_per_item):
                style = _resolve_presentation(LrffcRung.LEVEL_2D, format_mode, trial_counter)
                l2d_eps.append(
                    _build_episode(
                        rung=LrffcRung.LEVEL_2D,
                        array_size=l2d_spec.array_size,
                        item=item,
                        cue_id=cue_id,
                        cue=cue,
                        all_items=items,
                        style=style,
                        rng=rng,
                    )
                )
                trial_counter += 1
    rng.shuffle(l2d_eps)
    eval_rungs[LrffcRung.LEVEL_2D] = tuple(l2d_eps)

    # Level 3A: 25 WH-questions in an array of 10 with 3 similar stimuli.
    l3a_spec = _SPEC_BY_RUNG[LrffcRung.LEVEL_3A]
    l3a_selected = _select_stratified(
        list(held_out_items),
        target_count=l3a_spec.target_items,
        key_fn=lambda it: it.domain,
        min_per_group=2,
        rng=rng,
    )
    l3a_eps: list[LrffcEpisode] = []
    trial_counter = 0
    for item in l3a_selected:
        for _ in range(trials_per_item):
            style = _resolve_presentation(LrffcRung.LEVEL_3A, format_mode, trial_counter)
            l3a_eps.append(_build_l3a_episode(item=item, all_items=items, style=style, rng=rng))
            trial_counter += 1
    eval_rungs[LrffcRung.LEVEL_3A] = tuple(l3a_eps)

    # Level 3B: 25 2-component LRFFC tasks from book passage with partial-match lures.
    l3b_eps: list[LrffcEpisode] = []
    for comp_item in held_compound[:25]:
        for _ in range(trials_per_item):
            l3b_eps.append(
                _build_compound_episode(
                    rung=LrffcRung.LEVEL_3B,
                    item=comp_item,
                    all_compound_items=LRFFC_COMPOUND_ITEMS,
                    rng=rng,
                )
            )
    eval_rungs[LrffcRung.LEVEL_3B] = tuple(l3b_eps)

    # Level 3C: 25 3-component WH-questions from book passage with partial-match lures.
    l3c_eps: list[LrffcEpisode] = []
    for comp_item in held_compound[:25]:
        for _ in range(trials_per_item):
            l3c_eps.append(
                _build_compound_episode(
                    rung=LrffcRung.LEVEL_3C,
                    item=comp_item,
                    all_compound_items=LRFFC_COMPOUND_ITEMS,
                    rng=rng,
                )
            )
    eval_rungs[LrffcRung.LEVEL_3C] = tuple(l3c_eps)

    # Level 3E: 25 held-out topics x 4 rotating LRFFC questions from book passage.
    l3e_eps: list[LrffcEpisode] = []
    for topic in held_topics[:25]:
        for _ in range(trials_per_item):
            q_order = [0, 1, 2, 3]
            rng.shuffle(q_order)
            for q_idx in q_order:
                l3e_eps.append(
                    _build_topic_episode(topic=topic, q_idx=q_idx, all_topics=LRFFC_TOPICS, rng=rng)
                )
    eval_rungs[LrffcRung.LEVEL_3E] = tuple(l3e_eps)

    # Level 3F: 1,000 strictly distinct held-out LRFFC responses.
    acc_pairs: list[tuple[AccumulatedLrffcItem, int]] = [
        (acc, c_idx) for acc in held_acc for c_idx in range(len(acc.cues))
    ]
    if len(acc_pairs) < 1000:
        raise ValueError(f"Level 3F requires >= 1000 distinct held-out cues, found {len(acc_pairs)}")
    rng.shuffle(acc_pairs)
    l3f_eps: list[LrffcEpisode] = []
    for idx, (acc, c_idx) in enumerate(acc_pairs[:1000]):
        for _ in range(trials_per_3f_cue):
            style = _resolve_presentation(LrffcRung.LEVEL_3F, format_mode, idx)
            l3f_eps.append(
                _build_accumulated_episode(
                    acc_item=acc,
                    cue_idx=c_idx,
                    all_acc_items=LRFFC_ACCUMULATED_ITEMS,
                    style=style,
                    rng=rng,
                )
            )
    eval_rungs[LrffcRung.LEVEL_3F] = tuple(l3f_eps)

    full_corpus = build_lrffc_word_prediction_corpus(items) + build_lrffc_level3_corpus()
    suite = LrffcSuite(
        seed=seed,
        trials_per_item=trials_per_item,
        format_mode=format_mode,
        word_prediction_corpus=full_corpus,
        teach_items=teach_items,
        teach_compound_items=teach_compound,
        teach_topics=teach_topics,
        teach_accumulated_items=teach_acc,
        teach_episodes=tuple(teach_episodes),
        eval_rungs=eval_rungs,
    )
    assert_lrffc_disjoint(suite)
    return suite


def build_all_lrffc_suites(
    seed: int = 42,
    trials_per_item: int = 5,
    brief_teach_count: int = 10,
    items: tuple[LrffcItem, ...] = LRFFC_ITEMS,
    trials_per_3f_cue: int = 1,
) -> dict[LrffcFormatMode, LrffcSuite]:
    """Build all three LRFFC format-mode suites (clean-only, progressive arrays, progressive + book)."""
    return {
        mode: build_lrffc_suite(
            seed=seed,
            trials_per_item=trials_per_item,
            brief_teach_count=brief_teach_count,
            format_mode=mode,
            items=items,
            trials_per_3f_cue=trials_per_3f_cue,
        )
        for mode in LrffcFormatMode
    }
