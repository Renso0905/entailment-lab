"""VB-MAPP LRFFC 4-rung episode generator, clean/messy/book formatters, and disjointness guard."""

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


class LrffcRung(StrEnum):
    """Progressive 4-rung VB-MAPP LRFFC ladder (Levels 2A through 2D)."""

    LEVEL_2A = "level_2a"
    LEVEL_2B = "level_2b"
    LEVEL_2C = "level_2c"
    LEVEL_2D = "level_2d"


class PresentationStyle(StrEnum):
    """Plain-text presentation style for candidate words in an LRFFC trial."""

    CLEAN = "clean"
    MESSY = "messy"
    PASSAGE = "passage"


class LrffcFormatMode(StrEnum):
    """Suite-wide formatting configuration covering all three presentation options."""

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
    cue_kind: str  # "consumable_fill_in" | "fill_in" | "wh_question" | "three_statements"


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
)

_SPEC_BY_RUNG: dict[LrffcRung, LrffcRungSpec] = {spec.rung: spec for spec in LRFFC_RUNG_SPECS}
_MESSY_SEPARATORS: tuple[str, ...] = ("   |  ", "  // ", "   ·   ", " ;  ", "   --  ", "\n    ", "\n ")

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
    cue_id: str  # "consumable" | "fill_in" | "wh" | "class" | "function" | "feature"
    cue_text: str
    ffc_type: FfcType
    wh_word: str | None
    conflict_tags: frozenset[str]
    choices: tuple[str, ...]
    target_index: int
    target_word: str
    presentation: PresentationStyle
    prompt: str


@dataclass(frozen=True)
class LrffcSuite:
    """Complete LRFFC benchmark bundle: corpus, brief teaching split, and 4 eval rungs."""

    seed: int
    trials_per_item: int
    format_mode: LrffcFormatMode
    word_prediction_corpus: tuple[str, ...]
    teach_items: tuple[LrffcItem, ...]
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

    # Split 7+ words evenly across 3 neutral sentences (e.g., 10 -> 4, 3, 3; 8 -> 3, 3, 2)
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

    # Messy array: remove consistent row/positional structure via irregular indentation & separators.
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
    if format_mode == LrffcFormatMode.CLEAN_ONLY:
        return PresentationStyle.CLEAN

    if rung in (LrffcRung.LEVEL_2A, LrffcRung.LEVEL_2B):
        return PresentationStyle.CLEAN

    if format_mode == LrffcFormatMode.PROGRESSIVE_ARRAY:
        return PresentationStyle.MESSY

    # PROGRESSIVE_WITH_BOOK: mix messy arrays and plain-text book passages in Level 2C; messy in 2D.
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
    # Unambiguity guard: distractors MUST NOT share any semantic conflict tag with the cue.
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
    tagged_choices: list[tuple[str, bool]] = [(item.word, True), *((w, False) for w in selected_distractors)]

    # Always shuffle choice positions across clean, messy, and passage presentations.
    rng.shuffle(tagged_choices)

    choices = tuple(w for w, _ in tagged_choices)
    target_index = next(i for i, (_, is_target) in enumerate(tagged_choices) if is_target)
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
    """Verify strict zero-leakage: brief teaching items never overlap any LRFFC evaluation rung."""
    teach_ids = {item.item_id for item in suite.teach_items}
    teach_ep_ids = {ep.item_id for ep in suite.teach_episodes}

    for rung, episodes in suite.eval_rungs.items():
        eval_ids = {ep.item_id for ep in episodes}
        overlap = teach_ids & eval_ids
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
) -> LrffcSuite:
    """Build deterministic LRFFC corpus, brief teaching split, and all 4 VB-MAPP Level 2 eval rungs."""
    if trials_per_item < 1:
        raise ValueError("trials_per_item must be >= 1")
    if brief_teach_count < 1 or len(items) - brief_teach_count < 25:
        raise ValueError("Need at least 25 held-out items for LRFFC evaluation.")

    rng = random.Random(seed)

    # Balanced round-robin split across domains so brief teaching covers all domains (including food & drink)
    # while preserving ample held-out items for every rung.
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

    # Brief teaching episodes covering consumable fill-ins, general fill-ins, WH-questions, and FFC statements.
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

    eval_rungs: dict[LrffcRung, tuple[LrffcEpisode, ...]] = {}

    # Level 2A: 5 different held-out food or drink items (guaranteed mix of both food & drink).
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

    # Level 2B: 25 different LRFFC fill-in statements across Function, Feature, and Class.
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

    # Level 2C: 25 different verb-noun WH questions (what, which, who), array of 10 or book passage.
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

    # Level 2D: 25 items x 3 independent statements (Class, Function, Feature), shuffled independently.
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
    # Shuffle Level 2D trials so the 3 statements for each item are presented independently.
    rng.shuffle(l2d_eps)
    eval_rungs[LrffcRung.LEVEL_2D] = tuple(l2d_eps)

    suite = LrffcSuite(
        seed=seed,
        trials_per_item=trials_per_item,
        format_mode=format_mode,
        word_prediction_corpus=build_lrffc_word_prediction_corpus(items),
        teach_items=teach_items,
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
) -> dict[LrffcFormatMode, LrffcSuite]:
    """Build all three LRFFC format-mode suites (clean-only, progressive arrays, progressive + book)."""
    return {
        mode: build_lrffc_suite(
            seed=seed,
            trials_per_item=trials_per_item,
            brief_teach_count=brief_teach_count,
            format_mode=mode,
            items=items,
        )
        for mode in LrffcFormatMode
    }
