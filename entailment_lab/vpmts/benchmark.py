"""VB-MAPP VP-MTS 6-rung episode generator, clean/messy array formatter, and disjointness guard."""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import StrEnum

from entailment_lab.vpmts.items import VPMTS_ITEMS, MatchItem, build_word_prediction_corpus


class VpmtsRung(StrEnum):
    """Progressive 6-rung VB-MAPP VP-MTS matching ladder."""

    LEVEL_1 = "level_1"
    LEVEL_2A = "level_2a"
    LEVEL_2B = "level_2b"
    LEVEL_2C = "level_2c"
    LEVEL_2D = "level_2d"
    LEVEL_3 = "level_3"


@dataclass(frozen=True)
class RungSpec:
    """Exact difficulty specification for one VP-MTS rung."""

    rung: VpmtsRung
    label: str
    target_items: int
    match_type: str  # "identical" or "non_identical"
    array_size: int
    messy: bool
    num_similar: int
    generalized_only: bool = False


VPMTS_RUNG_SPECS: tuple[RungSpec, ...] = (
    RungSpec(
        rung=VpmtsRung.LEVEL_1,
        label="Level 1 (10 Identical, array of 3)",
        target_items=10,
        match_type="identical",
        array_size=3,
        messy=False,
        num_similar=0,
    ),
    RungSpec(
        rung=VpmtsRung.LEVEL_2A,
        label="Level 2A (25 Identical, messy array of 6)",
        target_items=25,
        match_type="identical",
        array_size=6,
        messy=True,
        num_similar=0,
    ),
    RungSpec(
        rung=VpmtsRung.LEVEL_2B,
        label="Level 2B (10 Non-Identical, array of 5)",
        target_items=10,
        match_type="non_identical",
        array_size=5,
        messy=False,
        num_similar=0,
    ),
    RungSpec(
        rung=VpmtsRung.LEVEL_2C,
        label="Level 2C (25 Non-Identical, messy array of 10)",
        target_items=25,
        match_type="non_identical",
        array_size=10,
        messy=True,
        num_similar=0,
    ),
    RungSpec(
        rung=VpmtsRung.LEVEL_2D,
        label="Level 2D (25 Non-Identical, 1 similar, messy array of 10)",
        target_items=25,
        match_type="non_identical",
        array_size=10,
        messy=True,
        num_similar=1,
    ),
    RungSpec(
        rung=VpmtsRung.LEVEL_3,
        label="Level 3 (25 Generalized Non-Identical, 3 similar, messy array of 10)",
        target_items=25,
        match_type="non_identical",
        array_size=10,
        messy=True,
        num_similar=3,
        generalized_only=True,
    ),
)

_SPEC_BY_RUNG: dict[VpmtsRung, RungSpec] = {spec.rung: spec for spec in VPMTS_RUNG_SPECS}
_MESSY_SEPARATORS: tuple[str, ...] = ("   |  ", "  // ", "   ·   ", " ;  ", "   --  ", "\n    ", "\n ")


@dataclass(frozen=True)
class VpmtsEpisode:
    """One model-agnostic VP-MTS choice-array trial."""

    rung: VpmtsRung
    item_id: str
    match_type: str  # "identical" or "non_identical"
    sample_word: str
    choices: tuple[str, ...]
    target_index: int
    target_word: str
    similar_indices: tuple[int, ...]
    identical_trap_index: int | None
    messy: bool
    prompt: str


@dataclass(frozen=True)
class VpmtsSuite:
    """Complete VP-MTS benchmark bundle: word-prediction corpus, brief teaching sets, and 6 eval rungs."""

    seed: int
    trials_per_item: int
    word_prediction_corpus: tuple[str, ...]
    teach_identical_items: tuple[MatchItem, ...]
    teach_non_identical_items: tuple[MatchItem, ...]
    teach_identical_episodes: tuple[VpmtsEpisode, ...]
    teach_non_identical_episodes: tuple[VpmtsEpisode, ...]
    eval_rungs: dict[VpmtsRung, tuple[VpmtsEpisode, ...]]


def format_choice_array(choices: tuple[str, ...], messy: bool, rng: random.Random) -> str:
    """Format shuffled choices as either neat uniform rows (clean) or scattered irregular text (messy)."""
    if not messy:
        return "\n".join(f"{idx + 1}. {word}" for idx, word in enumerate(choices))

    # Messy array: remove consistent row/positional structure via irregular indentation & separators.
    parts: list[str] = []
    lead_pad = " " * rng.randint(0, 5)
    parts.append(f"{lead_pad}{choices[0]}")
    for word in choices[1:]:
        sep = rng.choice(_MESSY_SEPARATORS)
        extra_pad = " " * rng.randint(0, 3)
        parts.append(f"{sep}{extra_pad}{word}")
    return "".join(parts)


def _format_prompt(match_type: str, sample_word: str, formatted_array: str) -> str:
    task_label = "MATCH IDENTICAL" if match_type == "identical" else "MATCH NON-IDENTICAL"
    return f"TASK: {task_label}\nSAMPLE: {sample_word}\nARRAY:\n{formatted_array}\nANSWER:"


def _build_episode(
    spec: RungSpec,
    item: MatchItem,
    all_items: tuple[MatchItem, ...],
    rng: random.Random,
    include_identical_trap: bool = True,
) -> VpmtsEpisode:
    if spec.match_type == "identical":
        target_word = item.word
        used: set[str] = {target_word}
        distractors: list[tuple[str, str]] = []  # (word, tag: "trap" | "similar" | "unrelated")

        # Identical-priority rule: even when a non-identical associate (e.g. "cut" for "scissors")
        # appears in the array, the presence of the identical word ("scissors") mandates picking it.
        if include_identical_trap and spec.array_size >= 2:
            distractors.append((item.match_word, "trap"))
            used.add(item.match_word)

        pool = [other.word for other in all_items if other.item_id != item.item_id and other.word not in used]
        rng.shuffle(pool)
        need = spec.array_size - 1 - len(distractors)
        for w in pool[:need]:
            distractors.append((w, "unrelated"))
            used.add(w)
    else:
        target_word = item.match_word
        used = {target_word, item.word}
        distractors = []

        if spec.num_similar > 0:
            sim_candidates = [w for w in item.similar_distractors if w not in used]
            rng.shuffle(sim_candidates)
            for w in sim_candidates[: spec.num_similar]:
                distractors.append((w, "similar"))
                used.add(w)

        # Unrelated distractors come strictly from OTHER semantic domains so similar count is exact.
        unrelated_pool = [
            other.match_word
            for other in all_items
            if other.domain != item.domain and other.match_word not in used
        ]
        rng.shuffle(unrelated_pool)
        need = spec.array_size - 1 - len(distractors)
        for w in unrelated_pool[:need]:
            distractors.append((w, "unrelated"))
            used.add(w)

    tagged_choices: list[tuple[str, str]] = [(target_word, "target"), *distractors]
    if len(tagged_choices) != spec.array_size:
        raise ValueError(
            f"Expected {spec.array_size} choices for {spec.rung} / {item.item_id}, got {len(tagged_choices)}"
        )

    # Always shuffle every array (both clean and messy) so slot index carries zero signal.
    rng.shuffle(tagged_choices)

    choices = tuple(w for w, _ in tagged_choices)
    target_index = next(i for i, (_, tag) in enumerate(tagged_choices) if tag == "target")
    similar_indices = tuple(i for i, (_, tag) in enumerate(tagged_choices) if tag == "similar")
    trap_list = [i for i, (_, tag) in enumerate(tagged_choices) if tag == "trap"]
    identical_trap_index = trap_list[0] if trap_list else None

    formatted_array = format_choice_array(choices, messy=spec.messy, rng=rng)
    prompt = _format_prompt(spec.match_type, item.word, formatted_array)

    return VpmtsEpisode(
        rung=spec.rung,
        item_id=item.item_id,
        match_type=spec.match_type,
        sample_word=item.word,
        choices=choices,
        target_index=target_index,
        target_word=target_word,
        similar_indices=similar_indices,
        identical_trap_index=identical_trap_index,
        messy=spec.messy,
        prompt=prompt,
    )


def assert_vpmts_disjoint(suite: VpmtsSuite) -> None:
    """Verify strict zero-leakage: Level 3 generalized items never overlap brief non-identical teaching."""
    teach_non_id = {item.item_id for item in suite.teach_non_identical_items}
    level3_ids = {ep.item_id for ep in suite.eval_rungs[VpmtsRung.LEVEL_3]}
    overlap = teach_non_id & level3_ids
    if overlap:
        raise AssertionError(f"Brief non-identical teaching leaked into Level 3 generalized eval: {sorted(overlap)}")

    teach_ep_ids = {ep.item_id for ep in suite.teach_non_identical_episodes}
    ep_overlap = teach_ep_ids & level3_ids
    if ep_overlap:
        raise AssertionError(f"Brief teaching episodes leaked into Level 3 generalized eval: {sorted(ep_overlap)}")


def build_vpmts_suite(
    seed: int = 42,
    trials_per_item: int = 5,
    brief_teach_count: int = 10,
    items: tuple[MatchItem, ...] = VPMTS_ITEMS,
) -> VpmtsSuite:
    """Build deterministic VP-MTS word-prediction corpus, brief teaching splits, and all 6 eval rungs."""
    if trials_per_item < 1:
        raise ValueError("trials_per_item must be >= 1")
    if brief_teach_count < 1 or len(items) - brief_teach_count < 25:
        raise ValueError("Need at least 25 held-out items for Level 3 generalized evaluation.")

    rng = random.Random(seed)

    # Balanced split across domains: first items per domain form the brief teaching set,
    # leaving >= 50 strictly held-out items for generalized evaluation.
    by_domain: dict[str, list[MatchItem]] = {}
    for item in items:
        by_domain.setdefault(item.domain, []).append(item)

    teach_list: list[MatchItem] = []
    held_out_list: list[MatchItem] = []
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

    # Brief teaching episodes (identical + non-identical) for post-word-prediction adaptation
    teach_id_eps: list[VpmtsEpisode] = []
    teach_non_id_eps: list[VpmtsEpisode] = []
    l1_spec = _SPEC_BY_RUNG[VpmtsRung.LEVEL_1]
    l2b_spec = _SPEC_BY_RUNG[VpmtsRung.LEVEL_2B]
    for item in teach_items:
        for _ in range(3):
            teach_id_eps.append(_build_episode(l1_spec, item, items, rng, include_identical_trap=True))
            teach_non_id_eps.append(_build_episode(l2b_spec, item, items, rng, include_identical_trap=False))

    # Build all 6 evaluation rungs strictly from held-out items so transfer is genuinely tested.
    eval_rungs: dict[VpmtsRung, tuple[VpmtsEpisode, ...]] = {}
    for spec in VPMTS_RUNG_SPECS:
        pool = list(held_out_items)
        rng.shuffle(pool)
        selected = pool[: spec.target_items]
        episodes: list[VpmtsEpisode] = []
        for item in selected:
            for _ in range(trials_per_item):
                episodes.append(
                    _build_episode(
                        spec,
                        item,
                        items,
                        rng,
                        include_identical_trap=(spec.match_type == "identical"),
                    )
                )
        eval_rungs[spec.rung] = tuple(episodes)

    suite = VpmtsSuite(
        seed=seed,
        trials_per_item=trials_per_item,
        word_prediction_corpus=build_word_prediction_corpus(items),
        teach_identical_items=teach_items,
        teach_non_identical_items=teach_items,
        teach_identical_episodes=tuple(teach_id_eps),
        teach_non_identical_episodes=tuple(teach_non_id_eps),
        eval_rungs=eval_rungs,
    )
    assert_vpmts_disjoint(suite)
    return suite
