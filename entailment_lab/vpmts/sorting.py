"""VB-MAPP VP-MTS Level 3 Unmodeled Category Sorting (3A: 5x5, 3B: 8x5, 3C: 10x8)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, Sequence

from entailment_lab.mastery import RUNG_MASTERY_THRESHOLD, passes_rung
from entailment_lab.vpmts.benchmark import format_choice_array


class VpmtsSortRung(StrEnum):
    """Progressive 3-rung VP-MTS Level 3 unmodeled category-sorting ladder."""

    LEVEL_3A = "level_3a"
    LEVEL_3B = "level_3b"
    LEVEL_3C = "level_3c"


@dataclass(frozen=True)
class VpmtsSortRungSpec:
    """Exact difficulty specification for one VP-MTS Level 3 sorting rung."""

    rung: VpmtsSortRung
    label: str
    num_categories: int
    items_per_category: int


VPMTS_SORT_RUNG_SPECS: tuple[VpmtsSortRungSpec, ...] = (
    VpmtsSortRungSpec(
        rung=VpmtsSortRung.LEVEL_3A,
        label="Level 3A (5 categories x 5 items = 25 words, without a model)",
        num_categories=5,
        items_per_category=5,
    ),
    VpmtsSortRungSpec(
        rung=VpmtsSortRung.LEVEL_3B,
        label="Level 3B (8 categories x 5 items = 40 words, expanding categories)",
        num_categories=8,
        items_per_category=5,
    ),
    VpmtsSortRungSpec(
        rung=VpmtsSortRung.LEVEL_3C,
        label="Level 3C (10 categories x 8 items = 80 words, expanding categories and answers)",
        num_categories=10,
        items_per_category=8,
    ),
)


@dataclass(frozen=True)
class SortConcept:
    """One vocabulary item belonging to a semantic category for unmodeled sorting."""

    item_id: str
    word: str
    category: str
    sentences: tuple[str, ...]


# 100 unique items across 10 everyday categories (10 per category).
# Teaching takes 2 per category (20 teach); 8 per category remain strictly held-out (80 held-out),
# supporting 3A (5x5), 3B (8x5), and 3C (10x8) with zero leakage.
_RAW_SORT_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("animals", ("dog", "cat", "bird", "frog", "duck", "cow", "lion", "bear", "horse", "rabbit")),
    ("clothing", ("coat", "hat", "boots", "gloves", "scarf", "belt", "socks", "shirt", "pants", "jacket")),
    ("furniture", ("chair", "table", "sofa", "bed", "desk", "shelf", "stool", "bench", "dresser", "cabinet")),
    ("vehicles", ("car", "boat", "plane", "bike", "train", "bus", "truck", "sled", "canoe", "taxi")),
    ("tools", ("hammer", "saw", "wrench", "shovel", "broom", "scissors", "ruler", "drill", "pliers", "chisel")),
    ("kitchen", ("spoon", "fork", "knife", "cup", "bowl", "plate", "pot", "pan", "kettle", "mug")),
    ("food", ("apple", "banana", "bread", "cheese", "carrot", "cookie", "pasta", "grape", "peach", "muffin")),
    ("drinks", ("water", "milk", "juice", "tea", "cocoa", "lemonade", "coffee", "broth", "cider", "soda")),
    (
        "helpers",
        ("doctor", "baker", "pilot", "teacher", "farmer", "dentist", "sailor", "painter", "chef", "firefighter"),
    ),
    ("instruments", ("piano", "drum", "violin", "flute", "guitar", "trumpet", "harp", "banjo", "cello", "tuba")),
)


def _build_sort_concepts() -> tuple[SortConcept, ...]:
    concepts: list[SortConcept] = []
    for category, words in _RAW_SORT_CATEGORIES:
        for word in words:
            sents = (
                f"{word} belongs in the {category} category .",
                f"you group {word} together with other {category} .",
            )
            concepts.append(
                SortConcept(
                    item_id=f"sort_{category}_{word}",
                    word=word,
                    category=category,
                    sentences=sents,
                )
            )
    return tuple(concepts)


VPMTS_SORT_CONCEPTS: tuple[SortConcept, ...] = _build_sort_concepts()


def build_sorting_word_prediction_corpus(
    concepts: tuple[SortConcept, ...] = VPMTS_SORT_CONCEPTS,
) -> tuple[str, ...]:
    """Return plain-text sentences teaching semantic category membership for all 100 sorting concepts."""
    corpus: list[str] = []
    for concept in concepts:
        corpus.extend(concept.sentences)
    return tuple(corpus)


@dataclass(frozen=True)
class VpmtsSortEpisode:
    """One unmodeled VP-MTS Level 3 sorting trial (K categories x M items, shuffled, no model)."""

    rung: VpmtsSortRung
    episode_id: str
    categories: tuple[str, ...]
    items_per_category: int
    shuffled_words: tuple[str, ...]
    word_to_category: dict[str, str]
    messy: bool
    prompt: str


@dataclass(frozen=True)
class VpmtsSortSuite:
    """Complete 3-rung VP-MTS Level 3 unmodeled category-sorting bundle (3A, 3B, 3C)."""

    seed: int
    num_trials: int
    word_prediction_corpus: tuple[str, ...]
    teach_items: tuple[SortConcept, ...]
    teach_episodes: tuple[VpmtsSortEpisode, ...]
    eval_rungs: dict[VpmtsSortRung, tuple[VpmtsSortEpisode, ...]]


class VpmtsSortAgent(Protocol):
    """Minimal model-agnostic interface for unmodeled category sorting."""

    def sort_items(self, episode: VpmtsSortEpisode) -> Sequence[frozenset[str] | set[str]]:
        """Partition `episode.shuffled_words` into `len(episode.categories)` disjoint groups."""


@dataclass(frozen=True)
class VpmtsSortRungReport:
    """Mastery report for a single VP-MTS Level 3 sorting rung (3A, 3B, or 3C)."""

    rung: VpmtsSortRung
    label: str
    target_categories: int
    items_per_category: int
    mastered_categories: int
    passed: bool
    overall_item_accuracy: float
    exact_trial_rate: float
    category_accuracy: dict[str, float]


@dataclass(frozen=True)
class VpmtsSortReport:
    """Complete 3-rung VP-MTS Level 3 sorting evaluation report (3A, 3B, 3C)."""

    agent_name: str
    mastery_threshold: float
    passed_rungs: int
    total_rungs: int
    highest_rung_passed: VpmtsSortRung | None
    overall_item_accuracy: float
    rungs: tuple[VpmtsSortRungReport, ...]
    rung_mastery_threshold: float = RUNG_MASTERY_THRESHOLD


def _format_sort_prompt(
    words: tuple[str, ...],
    num_categories: int,
    items_per_category: int,
    messy: bool,
    rng: random.Random,
) -> str:
    formatted_items = format_choice_array(words, messy=messy, rng=rng)
    total = len(words)
    return (
        "TASK: SORT WITHOUT MODEL\n"
        f"INSTRUCTION: Sort these {total} words into {num_categories} groups of {items_per_category} "
        "items that belong to the same category.\n"
        f"ITEMS:\n{formatted_items}\n"
        "GROUPS:"
    )


def _make_sort_episode(
    rung: VpmtsSortRung,
    episode_id: str,
    selected_by_cat: dict[str, list[SortConcept]],
    items_per_category: int,
    messy: bool,
    rng: random.Random,
) -> VpmtsSortEpisode:
    categories = tuple(sorted(selected_by_cat.keys()))
    words: list[str] = []
    word_to_cat: dict[str, str] = {}
    for cat in categories:
        for concept in selected_by_cat[cat]:
            words.append(concept.word)
            word_to_cat[concept.word] = cat
    rng.shuffle(words)
    shuffled = tuple(words)
    prompt = _format_sort_prompt(shuffled, len(categories), items_per_category, messy=messy, rng=rng)
    return VpmtsSortEpisode(
        rung=rung,
        episode_id=episode_id,
        categories=categories,
        items_per_category=items_per_category,
        shuffled_words=shuffled,
        word_to_category=word_to_cat,
        messy=messy,
        prompt=prompt,
    )


def assert_vpmts_sorting_disjoint(suite: VpmtsSortSuite) -> None:
    """Verify strict zero-leakage: teaching sorting items never appear in any Level 3 sorting rung."""
    teach_words = {c.word for c in suite.teach_items}
    for rung, episodes in suite.eval_rungs.items():
        eval_words = {w for ep in episodes for w in ep.shuffled_words}
        overlap = teach_words & eval_words
        if overlap:
            raise AssertionError(f"Sorting teaching items leaked into {rung.value} eval: {sorted(overlap)}")


def build_vpmts_sorting_suite(
    seed: int = 42,
    num_trials: int = 5,
    teach_per_category: int = 2,
    messy: bool = True,
    concepts: tuple[SortConcept, ...] = VPMTS_SORT_CONCEPTS,
) -> VpmtsSortSuite:
    """Build deterministic 3-rung VP-MTS Level 3 unmodeled sorting suite (3A: 5x5, 3B: 8x5, 3C: 10x8)."""
    if num_trials < 1:
        raise ValueError("num_trials must be >= 1")

    rng = random.Random(seed)
    by_cat: dict[str, list[SortConcept]] = {}
    for concept in concepts:
        by_cat.setdefault(concept.category, []).append(concept)

    all_cats = sorted(by_cat.keys())
    max_cats = max(s.num_categories for s in VPMTS_SORT_RUNG_SPECS)
    max_items = max(s.items_per_category for s in VPMTS_SORT_RUNG_SPECS)
    if len(all_cats) < max_cats:
        raise ValueError(f"Need at least {max_cats} categories, found {len(all_cats)}")

    teach_by_cat: dict[str, list[SortConcept]] = {}
    held_out_by_cat: dict[str, list[SortConcept]] = {}
    for cat in all_cats:
        pool = list(by_cat[cat])
        if len(pool) - teach_per_category < max_items:
            raise ValueError(f"Category '{cat}' needs >= {teach_per_category + max_items} items.")
        teach_by_cat[cat] = pool[:teach_per_category]
        held_out_by_cat[cat] = pool[teach_per_category:]

    teach_items = tuple(c for cat in all_cats for c in teach_by_cat[cat])

    # Brief teaching episodes (3 categories x 2 items without model) to demonstrate grouping format.
    teach_cats = all_cats[: min(3, len(all_cats))]
    teach_episodes = tuple(
        _make_sort_episode(
            rung=VpmtsSortRung.LEVEL_3A,
            episode_id=f"teach_sort_{t}",
            selected_by_cat={cat: teach_by_cat[cat] for cat in teach_cats},
            items_per_category=teach_per_category,
            messy=False,
            rng=rng,
        )
        for t in range(3)
    )

    preferred = [c for c in ("animals", "clothing", "furniture") if c in held_out_by_cat]
    others = [c for c in all_cats if c not in preferred]

    eval_rungs: dict[VpmtsSortRung, tuple[VpmtsSortEpisode, ...]] = {}
    for spec in VPMTS_SORT_RUNG_SPECS:
        shuffled_others = list(others)
        rng.shuffle(shuffled_others)
        eval_cats = sorted((preferred + shuffled_others)[: spec.num_categories])

        rung_eps: list[VpmtsSortEpisode] = []
        for t in range(num_trials):
            selected: dict[str, list[SortConcept]] = {}
            for cat in eval_cats:
                pool = list(held_out_by_cat[cat])
                rng.shuffle(pool)
                selected[cat] = pool[: spec.items_per_category]
            rung_eps.append(
                _make_sort_episode(
                    rung=spec.rung,
                    episode_id=f"eval_{spec.rung.value}_{t}",
                    selected_by_cat=selected,
                    items_per_category=spec.items_per_category,
                    messy=messy,
                    rng=rng,
                )
            )
        eval_rungs[spec.rung] = tuple(rung_eps)

    suite = VpmtsSortSuite(
        seed=seed,
        num_trials=num_trials,
        word_prediction_corpus=build_sorting_word_prediction_corpus(concepts),
        teach_items=teach_items,
        teach_episodes=teach_episodes,
        eval_rungs=eval_rungs,
    )
    assert_vpmts_sorting_disjoint(suite)
    return suite


def _hungarian_max_weight(weights: list[list[int]]) -> list[int]:
    """Exact O(K^3) Hungarian algorithm returning `col_for_row[i]` maximizing sum_i weights[i][col_for_row[i]]."""
    n = len(weights)
    max_w = max((val for row in weights for val in row), default=0)
    # Convert maximization to minimization over non-negative costs.
    cost = [[max_w - weights[i][j] for j in range(n)] for i in range(n)]

    u = [0] * (n + 1)
    v = [0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [10**9] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = 10**9
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    col_for_row = [0] * n
    for j in range(1, n + 1):
        if p[j] > 0:
            col_for_row[p[j] - 1] = j - 1
    return col_for_row


def _best_partition_match(
    predicted_groups: tuple[frozenset[str], ...],
    true_groups: dict[str, frozenset[str]],
) -> tuple[int, dict[str, int]]:
    """Find exact optimal 1-to-1 bijection between predicted piles and ground-truth categories."""
    categories = tuple(sorted(true_groups.keys()))
    n = len(categories)
    weights = [[len(predicted_groups[j] & true_groups[categories[i]]) for j in range(n)] for i in range(n)]
    col_for_row = _hungarian_max_weight(weights)

    per_cat: dict[str, int] = {}
    total = 0
    for i, cat in enumerate(categories):
        overlap = weights[i][col_for_row[i]]
        per_cat[cat] = overlap
        total += overlap
    return total, per_cat


def evaluate_vpmts_sorting(
    agent: VpmtsSortAgent,
    suite: VpmtsSortSuite,
    agent_name: str = "unnamed_agent",
    mastery_threshold: float = 0.80,
) -> VpmtsSortReport:
    """Evaluate unmodeled category sorting across Levels 3A, 3B, and 3C via exact bipartite matching."""
    if not (0.0 < mastery_threshold <= 1.0):
        raise ValueError("mastery_threshold must be in (0.0, 1.0]")

    rung_reports: list[VpmtsSortRungReport] = []
    grand_matched = 0
    grand_items = 0
    highest_passed: VpmtsSortRung | None = None

    for spec in VPMTS_SORT_RUNG_SPECS:
        episodes = suite.eval_rungs[spec.rung]
        total_matched = 0
        total_items = 0
        exact_trials = 0
        per_cat_correct: dict[str, int] = {}
        per_cat_total: dict[str, int] = {}

        for ep in episodes:
            raw_groups = agent.sort_items(ep)
            groups = tuple(frozenset(g) for g in raw_groups)
            expected_words = frozenset(ep.shuffled_words)

            if len(groups) != len(ep.categories):
                raise ValueError(f"Expected {len(ep.categories)} groups, got {len(groups)}")
            union: set[str] = set()
            for g in groups:
                if union & g:
                    raise ValueError("Predicted sorting groups must be mutually disjoint.")
                union.update(g)
            if frozenset(union) != expected_words:
                raise ValueError("Predicted sorting groups must partition episode.shuffled_words exactly.")

            true_groups: dict[str, frozenset[str]] = {
                cat: frozenset(w for w, c in ep.word_to_category.items() if c == cat) for cat in ep.categories
            }
            matched, per_cat = _best_partition_match(groups, true_groups)
            total_matched += matched
            total_items += len(ep.shuffled_words)
            grand_matched += matched
            grand_items += len(ep.shuffled_words)
            if matched == len(ep.shuffled_words):
                exact_trials += 1

            for cat, count in per_cat.items():
                per_cat_correct[cat] = per_cat_correct.get(cat, 0) + count
                per_cat_total[cat] = per_cat_total.get(cat, 0) + ep.items_per_category

        category_accuracy = {
            cat: per_cat_correct[cat] / per_cat_total[cat] for cat in sorted(per_cat_total.keys())
        }
        mastered_categories = sum(1 for acc in category_accuracy.values() if acc >= mastery_threshold)
        passed = passes_rung(mastered_categories, spec.num_categories)
        if passed:
            highest_passed = spec.rung

        overall_acc = total_matched / total_items if total_items else 0.0
        exact_rate = exact_trials / len(episodes) if episodes else 0.0

        rung_reports.append(
            VpmtsSortRungReport(
                rung=spec.rung,
                label=spec.label,
                target_categories=spec.num_categories,
                items_per_category=spec.items_per_category,
                mastered_categories=mastered_categories,
                passed=passed,
                overall_item_accuracy=overall_acc,
                exact_trial_rate=exact_rate,
                category_accuracy=category_accuracy,
            )
        )

    passed_rungs = sum(1 for r in rung_reports if r.passed)
    grand_acc = grand_matched / grand_items if grand_items else 0.0
    return VpmtsSortReport(
        agent_name=agent_name,
        mastery_threshold=mastery_threshold,
        passed_rungs=passed_rungs,
        total_rungs=len(rung_reports),
        highest_rung_passed=highest_passed,
        overall_item_accuracy=grand_acc,
        rungs=tuple(rung_reports),
    )


def format_vpmts_sorting_report(report: VpmtsSortReport) -> str:
    """Format a compact tabular summary of a VP-MTS Level 3A-3C sorting evaluation."""
    lines = [
        f"VP-MTS Level 3 Sorting Report — {report.agent_name} "
        f"(Passed {report.passed_rungs}/{report.total_rungs} rungs | Overall Item Acc: "
        f"{report.overall_item_accuracy * 100:.1f}%)",
        f"{'Rung':<10} {'Grid':>7} {'Mastered':>10} {'Status':>8} {'ItemAcc':>9} {'Exact':>8}",
    ]
    for r in report.rungs:
        status = "PASS" if r.passed else "FAIL"
        grid = f"{r.target_categories}x{r.items_per_category}"
        lines.append(
            f"{r.rung.value:<10} {grid:>7} {r.mastered_categories:>4}/{r.target_categories:<5} "
            f"{status:>8} {r.overall_item_accuracy * 100:8.1f}% {r.exact_trial_rate * 100:7.1f}%"
        )
    return "\n".join(lines)


class OracleSortAgent:
    """Reference upper-bound sorter (groups every word by true category without labels)."""

    def sort_items(self, episode: VpmtsSortEpisode) -> tuple[frozenset[str], ...]:
        buckets: dict[str, list[str]] = {}
        for word in episode.shuffled_words:
            buckets.setdefault(episode.word_to_category[word], []).append(word)
        return tuple(frozenset(ws) for ws in buckets.values())


class RandomSortAgent:
    """Deterministic chance-level sorter that randomly partitions words into equal groups."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def sort_items(self, episode: VpmtsSortEpisode) -> tuple[frozenset[str], ...]:
        words = list(episode.shuffled_words)
        self._rng.shuffle(words)
        k = episode.items_per_category
        return tuple(frozenset(words[i : i + k]) for i in range(0, len(words), k))


class Level3AOnlySortAgent:
    """Diagnostic sorter that masters 5x5 (Level 3A) but breaks down when categories expand (3B/3C)."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def sort_items(self, episode: VpmtsSortEpisode) -> tuple[frozenset[str], ...]:
        if episode.rung == VpmtsSortRung.LEVEL_3A:
            buckets: dict[str, list[str]] = {}
            for word in episode.shuffled_words:
                buckets.setdefault(episode.word_to_category[word], []).append(word)
            return tuple(frozenset(ws) for ws in buckets.values())
        words = list(episode.shuffled_words)
        self._rng.shuffle(words)
        k = episode.items_per_category
        return tuple(frozenset(words[i : i + k]) for i in range(0, len(words), k))
