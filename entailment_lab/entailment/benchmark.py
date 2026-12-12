"""6-rung Mutual & Combinatorial Entailment generator (Levels 1-3 expanding repertoires) and guard."""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import StrEnum

from entailment_lab.entailment.relations import (
    ALL_RELATIONAL_CHAINS,
    RELATION_TO_PHRASE,
    RELATION_TO_SYMBOL,
    RelationalChain,
    RelationalFrame,
    RelationEdge,
)
from entailment_lab.vpmts.benchmark import format_choice_array


class EntailmentRung(StrEnum):
    """6-rung Mutual & Combinatorial Entailment progression across Levels 1, 2, and 3."""

    LEVEL_1_MUTUAL = "level_1_mutual"
    LEVEL_1_COMBINATORIAL = "level_1_combinatorial"
    LEVEL_2_MUTUAL = "level_2_mutual"
    LEVEL_2_COMBINATORIAL = "level_2_combinatorial"
    LEVEL_3_MUTUAL = "level_3_mutual"
    LEVEL_3_COMBINATORIAL = "level_3_combinatorial"


@dataclass(frozen=True)
class EntailmentRungSpec:
    """Exact repertoire and difficulty specification for one Entailment rung."""

    rung: EntailmentRung
    label: str
    entailment_kind: str  # "mutual" or "combinatorial"
    frames: tuple[RelationalFrame, ...]
    array_size: int
    messy: bool
    min_hops: int
    max_hops: int


LEVEL_1_FRAMES: tuple[RelationalFrame, ...] = (RelationalFrame.COORDINATION,)
LEVEL_2_FRAMES: tuple[RelationalFrame, ...] = (
    RelationalFrame.COORDINATION,
    RelationalFrame.COMPARATIVE,
    RelationalFrame.OPPOSITION,
)
LEVEL_3_FRAMES: tuple[RelationalFrame, ...] = (
    RelationalFrame.COORDINATION,
    RelationalFrame.COMPARATIVE,
    RelationalFrame.OPPOSITION,
    RelationalFrame.HIERARCHICAL,
    RelationalFrame.TEMPORAL,
)

ENTAILMENT_RUNG_SPECS: tuple[EntailmentRungSpec, ...] = (
    EntailmentRungSpec(
        rung=EntailmentRung.LEVEL_1_MUTUAL,
        label="Level 1 Mutual (Coordination reverse, clean array of 4)",
        entailment_kind="mutual",
        frames=LEVEL_1_FRAMES,
        array_size=4,
        messy=False,
        min_hops=1,
        max_hops=1,
    ),
    EntailmentRungSpec(
        rung=EntailmentRung.LEVEL_1_COMBINATORIAL,
        label="Level 1 Combinatorial (Coordination 2-hop A<->C, clean array of 4)",
        entailment_kind="combinatorial",
        frames=LEVEL_1_FRAMES,
        array_size=4,
        messy=False,
        min_hops=2,
        max_hops=2,
    ),
    EntailmentRungSpec(
        rung=EntailmentRung.LEVEL_2_MUTUAL,
        label="Level 2 Mutual (Coord + Comp + Opp reverse/inverse, messy array of 6)",
        entailment_kind="mutual",
        frames=LEVEL_2_FRAMES,
        array_size=6,
        messy=True,
        min_hops=1,
        max_hops=1,
    ),
    EntailmentRungSpec(
        rung=EntailmentRung.LEVEL_2_COMBINATORIAL,
        label="Level 2 Combinatorial (Coord + Comp + Opp 2-hop + double-opp->same, messy array of 6)",
        entailment_kind="combinatorial",
        frames=LEVEL_2_FRAMES,
        array_size=6,
        messy=True,
        min_hops=2,
        max_hops=2,
    ),
    EntailmentRungSpec(
        rung=EntailmentRung.LEVEL_3_MUTUAL,
        label="Level 3 Mutual (All 5 frames reverse/inverse, messy array of 8)",
        entailment_kind="mutual",
        frames=LEVEL_3_FRAMES,
        array_size=8,
        messy=True,
        min_hops=1,
        max_hops=1,
    ),
    EntailmentRungSpec(
        rung=EntailmentRung.LEVEL_3_COMBINATORIAL,
        label="Level 3 Combinatorial (All 5 frames 2-hop & 3-hop chains, messy array of 8)",
        entailment_kind="combinatorial",
        frames=LEVEL_3_FRAMES,
        array_size=8,
        messy=True,
        min_hops=2,
        max_hops=3,
    ),
)


@dataclass(frozen=True)
class EntailmentEpisode:
    """One model-agnostic plain-text Mutual or Combinatorial Entailment choice trial."""

    rung: EntailmentRung
    entailment_kind: str  # "mutual" or "combinatorial"
    frame: RelationalFrame
    chain_id: str
    item_id: str
    sample_word: str
    relation: str
    relation_symbol: str
    relation_phrase: str
    target_word: str
    hop_distance: int
    choices: tuple[str, ...]
    target_index: int
    trap_index: int | None
    messy: bool
    prompt: str


@dataclass(frozen=True)
class EntailmentSuite:
    """Complete Mutual & Combinatorial Entailment bundle across Levels 1, 2, and 3."""

    seed: int
    trials_per_edge: int
    word_prediction_corpus: tuple[str, ...]
    train_premises: tuple[RelationEdge, ...]
    met_warmup_chain_ids: frozenset[str]
    teach_episodes: tuple[EntailmentEpisode, ...]
    eval_rungs: dict[EntailmentRung, tuple[EntailmentEpisode, ...]]


def _format_entailment_prompt(
    entailment_kind: str,
    frame: RelationalFrame,
    relation_display: str,
    sample_word: str,
    formatted_array: str,
) -> str:
    kind_label = "MUTUAL ENTAILMENT" if entailment_kind == "mutual" else "COMBINATORIAL ENTAILMENT"
    return (
        f"TASK: {kind_label}\n"
        f"FRAME: {frame.value.upper()}\n"
        f"RELATION: {relation_display}\n"
        f"SAMPLE: {sample_word}\n"
        f"ARRAY:\n{formatted_array}\n"
        "ANSWER:"
    )


def _build_episode(
    *,
    rung: EntailmentRung,
    entailment_kind: str,
    edge: RelationEdge,
    chain: RelationalChain,
    active_chains: tuple[RelationalChain, ...],
    array_size: int,
    messy: bool,
    use_symbols: bool,
    rng: random.Random,
) -> EntailmentEpisode:
    chain_nodes = set(chain.nodes)
    used: set[str] = {edge.target}
    tagged: list[tuple[str, str]] = [(edge.target, "target")]

    # Include relation-confusion trap (e.g., middle opposite node "small" for big SAME_AS large).
    if edge.trap_word is not None and edge.trap_word not in used:
        tagged.append((edge.trap_word, "trap"))
        used.add(edge.trap_word)

    # Same-role distractors from OTHER chains (anti-role-elimination guard ported from gen-lab).
    target_pos = chain.nodes.index(edge.target)
    same_role_pool: list[str] = []
    other_pool: list[str] = []
    for other in active_chains:
        if other.chain_id == chain.chain_id:
            continue
        for idx, node in enumerate(other.nodes):
            if node in chain_nodes or node in used:
                continue
            if other.frame == chain.frame and idx == min(target_pos, len(other.nodes) - 1):
                same_role_pool.append(node)
            else:
                other_pool.append(node)

    rng.shuffle(same_role_pool)
    rng.shuffle(other_pool)

    need = array_size - len(tagged)
    # Include at least 2 same-role distractors when available so role-elimination fails.
    take_same = min(max(2, need // 2), len(same_role_pool), need)
    for w in same_role_pool[:take_same]:
        if w not in used:
            tagged.append((w, "same_role"))
            used.add(w)

    remaining_pool = same_role_pool[take_same:] + other_pool
    for w in remaining_pool:
        if len(tagged) >= array_size:
            break
        if w not in used:
            tagged.append((w, "unrelated"))
            used.add(w)

    if len(tagged) != array_size:
        raise ValueError(f"Expected {array_size} choices for {rung} / {edge.chain_id}, got {len(tagged)}")

    rng.shuffle(tagged)
    choices = tuple(w for w, _ in tagged)
    target_index = next(i for i, (_, tag) in enumerate(tagged) if tag == "target")
    trap_indices = [i for i, (_, tag) in enumerate(tagged) if tag == "trap"]
    trap_index = trap_indices[0] if trap_indices else None

    rel_symbol = RELATION_TO_SYMBOL[edge.relation]
    rel_phrase = RELATION_TO_PHRASE[edge.relation]
    rel_display = rel_symbol if use_symbols else rel_phrase
    formatted_array = format_choice_array(choices, messy=messy, rng=rng)
    prompt = _format_entailment_prompt(entailment_kind, edge.frame, rel_display, edge.sample, formatted_array)

    return EntailmentEpisode(
        rung=rung,
        entailment_kind=entailment_kind,
        frame=edge.frame,
        chain_id=edge.chain_id,
        item_id=f"{edge.chain_id}__{edge.sample}__{edge.relation}__{edge.target}",
        sample_word=edge.sample,
        relation=edge.relation,
        relation_symbol=rel_symbol,
        relation_phrase=rel_phrase,
        target_word=edge.target,
        hop_distance=edge.hop_distance,
        choices=choices,
        target_index=target_index,
        trap_index=trap_index,
        messy=messy,
        prompt=prompt,
    )


def assert_entailment_disjoint(suite: EntailmentSuite) -> None:
    """Verify strict zero-leakage: no held-out derived conclusion appears in training premises, corpus, or teaching."""
    trained_triples = {(e.sample, e.relation, e.target) for e in suite.train_premises}
    teach_triples = {(ep.sample_word, ep.relation, ep.target_word) for ep in suite.teach_episodes}
    corpus_set = set(suite.word_prediction_corpus)

    for rung, episodes in suite.eval_rungs.items():
        for ep in episodes:
            if ep.chain_id in suite.met_warmup_chain_ids:
                raise AssertionError(f"MET warm-up chain '{ep.chain_id}' leaked into {rung.value} eval!")
            triple = (ep.sample_word, ep.relation, ep.target_word)
            if triple in trained_triples:
                raise AssertionError(f"Trained premise {triple} leaked into {rung.value} eval!")
            if triple in teach_triples:
                raise AssertionError(f"Teaching episode {triple} leaked into {rung.value} eval!")
            derived_sent = RelationEdge(
                sample=ep.sample_word,
                relation=ep.relation,
                target=ep.target_word,
                frame=ep.frame,
                chain_id=ep.chain_id,
                hop_distance=ep.hop_distance,
                is_derived=True,
            ).to_sentence()
            if derived_sent in corpus_set:
                raise AssertionError(f"Derived conclusion sentence '{derived_sent}' leaked into corpus!")


def build_entailment_suite(
    seed: int = 42,
    trials_per_edge: int = 3,
    use_symbols: bool = False,
    chains: tuple[RelationalChain, ...] = ALL_RELATIONAL_CHAINS,
) -> EntailmentSuite:
    """Build deterministic 6-rung Mutual & Combinatorial Entailment suite (Levels 1-3 expanding repertoires)."""
    if trials_per_edge < 1:
        raise ValueError("trials_per_edge must be >= 1")

    rng = random.Random(seed)
    chain_by_id = {c.chain_id: c for c in chains}
    met_ids = frozenset(c.chain_id for c in chains if c.is_met_warmup)

    # Training premises:
    # - Option A MET warm-up chains: ALL directions (forward, mutual inverse, combinatorial) to teach each frame.
    # - Held-out chains: STRICTLY forward adjacent premises ONLY (zero derived conclusions!).
    train_premises: list[RelationEdge] = []
    for chain in chains:
        if chain.is_met_warmup:
            train_premises.extend(chain.all_met_edges())
        else:
            train_premises.extend(chain.forward_premises())

    # Brief teaching episodes strictly from `train_premises` (clean arrays of 4).
    teach_episodes: list[EntailmentEpisode] = []
    for edge in train_premises:
        chain = chain_by_id[edge.chain_id]
        kind = "combinatorial" if edge.hop_distance >= 2 else "mutual"
        rung = EntailmentRung.LEVEL_1_COMBINATORIAL if kind == "combinatorial" else EntailmentRung.LEVEL_1_MUTUAL
        teach_episodes.append(
            _build_episode(
                rung=rung,
                entailment_kind=kind,
                edge=edge,
                chain=chain,
                active_chains=chains,
                array_size=4,
                messy=False,
                use_symbols=use_symbols,
                rng=rng,
            )
        )

    # Build all 6 evaluation rungs strictly from held-out chains' NEVER-TRAINED derived conclusions!
    eval_rungs: dict[EntailmentRung, tuple[EntailmentEpisode, ...]] = {}
    for spec in ENTAILMENT_RUNG_SPECS:
        frame_set = set(spec.frames)
        active_chains = tuple(c for c in chains if c.frame in frame_set)
        held_out_chains = tuple(c for c in active_chains if not c.is_met_warmup)

        rung_eps: list[EntailmentEpisode] = []
        for chain in held_out_chains:
            derived = chain.mutual_derived() if spec.entailment_kind == "mutual" else chain.combinatorial_derived()
            for edge in derived:
                for _ in range(trials_per_edge):
                    rung_eps.append(
                        _build_episode(
                            rung=spec.rung,
                            entailment_kind=spec.entailment_kind,
                            edge=edge,
                            chain=chain,
                            active_chains=active_chains,
                            array_size=spec.array_size,
                            messy=spec.messy,
                            use_symbols=use_symbols,
                            rng=rng,
                        )
                    )
        rng.shuffle(rung_eps)
        eval_rungs[spec.rung] = tuple(rung_eps)

    corpus = tuple(edge.to_sentence() for edge in train_premises)
    suite = EntailmentSuite(
        seed=seed,
        trials_per_edge=trials_per_edge,
        word_prediction_corpus=corpus,
        train_premises=tuple(train_premises),
        met_warmup_chain_ids=met_ids,
        teach_episodes=tuple(teach_episodes),
        eval_rungs=eval_rungs,
    )
    assert_entailment_disjoint(suite)
    return suite
