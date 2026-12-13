"""Comprehensive tests for 6-rung Mutual & Combinatorial Entailment (Levels 1-3 expanding repertoires)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from entailment_lab.entailment import (
    ALL_RELATIONAL_CHAINS,
    ENTAILMENT_RUNG_SPECS,
    LEVEL_1_FRAMES,
    LEVEL_2_FRAMES,
    LEVEL_3_FRAMES,
    RELATION_TO_PHRASE,
    RELATION_TO_SYMBOL,
    SYMBOL_COORDINATION_CHAINS,
    CoordinationOnlyAgent,
    EntailmentOracleAgent,
    EntailmentRandomAgent,
    EntailmentRung,
    MutualOnlyAgent,
    OppositionTrapAgent,
    RelationalFrame,
    assert_entailment_disjoint,
    build_entailment_suite,
    evaluate_entailment,
    format_entailment_report,
)


def test_real_word_relational_chains_uniqueness_and_met_splits() -> None:
    assert len(ALL_RELATIONAL_CHAINS) == 64
    assert len(SYMBOL_COORDINATION_CHAINS) == 10
    all_words = [node for chain in ALL_RELATIONAL_CHAINS for node in chain.nodes]
    assert len(all_words) == len(set(all_words)), "Duplicate node word across relational chains!"

    # Every relational symbol used across Levels 1-3 is grounded in Level 1 SYMBOL_COORDINATION_CHAINS.
    grounded_symbols = {c.nodes[0] for c in SYMBOL_COORDINATION_CHAINS}
    assert grounded_symbols == set(RELATION_TO_SYMBOL.values())

    # Every frame has >= 2 MET warm-up chains and >= 8 held-out one-way chains.
    for frame in RelationalFrame:
        frame_chains = [c for c in ALL_RELATIONAL_CHAINS if c.frame == frame]
        met = [c for c in frame_chains if c.is_met_warmup]
        held = [c for c in frame_chains if not c.is_met_warmup]
        assert len(met) >= 2, f"Need >= 2 MET warm-up chains for {frame}"
        assert len(held) >= 8, f"Need >= 8 held-out chains for {frame}"

    # Level 3 Hierarchical and Temporal chains use 4-node (3-hop) real-word chains.
    for frame in (RelationalFrame.HIERARCHICAL, RelationalFrame.TEMPORAL):
        for chain in (c for c in ALL_RELATIONAL_CHAINS if c.frame == frame):
            assert len(chain.nodes) == 4
            assert any(e.hop_distance == 3 for e in chain.combinatorial_derived())


def test_entailment_six_rungs_expanding_repertoires_and_structure() -> None:
    suite = build_entailment_suite(seed=42, trials_per_edge=3)
    assert len(ENTAILMENT_RUNG_SPECS) == 6
    assert len(suite.word_prediction_corpus) == len(suite.train_premises)

    expected = {
        EntailmentRung.LEVEL_1_MUTUAL: (set(LEVEL_1_FRAMES), 4, False, {1}),
        EntailmentRung.LEVEL_1_COMBINATORIAL: (set(LEVEL_1_FRAMES), 4, False, {2}),
        EntailmentRung.LEVEL_2_MUTUAL: (set(LEVEL_2_FRAMES), 6, True, {1}),
        EntailmentRung.LEVEL_2_COMBINATORIAL: (set(LEVEL_2_FRAMES), 6, True, {2}),
        EntailmentRung.LEVEL_3_MUTUAL: (set(LEVEL_3_FRAMES), 8, True, {1}),
        EntailmentRung.LEVEL_3_COMBINATORIAL: (set(LEVEL_3_FRAMES), 8, True, {2, 3}),
    }

    for spec in ENTAILMENT_RUNG_SPECS:
        frames, arr_sz, messy, hops = expected[spec.rung]
        eps = suite.eval_rungs[spec.rung]
        assert len(eps) > 0
        assert {ep.frame for ep in eps} == frames
        assert {ep.hop_distance for ep in eps} == hops

        target_positions: set[int] = set()
        for ep in eps:
            assert len(ep.choices) == arr_sz
            assert len(set(ep.choices)) == arr_sz
            assert ep.choices[ep.target_index] == ep.target_word
            assert ep.messy is messy
            target_positions.add(ep.target_index)

            # Opposition combinatorial derivations (A OPPOSITE B, B OPPOSITE C => A SAME_AS C)
            # must carry the middle opposite node as a trap distractor.
            if ep.frame == RelationalFrame.OPPOSITION and ep.entailment_kind == "combinatorial":
                assert ep.relation == "SAME_AS"
                assert ep.trap_index is not None
                assert ep.trap_index != ep.target_index

        assert len(target_positions) >= min(arr_sz, 4)

    # Prompts default to plain-English relation phrases (no ALL_CAPS_SNAKE) and support
    # Level-1-grounded symbols via use_symbols=True.
    phrase_ep = suite.eval_rungs[EntailmentRung.LEVEL_2_MUTUAL][0]
    assert f"RELATION: {RELATION_TO_PHRASE[phrase_ep.relation]}" in phrase_ep.prompt

    sym_suite = build_entailment_suite(seed=42, trials_per_edge=3, use_symbols=True)
    sym_ep = sym_suite.eval_rungs[EntailmentRung.LEVEL_2_MUTUAL][0]
    assert f"RELATION: {RELATION_TO_SYMBOL[sym_ep.relation]}" in sym_ep.prompt

    # Level 1 Mutual & Combinatorial include held-out relational-symbol <-> word derivations.
    l1_mut_chains = {ep.chain_id for ep in suite.eval_rungs[EntailmentRung.LEVEL_1_MUTUAL]}
    assert any(cid.startswith("coord_sym_") for cid in l1_mut_chains)
    l1_comb_chains = {ep.chain_id for ep in suite.eval_rungs[EntailmentRung.LEVEL_1_COMBINATORIAL]}
    assert any(cid.startswith("coord_sym_") for cid in l1_comb_chains)


def test_entailment_zero_leakage_disjointness_guard() -> None:
    suite = build_entailment_suite(seed=13, trials_per_edge=3)
    assert_entailment_disjoint(suite)

    # Negative test 1: injecting a MET warm-up chain into eval must fail.
    met_id = next(iter(suite.met_warmup_chain_ids))
    leaked_ep = replace(suite.eval_rungs[EntailmentRung.LEVEL_1_MUTUAL][0], chain_id=met_id)
    leaked_rungs = dict(suite.eval_rungs)
    leaked_rungs[EntailmentRung.LEVEL_1_MUTUAL] = (leaked_ep, *suite.eval_rungs[EntailmentRung.LEVEL_1_MUTUAL][1:])
    with pytest.raises(AssertionError, match="MET warm-up chain"):
        assert_entailment_disjoint(replace(suite, eval_rungs=leaked_rungs))

    # Negative test 2: leaking a derived conclusion sentence into word_prediction_corpus must fail.
    sample_eval = suite.eval_rungs[EntailmentRung.LEVEL_3_COMBINATORIAL][0]
    leaked_sent = replace(
        suite.train_premises[0],
        sample=sample_eval.sample_word,
        relation=sample_eval.relation,
        target=sample_eval.target_word,
    ).to_sentence()
    leaked_corpus_suite = replace(suite, word_prediction_corpus=(*suite.word_prediction_corpus, leaked_sent))
    with pytest.raises(AssertionError, match="leaked into corpus"):
        assert_entailment_disjoint(leaked_corpus_suite)


def test_entailment_mastery_scoring_and_diagnostic_agents() -> None:
    suite = build_entailment_suite(seed=99, trials_per_edge=3)

    oracle = evaluate_entailment(EntailmentOracleAgent(), suite, agent_name="oracle")
    assert oracle.passed_rungs == 6
    assert oracle.highest_rung_passed == EntailmentRung.LEVEL_3_COMBINATORIAL
    assert oracle.overall_trial_accuracy == pytest.approx(1.0)
    l3c = {r.rung: r for r in oracle.rungs}[EntailmentRung.LEVEL_3_COMBINATORIAL]
    assert set(l3c.accuracy_by_frame.keys()) == set(LEVEL_3_FRAMES)
    assert set(l3c.accuracy_by_hop.keys()) == {2, 3}

    rand = evaluate_entailment(EntailmentRandomAgent(seed=123), suite, agent_name="random")
    assert rand.passed_rungs == 0
    assert rand.highest_rung_passed is None
    assert rand.overall_trial_accuracy < 0.30

    mutual_only = evaluate_entailment(MutualOnlyAgent(seed=456), suite, agent_name="mutual_only")
    assert mutual_only.passed_rungs == 3
    m_by_rung = {r.rung: r for r in mutual_only.rungs}
    assert m_by_rung[EntailmentRung.LEVEL_1_MUTUAL].passed
    assert m_by_rung[EntailmentRung.LEVEL_2_MUTUAL].passed
    assert m_by_rung[EntailmentRung.LEVEL_3_MUTUAL].passed
    assert not m_by_rung[EntailmentRung.LEVEL_1_COMBINATORIAL].passed
    assert not m_by_rung[EntailmentRung.LEVEL_2_COMBINATORIAL].passed
    assert not m_by_rung[EntailmentRung.LEVEL_3_COMBINATORIAL].passed

    coord_only = evaluate_entailment(CoordinationOnlyAgent(seed=789), suite, agent_name="coord_only")
    assert coord_only.passed_rungs == 2
    assert coord_only.highest_rung_passed == EntailmentRung.LEVEL_1_COMBINATORIAL

    trap_agent = evaluate_entailment(OppositionTrapAgent(), suite, agent_name="opp_trap")
    t_by_rung = {r.rung: r for r in trap_agent.rungs}
    assert not t_by_rung[EntailmentRung.LEVEL_2_COMBINATORIAL].passed
    assert t_by_rung[EntailmentRung.LEVEL_2_COMBINATORIAL].trap_error_rate == pytest.approx(1.0)
    # The same opposition traps account for a smaller share of the expanded Level 3 repertoire.
    level_3 = t_by_rung[EntailmentRung.LEVEL_3_COMBINATORIAL]
    assert (level_3.mastered_items, level_3.evaluated_items) == (122, 138)
    assert level_3.passed
    assert t_by_rung[EntailmentRung.LEVEL_3_COMBINATORIAL].trap_error_rate == pytest.approx(1.0)

    summary = format_entailment_report(oracle)
    assert "Entailment Report — oracle" in summary
    assert "level_1_mutual" in summary
    assert "level_3_combinatorial" in summary
