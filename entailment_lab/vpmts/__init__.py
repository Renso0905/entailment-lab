"""VB-MAPP VP-MTS (Matching-to-Sample) 6-rung benchmark package."""

from __future__ import annotations

from entailment_lab.vpmts.benchmark import (
    VPMTS_RUNG_SPECS,
    RungSpec,
    VpmtsEpisode,
    VpmtsRung,
    VpmtsSuite,
    assert_vpmts_disjoint,
    build_vpmts_suite,
    format_choice_array,
)
from entailment_lab.vpmts.items import (
    VPMTS_ITEMS,
    MatchItem,
    build_word_prediction_corpus,
)
from entailment_lab.vpmts.scorer import (
    AlwaysNonIdenticalTrapAgent,
    IdenticalOnlyAgent,
    OracleAgent,
    RandomAgent,
    RungReport,
    VpmtsAgent,
    VpmtsReport,
    evaluate_vpmts,
    format_vpmts_report,
)

__all__ = [
    "AlwaysNonIdenticalTrapAgent",
    "IdenticalOnlyAgent",
    "MatchItem",
    "OracleAgent",
    "RandomAgent",
    "RungReport",
    "RungSpec",
    "VPMTS_ITEMS",
    "VPMTS_RUNG_SPECS",
    "VpmtsAgent",
    "VpmtsEpisode",
    "VpmtsReport",
    "VpmtsRung",
    "VpmtsSuite",
    "assert_vpmts_disjoint",
    "build_vpmts_suite",
    "build_word_prediction_corpus",
    "evaluate_vpmts",
    "format_choice_array",
    "format_vpmts_report",
]
