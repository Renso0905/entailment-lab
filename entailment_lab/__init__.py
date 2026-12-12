"""Entailment Lab: benchmark suites and evaluation harnesses for minimal SLMs."""

from __future__ import annotations

from entailment_lab.vpmts import (
    VPMTS_RUNG_SPECS,
    RungReport,
    RungSpec,
    VpmtsAgent,
    VpmtsEpisode,
    VpmtsReport,
    VpmtsRung,
    VpmtsSuite,
    assert_vpmts_disjoint,
    build_vpmts_suite,
    evaluate_vpmts,
    format_vpmts_report,
)

__all__ = [
    "RungReport",
    "RungSpec",
    "VPMTS_RUNG_SPECS",
    "VpmtsAgent",
    "VpmtsEpisode",
    "VpmtsReport",
    "VpmtsRung",
    "VpmtsSuite",
    "assert_vpmts_disjoint",
    "build_vpmts_suite",
    "evaluate_vpmts",
    "format_vpmts_report",
]
