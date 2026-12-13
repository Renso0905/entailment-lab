"""Model-agnostic VB-MAPP VP-MTS mastery scorer and reference test agents."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Protocol

from entailment_lab.mastery import RUNG_MASTERY_THRESHOLD, passes_rung
from entailment_lab.vpmts.benchmark import (
    VPMTS_RUNG_SPECS,
    VpmtsEpisode,
    VpmtsRung,
    VpmtsSuite,
)


class VpmtsAgent(Protocol):
    """Minimal model-agnostic interface any SLM or baseline implements for VP-MTS scoring."""

    def select_choice(self, episode: VpmtsEpisode) -> int:
        """Return the chosen 0-based index into `episode.choices`."""


@dataclass(frozen=True)
class RungReport:
    """Mastery and diagnostic breakdown for a single VP-MTS rung."""

    rung: VpmtsRung
    label: str
    target_items: int
    evaluated_items: int
    mastered_items: int
    passed: bool
    trial_accuracy: float
    item_mastery_rate: float
    similar_error_rate: float | None
    identical_trap_error_rate: float | None


@dataclass(frozen=True)
class VpmtsReport:
    """Complete 6-rung VB-MAPP VP-MTS evaluation report."""

    agent_name: str
    mastery_threshold: float
    passed_rungs: int
    total_rungs: int
    highest_rung_passed: VpmtsRung | None
    overall_trial_accuracy: float
    rungs: tuple[RungReport, ...]
    rung_mastery_threshold: float = RUNG_MASTERY_THRESHOLD


def evaluate_vpmts(
    agent: VpmtsAgent,
    suite: VpmtsSuite,
    agent_name: str = "unnamed_agent",
    mastery_threshold: float = 0.80,
) -> VpmtsReport:
    """Evaluate any model-agnostic `VpmtsAgent` across all 6 VP-MTS rungs."""
    if not (0.0 < mastery_threshold <= 1.0):
        raise ValueError("mastery_threshold must be in (0.0, 1.0]")

    rung_reports: list[RungReport] = []
    total_correct = 0
    total_trials = 0
    highest_passed: VpmtsRung | None = None

    for spec in VPMTS_RUNG_SPECS:
        episodes = suite.eval_rungs[spec.rung]
        per_item_hits: dict[str, list[int]] = {}
        rung_correct = 0
        rung_errors = 0
        similar_errors = 0
        has_similar_trials = False
        trap_errors = 0
        has_trap_trials = False

        for ep in episodes:
            pred = int(agent.select_choice(ep))
            if not (0 <= pred < len(ep.choices)):
                raise ValueError(f"Agent returned out-of-range choice index {pred} for array size {len(ep.choices)}")
            correct = int(pred == ep.target_index)
            per_item_hits.setdefault(ep.item_id, []).append(correct)
            rung_correct += correct
            total_correct += correct
            total_trials += 1

            if ep.similar_indices:
                has_similar_trials = True
            if ep.identical_trap_index is not None:
                has_trap_trials = True

            if not correct:
                rung_errors += 1
                if pred in ep.similar_indices:
                    similar_errors += 1
                if ep.identical_trap_index is not None and pred == ep.identical_trap_index:
                    trap_errors += 1

        evaluated_items = len(per_item_hits)
        mastered_items = sum(
            1 for hits in per_item_hits.values() if (sum(hits) / len(hits)) >= mastery_threshold
        )
        passed = passes_rung(mastered_items, spec.target_items)
        if passed:
            highest_passed = spec.rung

        trial_acc = rung_correct / len(episodes) if episodes else 0.0
        item_rate = mastered_items / evaluated_items if evaluated_items else 0.0
        sim_err_rate = (similar_errors / rung_errors) if (has_similar_trials and rung_errors > 0) else (
            0.0 if has_similar_trials else None
        )
        trap_err_rate = (trap_errors / rung_errors) if (has_trap_trials and rung_errors > 0) else (
            0.0 if has_trap_trials else None
        )

        rung_reports.append(
            RungReport(
                rung=spec.rung,
                label=spec.label,
                target_items=spec.target_items,
                evaluated_items=evaluated_items,
                mastered_items=mastered_items,
                passed=passed,
                trial_accuracy=trial_acc,
                item_mastery_rate=item_rate,
                similar_error_rate=sim_err_rate,
                identical_trap_error_rate=trap_err_rate,
            )
        )

    passed_rungs = sum(1 for r in rung_reports if r.passed)
    overall_acc = total_correct / total_trials if total_trials else 0.0
    return VpmtsReport(
        agent_name=agent_name,
        mastery_threshold=mastery_threshold,
        passed_rungs=passed_rungs,
        total_rungs=len(rung_reports),
        highest_rung_passed=highest_passed,
        overall_trial_accuracy=overall_acc,
        rungs=tuple(rung_reports),
    )


def format_vpmts_report(report: VpmtsReport) -> str:
    """Format a compact tabular summary of a VP-MTS evaluation run."""
    lines = [
        f"VP-MTS Report — {report.agent_name} "
        f"(Passed {report.passed_rungs}/{report.total_rungs} rungs | Overall Trial Acc: "
        f"{report.overall_trial_accuracy * 100:.1f}%)",
        f"{'Rung':<10} {'Mastered':>10} {'Status':>8} {'TrialAcc':>9} {'TrapErr':>9} {'SimErr':>9}",
    ]
    for r in report.rungs:
        status = "PASS" if r.passed else "FAIL"
        trap_str = (
            f"{r.identical_trap_error_rate * 100:6.1f}%"
            if r.identical_trap_error_rate is not None
            else "    n/a"
        )
        sim_str = f"{r.similar_error_rate * 100:6.1f}%" if r.similar_error_rate is not None else "    n/a"
        lines.append(
            f"{r.rung.value:<10} {r.mastered_items:>4}/{r.target_items:<5} {status:>8} "
            f"{r.trial_accuracy * 100:8.1f}% {trap_str:>9} {sim_str:>9}"
        )
    return "\n".join(lines)


class OracleAgent:
    """Reference upper-bound agent for harness verification (always picks target_index)."""

    def select_choice(self, episode: VpmtsEpisode) -> int:
        return episode.target_index


class RandomAgent:
    """Deterministic chance-level baseline for harness verification."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_choice(self, episode: VpmtsEpisode) -> int:
        return self._rng.randrange(len(episode.choices))


class IdenticalOnlyAgent:
    """Baseline that matches identical strings accurately but guesses on non-identical trials."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_choice(self, episode: VpmtsEpisode) -> int:
        for idx, word in enumerate(episode.choices):
            if word == episode.sample_word:
                return idx
        return self._rng.randrange(len(episode.choices))


class AlwaysNonIdenticalTrapAgent:
    """Diagnostic agent that falls for the non-identical associate trap during Identical Matching."""

    def select_choice(self, episode: VpmtsEpisode) -> int:
        if episode.identical_trap_index is not None:
            return episode.identical_trap_index
        return episode.target_index
