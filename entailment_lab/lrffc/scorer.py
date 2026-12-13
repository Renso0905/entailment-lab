"""Model-agnostic VB-MAPP LRFFC (Levels 2A-3F) mastery scorer and reference test agents."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Protocol

from entailment_lab.lrffc.benchmark import (
    LRFFC_RUNG_SPECS,
    LrffcEpisode,
    LrffcFormatMode,
    LrffcRung,
    LrffcSuite,
    PresentationStyle,
)
from entailment_lab.lrffc.items import FfcType
from entailment_lab.mastery import RUNG_MASTERY_THRESHOLD, passes_rung


class LrffcAgent(Protocol):
    """Minimal model-agnostic interface any SLM or baseline implements for LRFFC scoring."""

    def select_choice(self, episode: LrffcEpisode) -> int:
        """Return the chosen 0-based index into `episode.choices`."""


@dataclass(frozen=True)
class LrffcRungReport:
    """Mastery and Function/Feature/Class diagnostic breakdown for a single LRFFC rung."""

    rung: LrffcRung
    label: str
    target_items: int
    evaluated_items: int
    mastered_items: int
    passed: bool
    trial_accuracy: float
    item_mastery_rate: float
    accuracy_by_ffc: dict[FfcType, float]
    accuracy_by_presentation: dict[PresentationStyle, float]
    similar_error_rate: float | None = None
    partial_match_error_rate: float | None = None


@dataclass(frozen=True)
class LrffcReport:
    """Complete 9-rung VB-MAPP LRFFC (Levels 2A-2D & 3A-3F) evaluation report."""

    agent_name: str
    format_mode: LrffcFormatMode
    mastery_threshold: float
    passed_rungs: int
    total_rungs: int
    highest_rung_passed: LrffcRung | None
    overall_trial_accuracy: float
    rungs: tuple[LrffcRungReport, ...]
    rung_mastery_threshold: float = RUNG_MASTERY_THRESHOLD


def evaluate_lrffc(
    agent: LrffcAgent,
    suite: LrffcSuite,
    agent_name: str = "unnamed_agent",
    mastery_threshold: float = 0.80,
) -> LrffcReport:
    """Evaluate any model-agnostic `LrffcAgent` across all 9 VB-MAPP LRFFC rungs."""
    if not (0.0 < mastery_threshold <= 1.0):
        raise ValueError("mastery_threshold must be in (0.0, 1.0]")

    rung_reports: list[LrffcRungReport] = []
    total_correct = 0
    total_trials = 0
    highest_passed: LrffcRung | None = None

    for spec in LRFFC_RUNG_SPECS:
        episodes = suite.eval_rungs[spec.rung]
        per_item_cues: dict[str, dict[str, list[int]]] = {}
        ffc_hits: dict[FfcType, list[int]] = {}
        pres_hits: dict[PresentationStyle, list[int]] = {}
        rung_correct = 0
        rung_errors = 0
        similar_errors = 0
        has_similar = False
        partial_errors = 0
        has_partial = False

        for ep in episodes:
            pred = int(agent.select_choice(ep))
            if not (0 <= pred < len(ep.choices)):
                raise ValueError(
                    f"Agent returned out-of-range choice index {pred} for array size {len(ep.choices)}"
                )
            correct = int(pred == ep.target_index)
            per_item_cues.setdefault(ep.item_id, {}).setdefault(ep.cue_id, []).append(correct)
            ffc_hits.setdefault(ep.ffc_type, []).append(correct)
            pres_hits.setdefault(ep.presentation, []).append(correct)
            rung_correct += correct
            total_correct += correct
            total_trials += 1

            if ep.similar_indices:
                has_similar = True
            if ep.partial_match_indices:
                has_partial = True

            if not correct:
                rung_errors += 1
                if pred in ep.similar_indices:
                    similar_errors += 1
                if pred in ep.partial_match_indices:
                    partial_errors += 1

        evaluated_items = len(per_item_cues)
        mastered_items = sum(
            1
            for cue_map in per_item_cues.values()
            if len(cue_map) >= spec.cues_per_item
            and all((sum(hits) / len(hits)) >= mastery_threshold for hits in cue_map.values())
        )
        passed = passes_rung(mastered_items, spec.target_items)
        if passed:
            highest_passed = spec.rung

        trial_acc = rung_correct / len(episodes) if episodes else 0.0
        item_rate = mastered_items / evaluated_items if evaluated_items else 0.0
        accuracy_by_ffc = {ffc: sum(hits) / len(hits) for ffc, hits in ffc_hits.items()}
        accuracy_by_presentation = {style: sum(hits) / len(hits) for style, hits in pres_hits.items()}
        sim_err_rate = (similar_errors / rung_errors) if (has_similar and rung_errors > 0) else (
            0.0 if has_similar else None
        )
        part_err_rate = (partial_errors / rung_errors) if (has_partial and rung_errors > 0) else (
            0.0 if has_partial else None
        )

        rung_reports.append(
            LrffcRungReport(
                rung=spec.rung,
                label=spec.label,
                target_items=spec.target_items,
                evaluated_items=evaluated_items,
                mastered_items=mastered_items,
                passed=passed,
                trial_accuracy=trial_acc,
                item_mastery_rate=item_rate,
                accuracy_by_ffc=accuracy_by_ffc,
                accuracy_by_presentation=accuracy_by_presentation,
                similar_error_rate=sim_err_rate,
                partial_match_error_rate=part_err_rate,
            )
        )

    passed_rungs = sum(1 for r in rung_reports if r.passed)
    overall_acc = total_correct / total_trials if total_trials else 0.0
    return LrffcReport(
        agent_name=agent_name,
        format_mode=suite.format_mode,
        mastery_threshold=mastery_threshold,
        passed_rungs=passed_rungs,
        total_rungs=len(rung_reports),
        highest_rung_passed=highest_passed,
        overall_trial_accuracy=overall_acc,
        rungs=tuple(rung_reports),
    )


def _fmt_opt_pct(val: float | None) -> str:
    return f"{val * 100:6.1f}%" if val is not None else "    n/a"


def format_lrffc_report(report: LrffcReport) -> str:
    """Format a compact tabular summary of an LRFFC evaluation run."""
    lines = [
        f"LRFFC Report — {report.agent_name} [{report.format_mode.value}] "
        f"(Passed {report.passed_rungs}/{report.total_rungs} rungs | Overall Trial Acc: "
        f"{report.overall_trial_accuracy * 100:.1f}%)",
        f"{'Rung':<10} {'Mastered':>11} {'Status':>8} {'TrialAcc':>9} {'SimErr':>9} {'PartErr':>9}",
    ]
    for r in report.rungs:
        status = "PASS" if r.passed else "FAIL"
        sim_str = _fmt_opt_pct(r.similar_error_rate)
        part_str = _fmt_opt_pct(r.partial_match_error_rate)
        lines.append(
            f"{r.rung.value:<10} {r.mastered_items:>4}/{r.target_items:<6} {status:>8} "
            f"{r.trial_accuracy * 100:8.1f}% {sim_str:>9} {part_str:>9}"
        )
    return "\n".join(lines)


class LrffcOracleAgent:
    """Reference upper-bound agent for harness verification (always picks target_index)."""

    def select_choice(self, episode: LrffcEpisode) -> int:
        return episode.target_index


class LrffcRandomAgent:
    """Deterministic chance-level baseline for harness verification."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_choice(self, episode: LrffcEpisode) -> int:
        return self._rng.randrange(len(episode.choices))


class FoodDrinkOnlyAgent:
    """Diagnostic agent that masters Level 2A food/drink fill-ins but guesses on broader LRFFC cues."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_choice(self, episode: LrffcEpisode) -> int:
        if episode.cue_id == "consumable":
            return episode.target_index
        return self._rng.randrange(len(episode.choices))


class ClassOnlyAgent:
    """Diagnostic agent that knows Class cues only, exposing failure on Level 2D/3E multi-cue mastery."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_choice(self, episode: LrffcEpisode) -> int:
        if episode.ffc_type == FfcType.CLASS:
            return episode.target_index
        return self._rng.randrange(len(episode.choices))


class PartialLureTrapAgent:
    """Diagnostic agent that falls for similar lures (3A) and partial-match/sibling lures (3B/3C/3E)."""

    def select_choice(self, episode: LrffcEpisode) -> int:
        if episode.similar_indices:
            return episode.similar_indices[0]
        if episode.partial_match_indices:
            return episode.partial_match_indices[0]
        return episode.target_index
