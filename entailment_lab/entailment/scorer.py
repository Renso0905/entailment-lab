"""Model-agnostic Mutual & Combinatorial Entailment mastery scorer and reference agents."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Protocol

from entailment_lab.entailment.benchmark import (
    ENTAILMENT_RUNG_SPECS,
    EntailmentEpisode,
    EntailmentRung,
    EntailmentSuite,
)
from entailment_lab.entailment.relations import RelationalFrame
from entailment_lab.mastery import RUNG_MASTERY_THRESHOLD, passes_rung


class EntailmentAgent(Protocol):
    """Minimal model-agnostic interface any SLM implements for Entailment scoring."""

    def select_choice(self, episode: EntailmentEpisode) -> int:
        """Return the chosen 0-based index into `episode.choices`."""


@dataclass(frozen=True)
class EntailmentRungReport:
    """Mastery and frame/hop diagnostic breakdown for one Entailment rung."""

    rung: EntailmentRung
    label: str
    entailment_kind: str
    evaluated_items: int
    mastered_items: int
    passed: bool
    trial_accuracy: float
    item_mastery_rate: float
    accuracy_by_frame: dict[RelationalFrame, float]
    accuracy_by_hop: dict[int, float]
    trap_error_rate: float | None


@dataclass(frozen=True)
class EntailmentReport:
    """Complete 6-rung Mutual & Combinatorial Entailment evaluation report (Levels 1-3)."""

    agent_name: str
    mastery_threshold: float
    passed_rungs: int
    total_rungs: int
    highest_rung_passed: EntailmentRung | None
    overall_trial_accuracy: float
    rungs: tuple[EntailmentRungReport, ...]
    rung_mastery_threshold: float = RUNG_MASTERY_THRESHOLD


def evaluate_entailment(
    agent: EntailmentAgent,
    suite: EntailmentSuite,
    agent_name: str = "unnamed_agent",
    mastery_threshold: float = 0.80,
) -> EntailmentReport:
    """Evaluate any model-agnostic `EntailmentAgent` across all 6 Mutual & Combinatorial rungs."""
    if not (0.0 < mastery_threshold <= 1.0):
        raise ValueError("mastery_threshold must be in (0.0, 1.0]")

    rung_reports: list[EntailmentRungReport] = []
    total_correct = 0
    total_trials = 0
    highest_passed: EntailmentRung | None = None

    for spec in ENTAILMENT_RUNG_SPECS:
        episodes = suite.eval_rungs[spec.rung]
        per_item_hits: dict[str, list[int]] = {}
        frame_hits: dict[RelationalFrame, list[int]] = {}
        hop_hits: dict[int, list[int]] = {}
        rung_correct = 0
        rung_errors = 0
        trap_errors = 0
        has_traps = False

        for ep in episodes:
            pred = int(agent.select_choice(ep))
            if not (0 <= pred < len(ep.choices)):
                raise ValueError(
                    f"Agent returned out-of-range choice index {pred} for array size {len(ep.choices)}"
                )
            correct = int(pred == ep.target_index)
            per_item_hits.setdefault(ep.item_id, []).append(correct)
            frame_hits.setdefault(ep.frame, []).append(correct)
            hop_hits.setdefault(ep.hop_distance, []).append(correct)
            rung_correct += correct
            total_correct += correct
            total_trials += 1

            if ep.trap_index is not None:
                has_traps = True
            if not correct:
                rung_errors += 1
                if ep.trap_index is not None and pred == ep.trap_index:
                    trap_errors += 1

        evaluated = len(per_item_hits)
        mastered = sum(1 for hits in per_item_hits.values() if (sum(hits) / len(hits)) >= mastery_threshold)
        passed = passes_rung(mastered, evaluated)
        if passed:
            highest_passed = spec.rung

        trial_acc = rung_correct / len(episodes) if episodes else 0.0
        item_rate = mastered / evaluated if evaluated else 0.0
        accuracy_by_frame = {f: sum(h) / len(h) for f, h in frame_hits.items()}
        accuracy_by_hop = {hop: sum(h) / len(h) for hop, h in sorted(hop_hits.items())}
        trap_err_rate = (trap_errors / rung_errors) if (has_traps and rung_errors > 0) else (
            0.0 if has_traps else None
        )

        rung_reports.append(
            EntailmentRungReport(
                rung=spec.rung,
                label=spec.label,
                entailment_kind=spec.entailment_kind,
                evaluated_items=evaluated,
                mastered_items=mastered,
                passed=passed,
                trial_accuracy=trial_acc,
                item_mastery_rate=item_rate,
                accuracy_by_frame=accuracy_by_frame,
                accuracy_by_hop=accuracy_by_hop,
                trap_error_rate=trap_err_rate,
            )
        )

    passed_rungs = sum(1 for r in rung_reports if r.passed)
    overall_acc = total_correct / total_trials if total_trials else 0.0
    return EntailmentReport(
        agent_name=agent_name,
        mastery_threshold=mastery_threshold,
        passed_rungs=passed_rungs,
        total_rungs=len(rung_reports),
        highest_rung_passed=highest_passed,
        overall_trial_accuracy=overall_acc,
        rungs=tuple(rung_reports),
    )


def format_entailment_report(report: EntailmentReport) -> str:
    """Format a compact tabular summary of a Mutual & Combinatorial Entailment run."""
    lines = [
        f"Entailment Report — {report.agent_name} "
        f"(Passed {report.passed_rungs}/{report.total_rungs} rungs | Overall Trial Acc: "
        f"{report.overall_trial_accuracy * 100:.1f}%)",
        f"{'Rung':<23} {'Mastered':>10} {'Status':>8} {'TrialAcc':>9} {'TrapErr':>9}",
    ]
    for r in report.rungs:
        status = "PASS" if r.passed else "FAIL"
        trap_str = f"{r.trap_error_rate * 100:6.1f}%" if r.trap_error_rate is not None else "    n/a"
        lines.append(
            f"{r.rung.value:<23} {r.mastered_items:>4}/{r.evaluated_items:<5} {status:>8} "
            f"{r.trial_accuracy * 100:8.1f}% {trap_str:>9}"
        )
    return "\n".join(lines)


class EntailmentOracleAgent:
    """Reference upper-bound agent for Entailment harness verification."""

    def select_choice(self, episode: EntailmentEpisode) -> int:
        return episode.target_index


class EntailmentRandomAgent:
    """Deterministic chance-level baseline for Entailment harness verification."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_choice(self, episode: EntailmentEpisode) -> int:
        return self._rng.randrange(len(episode.choices))


class MutualOnlyAgent:
    """Diagnostic agent that derives 1-hop mutual entailment but guesses on 2/3-hop combinatorial chains."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_choice(self, episode: EntailmentEpisode) -> int:
        if episode.entailment_kind == "mutual":
            return episode.target_index
        return self._rng.randrange(len(episode.choices))


class CoordinationOnlyAgent:
    """Diagnostic agent that solves Coordination (Level 1) but guesses on Comparative/Opp/Hier/Temp."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_choice(self, episode: EntailmentEpisode) -> int:
        if episode.frame == RelationalFrame.COORDINATION:
            return episode.target_index
        return self._rng.randrange(len(episode.choices))


class OppositionTrapAgent:
    """Diagnostic agent that falls for the directly co-occurring middle opposite word (e.g. 'small')."""

    def select_choice(self, episode: EntailmentEpisode) -> int:
        if episode.trap_index is not None:
            return episode.trap_index
        return episode.target_index
