"""Shared rung-level criterion, applied after each benchmark scores item mastery."""

RUNG_MASTERY_THRESHOLD = 0.80


def passes_rung(mastered: int, total: int) -> bool:
    """At least four fifths of the rung's items must meet their own mastery criteria."""
    return total > 0 and mastered / total >= RUNG_MASTERY_THRESHOLD
