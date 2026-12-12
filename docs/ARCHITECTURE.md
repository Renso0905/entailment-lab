# Architecture

## Overview
`entailment-lab` separates benchmark definitions, episode generation, and mastery scoring from model architectures and tokenizers so any SLM contender can be plugged in via a clean protocol.

```
entailment_lab/
  vpmts/
    items.py       # Concept bank (60 items across 6 domains) + word-prediction corpus
    benchmark.py   # 6-rung VP-MTS episode builder, clean/messy formatter, disjointness guard
    scorer.py      # Model-agnostic VpmtsAgent protocol, mastery scorer, reference test agents
  lrffc/
    items.py       # Concept bank (64 items across 8 domains incl. food/drink) + FFC corpus
    benchmark.py   # 4-rung LRFFC (2A-2D) builder, clean/messy/book-passage modes, disjointness guard
    scorer.py      # Model-agnostic LrffcAgent protocol, FFC & presentation scorer, reference agents
tests/
  test_vpmts.py    # VP-MTS structural, purity, disjointness, and mastery-scoring unit tests
  test_lrffc.py    # LRFFC structural, unambiguity, 3-mode formatting, disjointness, and scoring tests
```

## Quality Control
- CI is delegated to `Renso0905/ai-factory/.github/workflows/project-ci.yml@v1` via `.github/workflows/ci.yml`.
- With `pyproject.toml` present, `factory / quality` automatically runs Node checks plus Python `ruff check .` and `pytest`.
- `factory / policy` validates repository standards and security rules directly from `ai-factory@v1`.
