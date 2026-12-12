# Architecture

## Overview
`entailment-lab` separates benchmark definitions, episode generation, and mastery scoring from model architectures and tokenizers so any SLM contender can be plugged in via clean plain-text protocols.

```
entailment_lab/
  vpmts/
    items.py           # Concept bank (60 items across 6 domains) + word-prediction corpus
    benchmark.py       # 6-rung VP-MTS matching builder, clean/messy formatter, disjointness guard
    scorer.py          # Model-agnostic VpmtsAgent protocol, mastery scorer, reference test agents
    sorting.py         # VP-MTS Level 3A (5x5), 3B (8x5), 3C (10x8) unmodeled category sorting
  lrffc/
    items.py           # Level 2 concept bank (64 items across 8 domains incl. food/drink) + corpus
    level3.py          # Level 3 banks (30 compound items, 28 topics, 112 accumulated items -> 1000+ cues)
    benchmark.py       # 9-rung LRFFC (2A-2D & 3A-3F) builder, 3 format modes, disjointness guard
    scorer.py          # Model-agnostic LrffcAgent protocol, FFC/lure scorer, reference agents
  intraverbal/
    items.py           # Non-personal Level 2A-2D banks + Level 3A 366-item accumulated bank
    passages.py        # Level 3B passages (15+ words), 3C events (8+ words), 3D rotating topics
    benchmark.py       # 8-rung Intraverbal (2A-3D) builder, word-prediction corpus, disjointness guard
    scorer.py          # Generative IntraverbalAgent protocol, semantic/length scorer, reference agents
  reading/
    items.py           # 26-letter alphabet bank (spoken names <-> uppercase/lowercase glyphs) + corpus
    benchmark.py       # Reading Level 3A (uppercase) & 3B (lowercase) letter LD builder + guard
    scorer.py          # Model-agnostic ReadingAgent protocol, mastery scorer, reference agents
  entailment/
    relations.py       # 5 real-word RFT frames (Coord, Comp, Opp, Hier, Temp) across 54 chains
    benchmark.py       # 6-rung Mutual & Combinatorial Entailment (L1-L3 expanding repertoires) + guard
    scorer.py          # Model-agnostic EntailmentAgent protocol, frame/hop/trap scorer, reference agents
tests/
  test_vpmts.py        # VP-MTS matching structural, purity, disjointness, and scoring tests
  test_vpmts_sorting.py# VP-MTS Level 3A/3B/3C unmodeled sorting tests
  test_lrffc.py        # LRFFC 9-rung (2A-3F) structural, unambiguity, 3-mode, lure, and scoring tests
  test_intraverbal.py  # Intraverbal 8-rung (2A-3D) non-personal, passage, description, and scoring tests
  test_reading.py      # Reading Level 3A & 3B uppercase/lowercase LD and disjointness tests
  test_entailment.py   # Mutual & Combinatorial Entailment L1-L3 repertoire, zero-leakage, trap & scoring tests
```

## Quality Control
- CI is delegated to `Renso0905/ai-factory/.github/workflows/project-ci.yml@v1` via `.github/workflows/ci.yml`.
- With `pyproject.toml` present, `factory / quality` automatically runs Node checks plus Python `ruff check .` and `pytest`.
- `factory / policy` validates repository standards and security rules directly from `ai-factory@v1`.
