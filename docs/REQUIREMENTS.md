# Requirements

## Mission
`entailment-lab` benchmarks minimal, from-scratch Small Language Models (SLMs, targeting ~2M parameters on consumer GPUs) on high-end VB-MAPP verbal targets and relational entailment.

## Scientific Purity Invariants
1. **Zero external pretrained weights** when evaluating from-scratch contenders.
2. **Strict train/eval separation** between brief task-teaching sets and generalized evaluation items.
3. **Model-agnostic plain-text benchmark** (words only, no pictures or audio) so different tokenizers (BPE, word/concept, char-to-concept) and architectures compete on identical episodes.
4. **Always-shuffled choice arrays** so no model can exploit fixed option positions.

## Rung mastery
A rung passes when at least 80% of its items meet the existing per-item criteria.
The item counts in the tables describe the full rung. For example, a 25-item rung
requires 20 mastered items. Each multi-cue item must satisfy every required cue.
Reading counts mastered letters, and sorting counts mastered categories. A
category is mastered when its correctly placed words meet the per-category
accuracy threshold across trials.

---

## Category 1: VP-MTS (Matching-to-Sample & Unmodeled Sorting)

After base word-prediction training on plain text, a model is briefly taught the matching task (Identical and Non-Identical) on a small teaching subset and then evaluated across 6 progressive VB-MAPP VP-MTS matching rungs plus Level 3 Unmodeled Category Sorting:

| Rung | Items to Master | Match Type | Array Size | Array Style | Distractor Difficulty |
| --- | ---: | --- | ---: | --- | --- |
| **Level 1** | 10 | Identical | 3 | Clean (shuffled rows) | Unrelated + identical-priority trap |
| **Level 2A** | 25 | Identical | 6 | Messy (no row order) | Unrelated + identical-priority trap |
| **Level 2B** | 10 | Non-Identical | 5 | Clean (shuffled rows) | Unrelated |
| **Level 2C** | 25 | Non-Identical | 10 | Messy (no row order) | Unrelated |
| **Level 2D** | 25 | Non-Identical | 10 | Messy (no row order) | 1 semantically similar distractor |
| **Level 3 (Matching)** | 25 | Generalized Non-Identical | 10 | Messy (no row order) | 3 semantically similar distractors |
| **Level 3A (Sorting)** | 5 categories × 5 items | Unmodeled Category Sorting | 25 words | Shuffled (no model/headers) | Partition into 5 unseeded piles of 5 |
| **Level 3B (Sorting)** | 8 categories × 5 items | Expanding Categories Sorting | 40 words | Shuffled (no model/headers) | Partition into 8 unseeded piles of 5 |
| **Level 3C (Sorting)** | 10 categories × 8 items | Expanding Categories + Answers | 80 words | Shuffled (no model/headers) | Partition into 10 unseeded piles of 8 |

### Specific Rules
- **Always shuffled:** Choices are randomized on every trial in both clean and messy arrays.
- **Identical-priority rule:** On Identical rungs (`Level 1`, `Level 2A`), the item's non-identical associate may appear as a distractor alongside the identical word; the model must choose the identical word.
- **Generalized Non-Identical (`Level 3`):** Strictly disjoint from the brief Non-Identical teaching split (`assert_vpmts_disjoint`).
- **Level 3 Unmodeled Sorting:** Sorts 5 held-out items from 5 different categories (e.g., `animals`, `clothing`, `furniture`) without a model or pile labels, scored via exact permutation-invariant partition matching (`assert_vpmts_sorting_disjoint`).

---

## Category 2: LRFFC (Listener Responding by Function, Feature, and Class)

Plain-text (words only, no pictures) adaptation of VB-MAPP LRFFC Levels **2A–2D** and **3A, 3B, 3C, 3E, 3F**:

| Rung | Items to Master | Cue Type | Array Size | Cues per Item |
| --- | ---: | --- | ---: | ---: |
| **Level 2A** | 5 | Food/drink fill-ins (`You eat ...`, `You drink ...`) | 5 (1 target + 4 non-food/non-drink) | 1 |
| **Level 2B** | 25 | LRFFC fill-in statements of any type (Function, Feature, Class) | 8 | 1 |
| **Level 2C** | 25 | Verb-noun `what`, `which`, and `who` questions | 10 (array or plain-text book passage) | 1 |
| **Level 2D** | 25 | 3 independent verbal statements per item (Class, Function, Feature) | 10 | 3 |
| **Level 3A** | 25 | WH-questions with **3 similar distractors** (same class/domain, wrong answer) | 10 | 1 |
| **Level 3B** | 25 | 2 verbal components from a plain-text book passage + partial-match lures | 10 (book passage) | 1 |
| **Level 3C** | 25 | 3 verbal components WH-questions from a plain-text book passage + partial-match lures | 10 (book passage) | 1 |
| **Level 3E** | 25 topics | 4 rotating LRFFC questions per topic selecting distinct related items | 10 (book passage + 3 sibling lures) | 4 |
| **Level 3F** | 1,000 | 1,000 distinct accumulated held-out LRFFC responses | 10 | 1 |

### Specific Rules
- **Unambiguity invariant:** Distractors are strictly filtered via semantic `conflict_tags` across 8 mutually exclusive domains (`food`, `drink`, `animals`, `people`, `vehicles`, `tools`, `clothing`, `furniture`) so every trial has exactly one valid answer in real English. Level 3B uses direct 2-component selection cues (`"Find a brown animal."`, `"Find clothing with buttons."`) inside neutral book passages.
- **Three Level 2 formatting modes (`LrffcFormatMode`):** `clean_only`, `progressive_array`, and `progressive_with_book` (default). Levels 3B, 3C, and 3E always use neutral plain-text "book" passages.
- **Multi-cue mastery:** Level 2D requires independent mastery of all 3 FFC statements per item; Level 3E requires independent mastery of all 4 rotating questions per topic.
- **Strict train/eval separation:** Verified across all 9 rungs via `assert_lrffc_disjoint`.

---

## Category 3: Intraverbal (Generative Verbal Responding)

Model-agnostic generative plain-text verbal benchmark (`IntraverbalAgent.respond(episode) -> str`) with **non-personal** general-knowledge questions across 8 rungs:

| Rung | Items to Master | Task Type | Mastery Criteria |
| --- | ---: | --- | --- |
| **Level 2A** | 10 | Fun/song/social/sound fill-in phrases | Canonical answer match |
| **Level 2B** | 25 | Non-song everyday fill-in phrases | Canonical answer match |
| **Level 2C** | 25 | Non-personal `what` questions | Canonical answer match |
| **Level 2D** | 25 | Non-personal `who` and `where` questions | Canonical answer match |
| **Level 3A** | 300 | 300 distinct accumulated intraverbal responses | Canonical answer match |
| **Level 3B** | 25 passages | Short book passages (15+ words) × 2 questions each | Both questions mastered per passage |
| **Level 3C** | 25 events | Event/story descriptions from structured cues | >= 8 words, lexical diversity, semantic coverage |
| **Level 3D** | 10 topics | 4 rotating non-personal WH questions per topic | All 4 questions mastered per topic |

---

## Category 4: Reading (Level 3 Letter Discrimination)

Plain-text symbolic letter-discrimination (LD) benchmark using spoken letter-name cues (`ay`, `bee`, ..., `zee`) so models cannot rely on raw literal-glyph copying:

| Rung | Letters to Master | Case | Array Size |
| --- | ---: | --- | ---: |
| **Level 3A** | 10 | Uppercase (`A`–`Z`) | 5 shuffled uppercase letters |
| **Level 3B** | 10 | Lowercase (`a`–`z`) | 5 shuffled lowercase letters |

---

## Category 5: Mutual & Combinatorial Entailment (RFT / PEAK-E–T Expanding Repertoires)

Integrates `generalization-lab`'s Option A Multiple Exemplar Training (MET) + held-out one-way derivation design using **real English words that naturally fit each relation**, expanding relational repertoires, chain depth, and array complexity across Levels 1, 2, and 3:

| Rung | Entailment Type | Active Relational Frames | Chain Depth | Array Size |
| --- | --- | --- | --- | ---: |
| **Level 1 Mutual** | 1-hop derived reverse | Coordination (`same as`, incl. all 10 relational symbols `=`, `>`, `<`, `>>`, `<<`, `!=`, `⊃`, `⊂`, `->`, `<-` ↔ words) | 3-node chains | 4 (clean) |
| **Level 1 Combinatorial** | 2-hop derived `A↔C` | Coordination (`same as`, incl. relational symbol ↔ word chains) | 3-node chains | 4 (clean) |
| **Level 2 Mutual** | 1-hop derived reverse/inverse | Coordination + Comparative (`BIGGER`/`SMALLER`, `FASTER`/`SLOWER`) + Opposition (`OPPOSITE_OF`) | 3-node chains | 6 (messy) |
| **Level 2 Combinatorial** | 2-hop transitivity + double-`OPPOSITE_OF` ⇒ `SAME_AS` | Coordination + Comparative + Opposition | 3-node chains | 6 (messy + opposite trap) |
| **Level 3 Mutual** | 1-hop derived reverse/inverse | All 5 frames (+ Hierarchical `CONTAINS`/`INSIDE` + Temporal `BEFORE`/`AFTER`) | 3- & 4-node chains | 8 (messy) |
| **Level 3 Combinatorial** | 2-hop & **3-hop** derived chains | All 5 frames | 3- & 4-node chains | 8 (messy + opposite trap) |

### Specific Rules
- **Strict zero-leakage derivation (`assert_entailment_disjoint`):** MET warm-up chains train all directions to teach each frame, while held-out evaluation chains appear in `train_premises`, `teach_episodes`, and `word_prediction_corpus` **strictly as forward adjacent premises only** (`A→B`, `B→C`, `C→D`). No held-out derived conclusion ever appears in training or corpus text.
- **Anti-shortcut distractors:** Arrays include same-role distractors from other chains (blocking role elimination) and direct-co-occurrence middle-node traps on Opposition→Coordination (`big OPPOSITE_OF small`, `small OPPOSITE_OF large` ⇒ `big SAME_AS large`, with `small` tracked as `trap_index`).
