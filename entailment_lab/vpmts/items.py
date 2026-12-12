"""Concept bank and plain-text word-prediction corpus for VB-MAPP VP-MTS."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MatchItem:
    """One vocabulary concept with its non-identical functional match and domain neighbors."""

    item_id: str
    word: str
    match_word: str
    domain: str
    similar_distractors: tuple[str, str, str]
    sentences: tuple[str, ...]


# 60 distinct everyday items across 6 semantic domains (10 per domain).
# Every `word` and `match_word` is globally unique and mutually disjoint.
# Each item provides 3 domain-adjacent `similar_distractors` for Level 2D (1) and Level 3 (3).
_RAW_DOMAIN_ITEMS: tuple[tuple[str, tuple[tuple[str, str, str, str], ...]], ...] = (
    (
        "tools",
        (
            ("scissors", "cut", "paper", "cloth"),
            ("hammer", "pound", "nails", "wood"),
            ("broom", "sweep", "dust", "floors"),
            ("saw", "slice", "planks", "timber"),
            ("wrench", "tighten", "bolts", "pipes"),
            ("shovel", "dig", "soil", "holes"),
            ("brush", "paint", "walls", "trim"),
            ("needle", "sew", "thread", "hems"),
            ("ruler", "measure", "length", "lines"),
            ("eraser", "rub", "marks", "sketches"),
        ),
    ),
    (
        "kitchen",
        (
            ("spoon", "scoop", "soup", "broth"),
            ("knife", "chop", "carrots", "onions"),
            ("cup", "sip", "tea", "water"),
            ("pot", "boil", "pasta", "beans"),
            ("oven", "bake", "bread", "pies"),
            ("toaster", "brown", "slices", "bagels"),
            ("kettle", "brew", "hot tea", "cocoa"),
            ("napkin", "wipe", "spills", "crumbs"),
            ("fork", "pierce", "salad", "noodles"),
            ("strainer", "drain", "rinse water", "rice"),
        ),
    ),
    (
        "animals",
        (
            ("dog", "bark", "yard", "porch"),
            ("cat", "purr", "sofa", "rug"),
            ("bird", "chirp", "branch", "nest"),
            ("frog", "croak", "pond", "lily"),
            ("duck", "quack", "lake", "shore"),
            ("cow", "moo", "barn", "field"),
            ("lion", "roar", "plain", "pride"),
            ("snake", "hiss", "grass", "rock"),
            ("bee", "buzz", "hive", "clover"),
            ("owl", "hoot", "pine", "night"),
        ),
    ),
    (
        "vehicles",
        (
            ("car", "drive", "highway", "street"),
            ("boat", "sail", "harbor", "bay"),
            ("plane", "fly", "clouds", "runway"),
            ("bike", "pedal", "trail", "lane"),
            ("train", "chug", "tracks", "station"),
            ("sled", "glide", "snow", "hill"),
            ("rocket", "launch", "orbit", "pad"),
            ("canoe", "paddle", "river", "creek"),
            ("taxi", "ferry", "riders", "downtown"),
            ("wagon", "roll", "garden", "path"),
        ),
    ),
    (
        "clothing",
        (
            ("coat", "warm", "winter", "frost"),
            ("hat", "shade", "sun", "glare"),
            ("boots", "stomp", "mud", "puddles"),
            ("gloves", "grip", "ice", "handles"),
            ("scarf", "wrap", "neck", "chill"),
            ("belt", "buckle", "waist", "jeans"),
            ("socks", "cushion", "feet", "heels"),
            ("glasses", "focus", "print", "signs"),
            ("apron", "shield", "shirt", "flour"),
            ("zipper", "fasten", "jacket", "pouch"),
        ),
    ),
    (
        "everyday",
        (
            ("pencil", "write", "notes", "letters"),
            ("book", "read", "stories", "chapters"),
            ("clock", "tick", "seconds", "hours"),
            ("lamp", "glow", "desk", "room"),
            ("key", "unlock", "door", "chest"),
            ("soap", "wash", "hands", "foam"),
            ("comb", "detangle", "hair", "strands"),
            ("bed", "sleep", "night", "pillow"),
            ("chair", "sit", "table", "desk"),
            ("bell", "ring", "hall", "gate"),
        ),
    ),
)


def _build_items() -> tuple[MatchItem, ...]:
    items: list[MatchItem] = []
    for domain, entries in _RAW_DOMAIN_ITEMS:
        domain_matches = [m_word for _, m_word, _, _ in entries]
        n = len(entries)
        for idx, (word, match_word, ctx_a, ctx_b) in enumerate(entries):
            # Pick 3 deterministic domain-adjacent match words as semantically similar distractors
            sim = (
                domain_matches[(idx + 1) % n],
                domain_matches[(idx + 2) % n],
                domain_matches[(idx + 3) % n],
            )
            if domain == "animals":
                sents = (
                    f"a {word} will {match_word} near the {ctx_a} .",
                    f"you can hear the {word} {match_word} by the {ctx_b} .",
                    f"the animal {word} likes to {match_word} .",
                )
            elif domain == "vehicles":
                sents = (
                    f"a {word} can {match_word} along the {ctx_a} .",
                    f"people take a {word} to {match_word} past the {ctx_b} .",
                    f"the vehicle {word} is built to {match_word} .",
                )
            else:
                sents = (
                    f"you use a {word} to {match_word} {ctx_a} .",
                    f"the {word} helps {match_word} {ctx_b} cleanly .",
                    f"in {domain} tasks a {word} is meant to {match_word} .",
                )
            items.append(
                MatchItem(
                    item_id=f"{domain}_{word}",
                    word=word,
                    match_word=match_word,
                    domain=domain,
                    similar_distractors=sim,
                    sentences=sents,
                )
            )
    return tuple(items)


VPMTS_ITEMS: tuple[MatchItem, ...] = _build_items()


def build_word_prediction_corpus(items: tuple[MatchItem, ...] = VPMTS_ITEMS) -> tuple[str, ...]:
    """Return plain-text sentences exposing how every concept word and match word apply in context."""
    corpus: list[str] = []
    for item in items:
        corpus.extend(item.sentences)
    return tuple(corpus)
