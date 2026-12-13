"""Real-word relational frame banks for Mutual and Combinatorial Entailment (Levels 1, 2, and 3)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class RelationalFrame(StrEnum):
    """Five RFT relational frames expanding across Levels 1, 2, and 3."""

    COORDINATION = "coordination"  # Level 1+ (SAME_AS <-> SAME_AS)
    COMPARATIVE = "comparative"  # Level 2+ (BIGGER_THAN <-> SMALLER_THAN; FASTER_THAN <-> SLOWER_THAN)
    OPPOSITION = "opposition"  # Level 2+ (OPPOSITE_OF <-> OPPOSITE_OF; double OPPOSITE_OF => SAME_AS)
    HIERARCHICAL = "hierarchical"  # Level 3  (CONTAINS <-> INSIDE)
    TEMPORAL = "temporal"  # Level 3  (BEFORE <-> AFTER)


RELATION_TO_SYMBOL: dict[str, str] = {
    "SAME_AS": "=",
    "BIGGER_THAN": ">",
    "SMALLER_THAN": "<",
    "FASTER_THAN": ">>",
    "SLOWER_THAN": "<<",
    "OPPOSITE_OF": "!=",
    "CONTAINS": "⊃",
    "INSIDE": "⊂",
    "BEFORE": "->",
    "AFTER": "<-",
}

RELATION_TO_PHRASE: dict[str, str] = {
    "SAME_AS": "same as",
    "BIGGER_THAN": "bigger than",
    "SMALLER_THAN": "smaller than",
    "FASTER_THAN": "faster than",
    "SLOWER_THAN": "slower than",
    "OPPOSITE_OF": "opposite of",
    "CONTAINS": "contains",
    "INSIDE": "inside",
    "BEFORE": "before",
    "AFTER": "after",
}


@dataclass(frozen=True)
class RelationEdge:
    """One directed relational fact (sample --relation--> target)."""

    sample: str
    relation: str
    target: str
    frame: RelationalFrame
    chain_id: str
    hop_distance: int  # 1 = adjacent/reverse, 2 = 2-hop combinatorial, 3 = 3-hop combinatorial
    is_derived: bool
    trap_word: str | None = None

    def to_sentence(self) -> str:
        """Render the relation edge as a natural plain-text sentence for word-prediction training."""
        phrases = {
            "SAME_AS": f"{self.sample} means the same as {self.target} .",
            "BIGGER_THAN": f"{self.sample} is bigger than {self.target} .",
            "SMALLER_THAN": f"{self.sample} is smaller than {self.target} .",
            "FASTER_THAN": f"{self.sample} is faster than {self.target} .",
            "SLOWER_THAN": f"{self.sample} is slower than {self.target} .",
            "OPPOSITE_OF": f"{self.sample} is the opposite of {self.target} .",
            "CONTAINS": f"{self.sample} contains {self.target} .",
            "INSIDE": f"{self.sample} is inside {self.target} .",
            "BEFORE": f"{self.sample} comes before {self.target} .",
            "AFTER": f"{self.sample} comes after {self.target} .",
        }
        return phrases[self.relation]


@dataclass(frozen=True)
class RelationalChain:
    """One real-word relational chain with explicit forward premises and derived entailment edges."""

    chain_id: str
    frame: RelationalFrame
    forward_rel: str
    inverse_rel: str
    combinatorial_rel: str  # Relation derived across 2+ hops (e.g., SAME_AS for double OPPOSITE_OF!)
    combinatorial_inverse_rel: str
    nodes: tuple[str, ...]  # Length 3 (Levels 1-2) or 4 (Level 3)
    is_met_warmup: bool  # True = Option A MET warm-up (trained all directions); False = held-out one-way

    def forward_premises(self) -> tuple[RelationEdge, ...]:
        """Adjacent forward edges trained directly (A->B, B->C, [C->D])."""
        return tuple(
            RelationEdge(
                sample=self.nodes[i],
                relation=self.forward_rel,
                target=self.nodes[i + 1],
                frame=self.frame,
                chain_id=self.chain_id,
                hop_distance=1,
                is_derived=False,
            )
            for i in range(len(self.nodes) - 1)
        )

    def mutual_derived(self) -> tuple[RelationEdge, ...]:
        """1-hop derived reverse/inverse edges (B inv-> A, C inv-> B, [D inv-> C])."""
        return tuple(
            RelationEdge(
                sample=self.nodes[i + 1],
                relation=self.inverse_rel,
                target=self.nodes[i],
                frame=self.frame,
                chain_id=self.chain_id,
                hop_distance=1,
                is_derived=True,
            )
            for i in range(len(self.nodes) - 1)
        )

    def combinatorial_derived(self) -> tuple[RelationEdge, ...]:
        """2-hop (and 3-hop for 4-node chains) derived combinatorial edges (endpoints A->Z and Z->A)."""
        first, last = self.nodes[0], self.nodes[-1]
        hops = len(self.nodes) - 1
        # Middle node acts as a direct-co-occurrence trap for Opposition->Coordination
        # (e.g., "small" when deriving big SAME_AS large).
        mid_trap = self.nodes[1] if self.frame == RelationalFrame.OPPOSITION else None
        edges = [
            RelationEdge(
                sample=first,
                relation=self.combinatorial_rel,
                target=last,
                frame=self.frame,
                chain_id=self.chain_id,
                hop_distance=hops,
                is_derived=True,
                trap_word=mid_trap,
            ),
            RelationEdge(
                sample=last,
                relation=self.combinatorial_inverse_rel,
                target=first,
                frame=self.frame,
                chain_id=self.chain_id,
                hop_distance=hops,
                is_derived=True,
                trap_word=mid_trap,
            ),
        ]
        # For 4-node chains (Level 3), also include 2-hop sub-derivations (0->2, 1->3).
        if len(self.nodes) == 4:
            edges.append(
                RelationEdge(
                    sample=self.nodes[0],
                    relation=self.combinatorial_rel,
                    target=self.nodes[2],
                    frame=self.frame,
                    chain_id=self.chain_id,
                    hop_distance=2,
                    is_derived=True,
                )
            )
            edges.append(
                RelationEdge(
                    sample=self.nodes[3],
                    relation=self.combinatorial_inverse_rel,
                    target=self.nodes[1],
                    frame=self.frame,
                    chain_id=self.chain_id,
                    hop_distance=2,
                    is_derived=True,
                )
            )
        return tuple(edges)

    def all_met_edges(self) -> tuple[RelationEdge, ...]:
        """All directed edges trained on Option A MET warm-up chains to teach the relational frame."""
        return self.forward_premises() + self.mutual_derived() + self.combinatorial_derived()


def _coord(chain_id: str, nodes: tuple[str, ...], met: bool = False) -> RelationalChain:
    return RelationalChain(
        chain_id=f"coord_{chain_id}",
        frame=RelationalFrame.COORDINATION,
        forward_rel="SAME_AS",
        inverse_rel="SAME_AS",
        combinatorial_rel="SAME_AS",
        combinatorial_inverse_rel="SAME_AS",
        nodes=nodes,
        is_met_warmup=met,
    )


def _bigger(chain_id: str, nodes: tuple[str, ...], met: bool = False) -> RelationalChain:
    return RelationalChain(
        chain_id=f"size_{chain_id}",
        frame=RelationalFrame.COMPARATIVE,
        forward_rel="BIGGER_THAN",
        inverse_rel="SMALLER_THAN",
        combinatorial_rel="BIGGER_THAN",
        combinatorial_inverse_rel="SMALLER_THAN",
        nodes=nodes,
        is_met_warmup=met,
    )


def _faster(chain_id: str, nodes: tuple[str, ...], met: bool = False) -> RelationalChain:
    return RelationalChain(
        chain_id=f"speed_{chain_id}",
        frame=RelationalFrame.COMPARATIVE,
        forward_rel="FASTER_THAN",
        inverse_rel="SLOWER_THAN",
        combinatorial_rel="FASTER_THAN",
        combinatorial_inverse_rel="SLOWER_THAN",
        nodes=nodes,
        is_met_warmup=met,
    )


def _opposite(chain_id: str, nodes: tuple[str, str, str], met: bool = False) -> RelationalChain:
    # A OPPOSITE_OF B and B OPPOSITE_OF C => A SAME_AS C and C SAME_AS A!
    return RelationalChain(
        chain_id=f"opp_{chain_id}",
        frame=RelationalFrame.OPPOSITION,
        forward_rel="OPPOSITE_OF",
        inverse_rel="OPPOSITE_OF",
        combinatorial_rel="SAME_AS",
        combinatorial_inverse_rel="SAME_AS",
        nodes=nodes,
        is_met_warmup=met,
    )


def _contains(chain_id: str, nodes: tuple[str, ...], met: bool = False) -> RelationalChain:
    return RelationalChain(
        chain_id=f"hier_{chain_id}",
        frame=RelationalFrame.HIERARCHICAL,
        forward_rel="CONTAINS",
        inverse_rel="INSIDE",
        combinatorial_rel="CONTAINS",
        combinatorial_inverse_rel="INSIDE",
        nodes=nodes,
        is_met_warmup=met,
    )


def _before(chain_id: str, nodes: tuple[str, ...], met: bool = False) -> RelationalChain:
    return RelationalChain(
        chain_id=f"temp_{chain_id}",
        frame=RelationalFrame.TEMPORAL,
        forward_rel="BEFORE",
        inverse_rel="AFTER",
        combinatorial_rel="BEFORE",
        combinatorial_inverse_rel="AFTER",
        nodes=nodes,
        is_met_warmup=met,
    )


# --- 1A. LEVEL 1 RELATIONAL SYMBOL <-> WORD COORDINATION (Grounds all 10 relational symbols into words!) ---
# 1 MET warm-up ("=" <-> equals <-> same) + 9 held-out symbol-to-word chains covering every L1-L3 relation.
SYMBOL_COORDINATION_CHAINS: tuple[RelationalChain, ...] = (
    _coord("sym_eq", ("=", "equals", "same"), met=True),
    _coord("sym_gt", (">", "bigger", "greater")),
    _coord("sym_lt", ("<", "smaller", "less")),
    _coord("sym_fast", (">>", "faster", "swifter")),
    _coord("sym_slow", ("<<", "slower", "gradual")),
    _coord("sym_opp", ("!=", "opposite", "contrary")),
    _coord("sym_contains", ("⊃", "contains", "holds")),
    _coord("sym_inside", ("⊂", "inside", "within")),
    _coord("sym_before", ("->", "before", "earlier")),
    _coord("sym_after", ("<-", "after", "later")),
)

# --- 1B. COORDINATION (Everyday Synonyms / Word Equivalents + Symbol-to-Word chains) ---
COORDINATION_CHAINS: tuple[RelationalChain, ...] = SYMBOL_COORDINATION_CHAINS + (
    _coord("seat", ("sofa", "couch", "settee"), met=True),
    _coord("stone", ("rock", "stone", "boulder"), met=True),
    _coord("rabbit", ("bunny", "rabbit", "hare")),
    _coord("bucket", ("pail", "bucket", "tub")),
    _coord("woods", ("woods", "forest", "timberland")),
    _coord("car", ("car", "auto", "sedan")),
    _coord("ocean", ("ocean", "sea", "deep")),
    _coord("boat", ("boat", "vessel", "craft")),
    _coord("doctor", ("doctor", "physician", "medic")),
    _coord("baby", ("baby", "infant", "newborn")),
    _coord("hat", ("cap", "hat", "headgear")),
    _coord("cup", ("mug", "cup", "tumbler")),
)

# --- 2. COMPARATIVE (Real Physical Size & Speed Orderings — 2 MET warm-up + 10 held-out = 12 chains) ---
COMPARATIVE_CHAINS: tuple[RelationalChain, ...] = (
    _bigger("mammal", ("whale", "elephant", "horse"), met=True),
    _faster("air", ("rocket", "jet", "glider"), met=True),
    _bigger("predator", ("bear", "wolf", "fox")),
    _bigger("road", ("bus", "van", "bike")),
    _bigger("landform", ("mountain", "hill", "mound")),
    _bigger("waterbody", ("lake", "pond", "puddle")),
    _bigger("plant", ("oak", "shrub", "sprout")),
    _bigger("bird", ("eagle", "crow", "wren")),
    _bigger("fruit", ("watermelon", "apple", "grape")),
    _bigger("dwelling", ("mansion", "cottage", "tent")),
    _faster("runner", ("cheetah", "deer", "turtle")),
    _faster("rail", ("train", "scooter", "snail")),
)

# --- 3. OPPOSITION (Real Antonym-Synonym Triads — 2 MET warm-up + 8 held-out = 10 chains) ---
OPPOSITION_CHAINS: tuple[RelationalChain, ...] = (
    _opposite("size", ("big", "small", "large"), met=True),
    _opposite("speed", ("fast", "slow", "quick"), met=True),
    _opposite("mood", ("happy", "sad", "glad")),
    _opposite("light", ("bright", "dim", "radiant")),
    _opposite("sound", ("loud", "quiet", "noisy")),
    _opposite("order", ("clean", "dirty", "tidy")),
    _opposite("moisture", ("wet", "dry", "damp")),
    _opposite("texture", ("hard", "soft", "solid")),
    _opposite("height", ("tall", "short", "high")),
    _opposite("courage", ("brave", "timid", "bold")),
)

# --- 4. HIERARCHICAL (4-Node Real Containment Chains — 2 MET warm-up + 8 held-out = 10 chains) ---
HIERARCHICAL_CHAINS: tuple[RelationalChain, ...] = (
    _contains("nation", ("country", "city", "street", "house"), met=True),
    _contains("school", ("school", "hallway", "classroom", "desk"), met=True),
    _contains("grove", ("park", "grove", "tree", "leaf")),
    _contains("coast", ("bay", "reef", "tidepool", "shell")),
    _contains("library", ("library", "wing", "shelf", "book")),
    _contains("clinic", ("hospital", "floor", "ward", "bed")),
    _contains("orchard", ("farm", "orchard", "branch", "peach")),
    _contains("bakery", ("bakery", "kitchen", "oven", "loaf")),
    _contains("railcar", ("locomotive", "coach", "cabin", "seat")),
    _contains("globe", ("planet", "continent", "valley", "village")),
)

# --- 5. TEMPORAL (4-Node Real Ordered Sequences — 2 MET warm-up + 8 held-out = 10 chains) ---
TEMPORAL_CHAINS: tuple[RelationalChain, ...] = (
    _before("day", ("dawn", "morning", "noon", "dusk"), met=True),
    _before("seasons", ("spring", "summer", "autumn", "winter"), met=True),
    _before("tree_life", ("acorn", "seedling", "sapling", "timber")),
    _before("frog_life", ("spawn", "tadpole", "froglet", "frog")),
    _before("moth_life", ("egg", "caterpillar", "cocoon", "butterfly")),
    _before("bread_life", ("flour", "dough", "rising", "bread")),
    _before("fire_life", ("spark", "flame", "ember", "ash")),
    _before("human_life", ("toddler", "child", "teen", "adult")),
    _before("weekdays", ("monday", "tuesday", "wednesday", "thursday")),
    _before("months", ("january", "february", "march", "april")),
)

ALL_RELATIONAL_CHAINS: tuple[RelationalChain, ...] = (
    COORDINATION_CHAINS + COMPARATIVE_CHAINS + OPPOSITION_CHAINS + HIERARCHICAL_CHAINS + TEMPORAL_CHAINS
)

CHAINS_BY_FRAME: dict[RelationalFrame, tuple[RelationalChain, ...]] = {
    RelationalFrame.COORDINATION: COORDINATION_CHAINS,
    RelationalFrame.COMPARATIVE: COMPARATIVE_CHAINS,
    RelationalFrame.OPPOSITION: OPPOSITION_CHAINS,
    RelationalFrame.HIERARCHICAL: HIERARCHICAL_CHAINS,
    RelationalFrame.TEMPORAL: TEMPORAL_CHAINS,
}
