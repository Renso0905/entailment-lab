"""Level 3 banks (3A similar lures, 3B 2-comp, 3C 3-comp, 3E 25 topics, 3F 1000 responses) for LRFFC."""

from __future__ import annotations

from dataclasses import dataclass

from entailment_lab.lrffc.items import FfcType


@dataclass(frozen=True)
class CompoundLrffcItem:
    """Item for Level 3B (2 verbal components) and Level 3C (3 verbal components) book-passage tasks."""

    item_id: str
    word: str
    tags: frozenset[str]
    comp2_cue: str
    comp2_required_tags: frozenset[str]
    comp3_cue: str
    comp3_required_tags: frozenset[str]
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class TopicQuestion:
    """One of 4 rotating LRFFC questions about a single topic (Level 3E)."""

    cue_id: str
    cue_text: str
    target_word: str
    ffc_type: FfcType
    wh_word: str
    conflict_tags: frozenset[str]


@dataclass(frozen=True)
class LrffcTopic:
    """One topic with 4 rotating LRFFC questions pointing to 4 distinct related items (Level 3E)."""

    topic_id: str
    topic_name: str
    questions: tuple[TopicQuestion, TopicQuestion, TopicQuestion, TopicQuestion]
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class AccumulatedLrffcItem:
    """Structured everyday item generating 10 unique tag-checked LRFFC responses for Level 3F."""

    item_id: str
    word: str
    domain: str
    class_label: str
    tags: frozenset[str]
    cues: tuple[tuple[str, FfcType, frozenset[str]], ...]
    sentences: tuple[str, ...]


# 30 distinct items for Level 3B (2 components) and Level 3C (3 components).
# Every item has shared class/color/material/function tags so genuine partial-match lures
# (matching 1 of 2 components in 3B, or 1-2 of 3 components in 3C) always exist in the bank,
# while strictly ONLY the target matches all required tags.
_RAW_COMPOUND_ITEMS: tuple[tuple[str, tuple[str, ...], str, tuple[str, ...], str, tuple[str, ...]], ...] = (
    (
        "bear",
        ("animal", "brown", "furry", "forest", "hibernates", "large"),
        "Find a brown animal.",
        ("brown", "animal"),
        "Which large brown animal sleeps in a forest cave?",
        ("large", "brown", "animal"),
    ),
    (
        "frog",
        ("animal", "green", "small", "pond", "hops"),
        "Find a green animal.",
        ("green", "animal"),
        "Which small green animal hops beside a pond?",
        ("small", "green", "animal"),
    ),
    (
        "swan",
        ("animal", "white", "feathers", "lake", "swims"),
        "Find a white animal.",
        ("white", "animal"),
        "Which white feathered animal glides on a lake?",
        ("white", "feathers", "animal"),
    ),
    (
        "fox",
        ("animal", "orange", "furry", "forest", "bushy_tail"),
        "Find an orange animal.",
        ("orange", "animal"),
        "Which orange furry animal lives in the forest?",
        ("orange", "furry", "animal"),
    ),
    (
        "whale",
        ("animal", "blue", "large", "ocean", "swims"),
        "Find a blue animal.",
        ("blue", "animal"),
        "Which large blue animal swims in the ocean?",
        ("large", "blue", "animal"),
    ),
    (
        "chick",
        ("animal", "yellow", "small", "feathers", "farm"),
        "Find a yellow animal.",
        ("yellow", "animal"),
        "Which small yellow animal hatches on a farm?",
        ("small", "yellow", "animal"),
    ),
    (
        "shirt",
        ("clothing", "buttons", "cotton", "sleeves", "white"),
        "Find clothing with buttons.",
        ("clothing", "buttons"),
        "Which white clothing with buttons covers your torso?",
        ("white", "clothing", "buttons"),
    ),
    (
        "jacket",
        ("clothing", "zipper", "warm", "sleeves", "blue"),
        "Find clothing with a zipper.",
        ("clothing", "zipper"),
        "Which warm blue clothing closes with a zipper?",
        ("warm", "blue", "clothing"),
    ),
    (
        "raincoat",
        ("clothing", "yellow", "waterproof", "hood", "rain"),
        "Find yellow clothing.",
        ("yellow", "clothing"),
        "Which yellow waterproof clothing keeps out rain?",
        ("yellow", "waterproof", "clothing"),
    ),
    (
        "mitten",
        ("clothing", "red", "warm", "wool", "hands"),
        "Find red clothing.",
        ("red", "clothing"),
        "Which warm red wool clothing covers your hand?",
        ("warm", "red", "clothing"),
    ),
    (
        "sandal",
        ("clothing", "brown", "footwear", "summer", "straps"),
        "Find brown clothing.",
        ("brown", "clothing"),
        "Which brown summer footwear fastens with straps?",
        ("brown", "summer", "footwear"),
    ),
    (
        "cap",
        ("clothing", "green", "headwear", "brim", "summer"),
        "Find green clothing.",
        ("green", "clothing"),
        "Which green headwear shades eyes in summer?",
        ("green", "headwear", "summer"),
    ),
    (
        "cherry",
        ("fruit", "red", "small", "sweet", "tree", "food"),
        "Find a red fruit.",
        ("red", "fruit"),
        "Which small red fruit grows on trees?",
        ("small", "red", "fruit"),
    ),
    (
        "lemon",
        ("fruit", "yellow", "sour", "tree", "food"),
        "Find a yellow fruit.",
        ("yellow", "fruit"),
        "Which sour yellow fruit grows on a tree?",
        ("sour", "yellow", "fruit"),
    ),
    (
        "lime",
        ("fruit", "green", "sour", "small", "tree", "food"),
        "Find a green fruit.",
        ("green", "fruit"),
        "Which small green sour fruit grows on trees?",
        ("green", "sour", "fruit"),
    ),
    (
        "peach",
        ("fruit", "orange", "fuzzy", "sweet", "tree", "food"),
        "Find an orange fruit.",
        ("orange", "fruit"),
        "Which fuzzy orange fruit grows on a tree?",
        ("fuzzy", "orange", "fruit"),
    ),
    (
        "blueberry",
        ("fruit", "blue", "small", "sweet", "bush", "food"),
        "Find a blue fruit.",
        ("blue", "fruit"),
        "Which small blue sweet fruit grows on a bush?",
        ("small", "blue", "fruit"),
    ),
    (
        "coconut",
        ("fruit", "brown", "hard_shell", "tree", "food"),
        "Find a brown fruit.",
        ("brown", "fruit"),
        "Which hard brown fruit grows high on palm trees?",
        ("hard_shell", "brown", "fruit"),
    ),
    (
        "firetruck",
        ("vehicle", "red", "large", "wheels", "siren"),
        "Find a red vehicle.",
        ("red", "vehicle"),
        "Which large red vehicle carries a loud siren?",
        ("large", "red", "vehicle"),
    ),
    (
        "taxi",
        ("vehicle", "yellow", "wheels", "city", "riders"),
        "Find a yellow vehicle.",
        ("yellow", "vehicle"),
        "Which yellow city vehicle drives paying riders?",
        ("yellow", "city", "vehicle"),
    ),
    (
        "tractor",
        ("vehicle", "green", "large", "wheels", "farm"),
        "Find a green vehicle.",
        ("green", "vehicle"),
        "Which large green vehicle pulls plows on a farm?",
        ("large", "green", "vehicle"),
    ),
    (
        "sailboat",
        ("vehicle", "white", "water", "wind", "floats"),
        "Find a white vehicle.",
        ("white", "vehicle"),
        "Which white water vehicle moves using wind?",
        ("white", "water", "vehicle"),
    ),
    (
        "submarine",
        ("vehicle", "blue", "water", "underwater", "metal"),
        "Find a blue vehicle.",
        ("blue", "vehicle"),
        "Which blue metal vehicle travels underwater?",
        ("blue", "underwater", "vehicle"),
    ),
    (
        "canoe",
        ("vehicle", "brown", "wooden", "water", "paddle"),
        "Find a brown vehicle.",
        ("brown", "vehicle"),
        "Which brown wooden vehicle glides on river water?",
        ("brown", "wooden", "vehicle"),
    ),
    (
        "crayon",
        ("tool", "wax", "draw_with", "red", "small"),
        "Find a tool you draw with.",
        ("tool", "draw_with"),
        "Which small red wax tool do kids draw with?",
        ("wax", "red", "draw_with"),
    ),
    (
        "paintbrush",
        ("tool", "wooden", "bristles", "paint_with", "brown"),
        "Find a wooden tool with bristles.",
        ("wooden", "bristles"),
        "Which brown wooden tool spreads paint with bristles?",
        ("brown", "wooden", "bristles"),
    ),
    (
        "handsaw",
        ("tool", "metal", "sharp", "cuts_wood", "teeth"),
        "Find a tool that cuts wood.",
        ("tool", "cuts_wood"),
        "Which sharp metal tool cuts wood with jagged teeth?",
        ("sharp", "metal", "tool"),
    ),
    (
        "spade",
        ("tool", "metal", "wooden", "digs", "garden"),
        "Find a tool that digs.",
        ("tool", "digs"),
        "Which metal wooden tool digs holes in soil?",
        ("metal", "wooden", "tool"),
    ),
    (
        "desk",
        ("furniture", "wooden", "brown", "study", "drawers"),
        "Find brown furniture.",
        ("brown", "furniture"),
        "Which brown wooden furniture has drawers for study?",
        ("brown", "wooden", "drawers"),
    ),
    (
        "couch",
        ("furniture", "blue", "soft", "large", "sit_on"),
        "Find blue furniture.",
        ("blue", "furniture"),
        "Which large soft blue furniture do families sit on?",
        ("large", "blue", "furniture"),
    ),
)


def _build_compound_items() -> tuple[CompoundLrffcItem, ...]:
    items: list[CompoundLrffcItem] = []
    for word, tags, c2, c2_req, c3, c3_req in _RAW_COMPOUND_ITEMS:
        tag_list = ", ".join(t.replace("_", " ") for t in tags)
        items.append(
            CompoundLrffcItem(
                item_id=f"comp_{word}",
                word=word,
                tags=frozenset(tags),
                comp2_cue=c2,
                comp2_required_tags=frozenset(c2_req),
                comp3_cue=c3,
                comp3_required_tags=frozenset(c3_req),
                sentences=(
                    f"a {word} has traits {tag_list} .",
                    f"{c2} the answer is {word} .",
                    f"{c3} the answer is {word} .",
                ),
            )
        )
    return tuple(items)


LRFFC_COMPOUND_ITEMS: tuple[CompoundLrffcItem, ...] = _build_compound_items()


# 28 distinct topics (3 brief-teach + 25 held-out) for Level 3E.
# Each topic has 4 rotating LRFFC questions pointing to 4 distinct related items in the book passage.
_RAW_TOPICS: tuple[tuple[str, tuple[tuple[str, str, str, FfcType, str], ...]], ...] = (
    (
        "cow",
        (
            ("where", "Where does the cow live?", "barn", FfcType.CLASS, "where"),
            ("eat", "What does the cow eat?", "hay", FfcType.FUNCTION, "what"),
            ("who", "Who milks the cow?", "farmer", FfcType.FUNCTION, "who"),
            ("product", "What drink comes from the cow?", "milk", FfcType.FEATURE, "what"),
        ),
    ),
    (
        "dog",
        (
            ("where", "Where does the dog sleep outside?", "kennel", FfcType.CLASS, "where"),
            ("eat", "What crunchy treat does the dog chew?", "bone", FfcType.FUNCTION, "what"),
            ("who", "Who checks a sick dog?", "vet", FfcType.FUNCTION, "who"),
            ("gear", "What strap clips onto the dog for a walk?", "leash", FfcType.FEATURE, "what"),
        ),
    ),
    (
        "bird",
        (
            ("where", "Where does the bird lay eggs?", "nest", FfcType.CLASS, "where"),
            ("eat", "What tiny food does the bird peck?", "seeds", FfcType.FUNCTION, "what"),
            ("part", "What covers the bird's body?", "feathers", FfcType.FEATURE, "what"),
            ("place", "Where does the bird perch high above?", "branch", FfcType.CLASS, "where"),
        ),
    ),
    (
        "bee",
        (
            ("where", "Where does the bee live?", "hive", FfcType.CLASS, "where"),
            ("make", "What sweet food does the bee make?", "honey", FfcType.FUNCTION, "what"),
            ("visit", "What colorful plant does the bee visit?", "flower", FfcType.FUNCTION, "what"),
            ("who", "Who tends beehives for honey?", "beekeeper", FfcType.FUNCTION, "who"),
        ),
    ),
    (
        "fish",
        (
            ("where", "Where does the fish swim?", "pond", FfcType.CLASS, "where"),
            ("part", "What helps the fish steer underwater?", "fin", FfcType.FEATURE, "what"),
            ("skin", "What shiny plates cover the fish?", "scales", FfcType.FEATURE, "what"),
            ("who", "Who catches fish from a boat?", "angler", FfcType.FUNCTION, "who"),
        ),
    ),
    (
        "horse",
        (
            ("where", "Where does the horse sleep at night?", "stable", FfcType.CLASS, "where"),
            ("eat", "What grain does the horse munch?", "oats", FfcType.FUNCTION, "what"),
            ("gear", "What leather seat goes on the horse?", "saddle", FfcType.FEATURE, "what"),
            ("who", "Who rides the horse in a race?", "jockey", FfcType.FUNCTION, "who"),
        ),
    ),
    (
        "chicken",
        (
            ("where", "Where does the chicken roost?", "coop", FfcType.CLASS, "where"),
            ("lay", "What breakfast food does the chicken lay?", "egg", FfcType.FUNCTION, "what"),
            ("eat", "What yellow kernels does the chicken peck?", "corn", FfcType.FUNCTION, "what"),
            ("part", "What hard mouth does the chicken peck with?", "beak", FfcType.FEATURE, "what"),
        ),
    ),
    (
        "spider",
        (
            ("where", "Where does the spider spin a trap?", "web", FfcType.CLASS, "where"),
            ("make", "What thin strand does the spider spin?", "silk", FfcType.FEATURE, "what"),
            ("catch", "What buzzing bug gets caught by the spider?", "fly", FfcType.FUNCTION, "what"),
            ("part", "What eight body parts help the spider climb?", "legs", FfcType.FEATURE, "what"),
        ),
    ),
    (
        "school",
        (
            ("who", "Who teaches lessons at school?", "teacher", FfcType.FUNCTION, "who"),
            ("where", "Where do students borrow books at school?", "library", FfcType.CLASS, "where"),
            ("carry", "What bag holds books for school?", "backpack", FfcType.FUNCTION, "what"),
            ("write", "What tool writes answers on school paper?", "pencil", FfcType.FUNCTION, "what"),
        ),
    ),
    (
        "bakery",
        (
            ("who", "Who bakes pastries at the bakery?", "baker", FfcType.FUNCTION, "who"),
            ("tool", "What hot appliance bakes loaves at the bakery?", "oven", FfcType.FUNCTION, "what"),
            ("ingredient", "What white powder makes dough at the bakery?", "flour", FfcType.FEATURE, "what"),
            ("food", "What baked loaf comes from the bakery?", "bread", FfcType.CLASS, "what"),
        ),
    ),
    (
        "hospital",
        (
            ("who", "Who treats patients at the hospital?", "doctor", FfcType.FUNCTION, "who"),
            ("vehicle", "What siren vehicle rushes to the hospital?", "ambulance", FfcType.CLASS, "what"),
            ("tool", "What covers a cut at the hospital?", "bandage", FfcType.FUNCTION, "what"),
            ("where", "Where do patients rest inside the hospital?", "ward", FfcType.CLASS, "where"),
        ),
    ),
    (
        "fire_station",
        (
            ("who", "Who puts out flames from the fire station?", "firefighter", FfcType.FUNCTION, "who"),
            ("tool", "What long tube sprays water on fires?", "hose", FfcType.FUNCTION, "what"),
            ("gear", "What hard hat protects a firefighter?", "helmet", FfcType.FEATURE, "what"),
            ("climb", "What tall tool helps firefighters reach roofs?", "ladder", FfcType.FUNCTION, "what"),
        ),
    ),
    (
        "airport",
        (
            ("who", "Who flies jets leaving the airport?", "pilot", FfcType.FUNCTION, "who"),
            ("where", "Where do airplanes accelerate at the airport?", "runway", FfcType.CLASS, "where"),
            ("carry", "What wheeled bag do travelers pack for the airport?", "suitcase", FfcType.FUNCTION, "what"),
            ("pass", "What paper lets passengers board at the airport?", "ticket", FfcType.FEATURE, "what"),
        ),
    ),
    (
        "ocean",
        (
            ("animal", "Which giant sea mammal swims in the ocean?", "whale", FfcType.CLASS, "which"),
            ("where", "Where do waves crash beside the ocean?", "shore", FfcType.CLASS, "where"),
            ("find", "What hard spiral home washes up from the ocean?", "shell", FfcType.FEATURE, "what"),
            ("vehicle", "What huge vessel crosses the ocean?", "ship", FfcType.CLASS, "what"),
        ),
    ),
    (
        "garden",
        (
            ("who", "Who plants vegetables in the garden?", "gardener", FfcType.FUNCTION, "who"),
            ("tool", "What tool digs soil in the garden?", "shovel", FfcType.FUNCTION, "what"),
            ("start", "What tiny kernel sprouts in the garden?", "seed", FfcType.FEATURE, "what"),
            ("ground", "What dark earth nourishes plants in the garden?", "soil", FfcType.CLASS, "what"),
        ),
    ),
    (
        "kitchen",
        (
            ("who", "Who cooks dinner in a restaurant kitchen?", "chef", FfcType.FUNCTION, "who"),
            ("cold", "What appliance keeps food cold in the kitchen?", "fridge", FfcType.FUNCTION, "what"),
            ("boil", "What deep metal vessel boils pasta in the kitchen?", "pot", FfcType.FUNCTION, "what"),
            ("wash", "Where do dirty dishes get washed in the kitchen?", "sink", FfcType.CLASS, "where"),
        ),
    ),
    (
        "train",
        (
            ("who", "Who punches tickets aboard the train?", "conductor", FfcType.FUNCTION, "who"),
            ("where", "Where do passengers board the train?", "station", FfcType.CLASS, "where"),
            ("path", "What steel rails guide the train?", "tracks", FfcType.FEATURE, "what"),
            ("front", "What powerful front car pulls the train?", "engine", FfcType.FEATURE, "what"),
        ),
    ),
    (
        "camping",
        (
            ("where", "Where do campers sleep at night?", "tent", FfcType.CLASS, "where"),
            ("light", "What handheld beam lights a dark campsite?", "flashlight", FfcType.FUNCTION, "what"),
            ("warm", "What glowing blaze warms campers at night?", "campfire", FfcType.FUNCTION, "what"),
            ("guide", "What dial points north while hiking?", "compass", FfcType.FUNCTION, "what"),
        ),
    ),
    (
        "winter",
        (
            ("fall", "What cold white flakes fall in winter?", "snow", FfcType.FEATURE, "what"),
            ("wear", "What warm knit wraps your neck in winter?", "scarf", FfcType.FUNCTION, "what"),
            ("ride", "What glides down hills in winter?", "sled", FfcType.FUNCTION, "what"),
            ("drink", "What hot chocolate drink warms you in winter?", "cocoa", FfcType.CLASS, "what"),
        ),
    ),
    (
        "rainstorm",
        (
            ("carry", "What folding canopy blocks falling rain?", "umbrella", FfcType.FUNCTION, "what"),
            ("wear", "What waterproof footwear splashes in puddles?", "boots", FfcType.FUNCTION, "what"),
            ("sky", "What dark mass drops rain from the sky?", "cloud", FfcType.CLASS, "what"),
            ("ground", "What shallow pool forms on streets after rain?", "puddle", FfcType.FEATURE, "what"),
        ),
    ),
    (
        "dentist",
        (
            ("who", "Who cleans and fixes teeth?", "dentist", FfcType.FUNCTION, "who"),
            ("tool", "What bristled handle scrubs teeth daily?", "toothbrush", FfcType.FUNCTION, "what"),
            ("paste", "What minty gel foams on a toothbrush?", "toothpaste", FfcType.FEATURE, "what"),
            ("string", "What thin thread cleans between teeth?", "floss", FfcType.FUNCTION, "what"),
        ),
    ),
    (
        "music",
        (
            ("who", "Who leads an orchestra with a baton?", "maestro", FfcType.FUNCTION, "who"),
            ("beat", "What round instrument do you strike with sticks?", "drum", FfcType.FUNCTION, "what"),
            ("keys", "What large instrument has black and white keys?", "piano", FfcType.FEATURE, "what"),
            ("where", "Where do musicians perform before an audience?", "stage", FfcType.CLASS, "where"),
        ),
    ),
    (
        "art",
        (
            ("who", "Who paints portraits on canvas?", "painter", FfcType.FUNCTION, "who"),
            ("stand", "What wooden frame holds a painting upright?", "easel", FfcType.FUNCTION, "what"),
            ("tool", "What bristle stick applies color to canvas?", "brush", FfcType.FUNCTION, "what"),
            ("surface", "What stretched cloth receives oil paint?", "canvas", FfcType.FEATURE, "what"),
        ),
    ),
    (
        "mail",
        (
            ("who", "Who delivers letters to homes?", "postman", FfcType.FUNCTION, "who"),
            ("where", "Where do delivered letters wait outside?", "mailbox", FfcType.CLASS, "where"),
            ("sticker", "What small square pays postage on mail?", "stamp", FfcType.FEATURE, "what"),
            ("cover", "What folded paper sleeve holds a letter?", "envelope", FfcType.FUNCTION, "what"),
        ),
    ),
    (
        "soccer",
        (
            ("who", "Who guards the net in soccer?", "goalie", FfcType.FUNCTION, "who"),
            ("where", "Where is a soccer match played?", "field", FfcType.CLASS, "where"),
            ("kick", "What round object do soccer players kick?", "ball", FfcType.FUNCTION, "what"),
            ("signal", "What loud tool does the soccer referee blow?", "whistle", FfcType.FUNCTION, "what"),
        ),
    ),
    (
        "space",
        (
            ("who", "Who travels beyond Earth into space?", "astronaut", FfcType.FUNCTION, "who"),
            ("vehicle", "What spacecraft launches off a launchpad?", "rocket", FfcType.CLASS, "what"),
            ("orb", "What rocky satellite orbits Earth at night?", "moon", FfcType.FEATURE, "what"),
            ("tool", "What lens tube lets people view distant stars?", "telescope", FfcType.FUNCTION, "what"),
        ),
    ),
    (
        "construction",
        (
            ("who", "Who frames walls and roofs with wood?", "carpenter", FfcType.FUNCTION, "who"),
            ("tool", "What heavy tool drives nails into wood?", "hammer", FfcType.FUNCTION, "what"),
            ("fastener", "What pointed metal pin holds boards together?", "nail", FfcType.FEATURE, "what"),
            ("material", "What baked clay block builds sturdy walls?", "brick", FfcType.CLASS, "what"),
        ),
    ),
    (
        "picnic",
        (
            ("carry", "What woven container carries picnic food?", "basket", FfcType.FUNCTION, "what"),
            ("spread", "What checkered cloth spreads on picnic grass?", "blanket", FfcType.FUNCTION, "what"),
            ("where", "Where do families spread a picnic outside?", "park", FfcType.CLASS, "where"),
            ("drink", "What cold citrus drink fills a picnic pitcher?", "lemonade", FfcType.CLASS, "what"),
        ),
    ),
)


def _build_topics() -> tuple[LrffcTopic, ...]:
    topics: list[LrffcTopic] = []
    for topic_name, raw_qs in _RAW_TOPICS:
        qs: list[TopicQuestion] = []
        sents: list[str] = []
        for cue_id, cue_text, target_word, ffc_type, wh_word in raw_qs:
            # Tag is specific to (topic, target_word) so none of the other 3 sibling targets conflict.
            conflict = frozenset({f"topic_{topic_name}_{cue_id}", f"word_{target_word}"})
            qs.append(
                TopicQuestion(
                    cue_id=cue_id,
                    cue_text=cue_text,
                    target_word=target_word,
                    ffc_type=ffc_type,
                    wh_word=wh_word,
                    conflict_tags=conflict,
                )
            )
            sents.append(f"about {topic_name} : {cue_text.lower()} the answer is {target_word} .")
        topics.append(
            LrffcTopic(
                topic_id=f"topic_{topic_name}",
                topic_name=topic_name,
                questions=(qs[0], qs[1], qs[2], qs[3]),
                sentences=tuple(sents),
            )
        )
    return tuple(topics)


LRFFC_TOPICS: tuple[LrffcTopic, ...] = _build_topics()


# 112 distinct everyday items (10 brief-teach + 102 held-out -> 102 x 10 = 1,020 unique cues)
# powering Level 3F (1,000 distinct LRFFC responses) with full tag-based unambiguity.
# Tuple fields: (word, domain, class_label, func1, func2, feat1, feat2, location)
_RAW_ACCUMULATED_ITEMS: tuple[tuple[str, str, str, str, str, str, str, str], ...] = (
    # animals (16)
    ("dog", "animals", "animal", "barks loudly", "fetches sticks", "four paws", "a wagging tail", "a backyard"),
    (
        "cat",
        "animals",
        "animal",
        "purrs softly",
        "chases mice",
        "long whiskers",
        "retractable claws",
        "a sunny windowsill",
    ),
    ("cow", "animals", "animal", "gives milk", "moos in barns", "black spots", "sturdy hooves", "a dairy pasture"),
    ("pig", "animals", "animal", "oinks loudly", "rolls in mud", "a curly tail", "a flat snout", "a farm pen"),
    (
        "sheep",
        "animals",
        "animal",
        "grows wool",
        "baas in fields",
        "a fluffy fleece",
        "cloven hooves",
        "a green meadow",
    ),
    (
        "horse",
        "animals",
        "animal",
        "gallops fast",
        "pulls carts",
        "a flowing mane",
        "iron horseshoes",
        "a wooden stable",
    ),
    ("duck", "animals", "animal", "quacks loudly", "paddles on ponds", "a flat bill", "webbed feet", "a reed pond"),
    (
        "owl",
        "animals",
        "animal",
        "hoots at night",
        "hunts in darkness",
        "round golden eyes",
        "silent feathers",
        "a hollow oak",
    ),
    ("frog", "animals", "animal", "hops far", "croaks at dusk", "smooth green skin", "a sticky tongue", "a lily pad"),
    (
        "bee",
        "animals",
        "animal",
        "makes honey",
        "pollinates blooms",
        "yellow black stripes",
        "tiny buzzing wings",
        "a honeycomb hive",
    ),
    (
        "lion",
        "animals",
        "animal",
        "roars fiercely",
        "hunts in prides",
        "a golden mane",
        "sharp fangs",
        "a grassy savanna",
    ),
    (
        "elephant",
        "animals",
        "animal",
        "sprays water",
        "lifts heavy logs",
        "a long trunk",
        "ivory tusks",
        "a watering hole",
    ),
    (
        "giraffe",
        "animals",
        "animal",
        "reaches treetops",
        "munches acacia leaves",
        "a towering neck",
        "brown patch spots",
        "tall savanna trees",
    ),
    (
        "penguin",
        "animals",
        "animal",
        "waddles on ice",
        "dives for fish",
        "tuxedo feathers",
        "flipper wings",
        "an icy coast",
    ),
    (
        "shark",
        "animals",
        "animal",
        "patrols reefs",
        "hunts deep fish",
        "a dorsal fin",
        "rows of sharp teeth",
        "deep ocean currents",
    ),
    (
        "camel",
        "animals",
        "animal",
        "crosses dry dunes",
        "carries desert packs",
        "a curved hump",
        "long sandy lashes",
        "a desert oasis",
    ),
    # foods (16)
    ("apple", "food", "food", "crunches in snacks", "bakes in pies", "shiny red skin", "a seeded core", "an orchard"),
    (
        "banana",
        "food",
        "food",
        "peels easily",
        "blends in smoothies",
        "a curved yellow peel",
        "soft sweet flesh",
        "a tropical bunch",
    ),
    (
        "bread",
        "food",
        "food",
        "toasts at breakfast",
        "holds sandwich fillings",
        "a brown crust",
        "a soft crumb",
        "a bakery shelf",
    ),
    (
        "cheese",
        "food",
        "food",
        "melts on pizza",
        "grates over pasta",
        "a yellow dairy wedge",
        "a savory flavor",
        "a deli counter",
    ),
    (
        "carrot",
        "food",
        "food",
        "crunches in salads",
        "simmers in stews",
        "a long orange root",
        "a feathery green top",
        "a vegetable patch",
    ),
    (
        "cookie",
        "food",
        "food",
        "dunks in milk",
        "bakes on trays",
        "chocolate chips",
        "a sweet round disc",
        "a cookie jar",
    ),
    (
        "pasta",
        "food",
        "food",
        "boils in pots",
        "twirls on forks",
        "twisted wheat noodles",
        "a tender bite",
        "an Italian pantry",
    ),
    (
        "grape",
        "food",
        "food",
        "dries into raisins",
        "presses into juice",
        "purple berry clusters",
        "a juicy skin",
        "a sunny vineyard",
    ),
    (
        "peach",
        "food",
        "food",
        "slices for cobblers",
        "sweetens summer pies",
        "fuzzy orange skin",
        "a hard inner pit",
        "a peach orchard",
    ),
    (
        "lemon",
        "food",
        "food",
        "flavors cold drinks",
        "seasons baked fish",
        "bright yellow rind",
        "a tart citrus tang",
        "a citrus grove",
    ),
    (
        "corn",
        "food",
        "food",
        "pops into snacks",
        "roasts on grills",
        "rows of yellow kernels",
        "a leafy green husk",
        "a tall cornfield",
    ),
    (
        "potato",
        "food",
        "food",
        "mashes with butter",
        "bakes in foil",
        "brown earthy skin",
        "starchy white flesh",
        "a root cellar",
    ),
    (
        "tomato",
        "food",
        "food",
        "simmers into sauce",
        "slices onto burgers",
        "glossy red skin",
        "juicy seed pockets",
        "a garden trellis",
    ),
    (
        "muffin",
        "food",
        "food",
        "pairs with morning tea",
        "bakes in tins",
        "a domed crumb top",
        "a pleated paper liner",
        "a cafe display",
    ),
    (
        "pretzel",
        "food",
        "food",
        "crunches with mustard",
        "twists before baking",
        "coarse salt crystals",
        "a knotted brown loop",
        "a snack cart",
    ),
    (
        "yogurt",
        "food",
        "food",
        "swirls with berries",
        "chills in cups",
        "creamy cultured dairy",
        "a tangy spoonful",
        "a dairy aisle",
    ),
    # drinks (14)
    (
        "water",
        "drink",
        "drink",
        "quenches thirst",
        "hydrates garden plants",
        "clear tasteless liquid",
        "cool flowing drops",
        "a kitchen faucet",
    ),
    (
        "milk",
        "drink",
        "drink",
        "pours on cereal",
        "strengthens growing bones",
        "cold white dairy",
        "a smooth creamy pour",
        "a fridge carton",
    ),
    (
        "juice",
        "drink",
        "drink",
        "squeezes from oranges",
        "brightens morning meals",
        "sweet fruity flavor",
        "pulp filled citrus",
        "a breakfast pitcher",
    ),
    (
        "tea",
        "drink",
        "drink",
        "steeps in teapots",
        "soothes a sore throat",
        "fragrant dried leaves",
        "amber herbal liquid",
        "a porcelain teapot",
    ),
    (
        "cocoa",
        "drink",
        "drink",
        "warms snowy days",
        "melts mini marshmallows",
        "rich chocolate taste",
        "steaming brown froth",
        "a winter lodge",
    ),
    (
        "lemonade",
        "drink",
        "drink",
        "cools hot summers",
        "sells at sidewalk stands",
        "tart yellow citrus",
        "chilled sugary ice",
        "a sunny stand",
    ),
    (
        "coffee",
        "drink",
        "drink",
        "wakes sleepy mornings",
        "brews in drip pots",
        "dark roasted beans",
        "a bold bitter aroma",
        "a coffee roastery",
    ),
    (
        "broth",
        "drink",
        "drink",
        "soothes winter colds",
        "simmers soup stock",
        "golden savory liquid",
        "warm salty herbs",
        "a soup kettle",
    ),
    (
        "cider",
        "drink",
        "drink",
        "warms autumn nights",
        "presses crisp apples",
        "spiced cinnamon aroma",
        "cloudy amber juice",
        "an autumn mill",
    ),
    (
        "smoothie",
        "drink",
        "drink",
        "blends frozen berries",
        "fuels after workouts",
        "thick chilled fruit",
        "a colorful straw cup",
        "a juice bar",
    ),
    (
        "milkshake",
        "drink",
        "drink",
        "whips ice cream",
        "tops diner meals",
        "thick frosted swirl",
        "a whipped cream cap",
        "a retro diner",
    ),
    (
        "soda",
        "drink",
        "drink",
        "fizzes over ice",
        "pops open from cans",
        "sparkling tiny bubbles",
        "sweet carbonated syrup",
        "a vending machine",
    ),
    (
        "espresso",
        "drink",
        "drink",
        "powers tiny cups",
        "bases foamy lattes",
        "velvety golden crema",
        "concentrated dark roast",
        "an espresso bar",
    ),
    (
        "nectar",
        "drink",
        "drink",
        "sweetens fruit punch",
        "feeds hovering hummingbirds",
        "thick golden fruit juice",
        "floral sugary drops",
        "a tropical market",
    ),
    # vehicles (14)
    (
        "car",
        "vehicles",
        "vehicle",
        "drives on highways",
        "commutes to work",
        "four rubber tires",
        "a rear luggage trunk",
        "a paved garage",
    ),
    (
        "boat",
        "vehicles",
        "vehicle",
        "floats across harbors",
        "catches lake breezes",
        "a curved waterproof hull",
        "a billowing canvas sail",
        "a wooden marina",
    ),
    (
        "plane",
        "vehicles",
        "vehicle",
        "flies above clouds",
        "crosses wide oceans",
        "wide aluminum wings",
        "roaring jet engines",
        "an airport tarmac",
    ),
    (
        "bike",
        "vehicles",
        "vehicle",
        "pedals down trails",
        "balances on two wheels",
        "metal handlebars",
        "a linked drive chain",
        "a bike rack",
    ),
    (
        "train",
        "vehicles",
        "vehicle",
        "chugs on steel rails",
        "hauls freight cars",
        "a front locomotive",
        "coupled rail coaches",
        "a rail depot",
    ),
    (
        "sled",
        "vehicles",
        "vehicle",
        "glides down snow hills",
        "coasts over frost",
        "curved steel runners",
        "a wooden slatted deck",
        "a snowy slope",
    ),
    (
        "rocket",
        "vehicles",
        "vehicle",
        "launches into orbit",
        "carries satellites upward",
        "a pointed nose cone",
        "fiery booster thrusters",
        "a space launchpad",
    ),
    (
        "bus",
        "vehicles",
        "vehicle",
        "takes students to school",
        "stops along city routes",
        "long rows of seats",
        "folding entry doors",
        "a bus terminal",
    ),
    (
        "tractor",
        "vehicles",
        "vehicle",
        "plows farm furrows",
        "tows heavy hay wagons",
        "giant treaded rear wheels",
        "an open farm cab",
        "a muddy barnyard",
    ),
    (
        "canoe",
        "vehicles",
        "vehicle",
        "paddles quiet creeks",
        "glides through reeds",
        "pointed narrow ends",
        "lightweight wooden ribs",
        "a river dock",
    ),
    (
        "helicopter",
        "vehicles",
        "vehicle",
        "hovers midair",
        "rescues mountain hikers",
        "spinning overhead rotors",
        "landing skids below",
        "a rooftop helipad",
    ),
    (
        "submarine",
        "vehicles",
        "vehicle",
        "dives below waves",
        "explores ocean trenches",
        "a steel pressure hull",
        "a rising periscope",
        "a naval harbor",
    ),
    (
        "ambulance",
        "vehicles",
        "vehicle",
        "rushes injured people",
        "flashes emergency lights",
        "a wailing roof siren",
        "a medical stretcher bay",
        "a hospital bay",
    ),
    (
        "scooter",
        "vehicles",
        "vehicle",
        "kicks along sidewalks",
        "folds for carrying",
        "a narrow standing deck",
        "small polyurethane wheels",
        "a paved parkway",
    ),
    # tools (14)
    (
        "scissors",
        "tools",
        "tool",
        "cuts craft paper",
        "trims cloth ribbon",
        "two pivoted blades",
        "twin finger loops",
        "a craft drawer",
    ),
    (
        "hammer",
        "tools",
        "tool",
        "pounds iron nails",
        "pulls bent spikes",
        "a curved metal claw",
        "a solid hickory grip",
        "a carpenter toolbox",
    ),
    (
        "broom",
        "tools",
        "tool",
        "sweeps dusty floors",
        "gathers fallen crumbs",
        "a long wooden stick",
        "stiff sweeping bristles",
        "a utility closet",
    ),
    (
        "saw",
        "tools",
        "tool",
        "slices wooden planks",
        "cuts thick branches",
        "a flat steel blade",
        "jagged cutting teeth",
        "a woodshop bench",
    ),
    (
        "wrench",
        "tools",
        "tool",
        "tightens hex bolts",
        "loosens rusty pipes",
        "a curved steel jaw",
        "a forged metal shaft",
        "a mechanic chest",
    ),
    (
        "shovel",
        "tools",
        "tool",
        "digs garden holes",
        "scoops heavy snow",
        "a broad steel scoop",
        "a sturdy D handle",
        "a garden shed",
    ),
    (
        "needle",
        "tools",
        "tool",
        "stitches torn hems",
        "pulls cotton thread",
        "a sharp silver tip",
        "a tiny thread eye",
        "a sewing pincushion",
    ),
    (
        "ruler",
        "tools",
        "tool",
        "measures straight inches",
        "guides neat margins",
        "numbered tick marks",
        "a flat straight edge",
        "a school pencilbox",
    ),
    (
        "drill",
        "tools",
        "tool",
        "bores round holes",
        "drives wood screws",
        "a spinning metal bit",
        "a rechargeable battery grip",
        "a workshop pegboard",
    ),
    (
        "pliers",
        "tools",
        "tool",
        "bends stiff wire",
        "grips tiny pins",
        "hinged serrated jaws",
        "rubberized twin handles",
        "a repair bench",
    ),
    (
        "trowel",
        "tools",
        "tool",
        "transplants seedlings",
        "scoops potting soil",
        "a pointed scoop blade",
        "a short palm handle",
        "a potting bench",
    ),
    (
        "rake",
        "tools",
        "tool",
        "gathers autumn leaves",
        "levels loose gravel",
        "fan shaped metal tines",
        "a slender wooden pole",
        "a backyard fence",
    ),
    (
        "flashlight",
        "tools",
        "tool",
        "illuminates dark paths",
        "shines during blackouts",
        "a bright LED lens",
        "a cylindrical battery tube",
        "a bedside drawer",
    ),
    (
        "compass",
        "tools",
        "tool",
        "points magnetic north",
        "guides trail hikers",
        "a spinning red needle",
        "degree markings around dial",
        "a hiker pack",
    ),
    # clothing (12)
    (
        "coat",
        "clothing",
        "clothing",
        "warms winter walks",
        "blocks icy gusts",
        "thick padded sleeves",
        "a heavy front zipper",
        "a hallway coatrack",
    ),
    (
        "hat",
        "clothing",
        "clothing",
        "shades sunny faces",
        "covers chilly heads",
        "a round fitted crown",
        "a wide sun brim",
        "a hat shelf",
    ),
    (
        "boots",
        "clothing",
        "clothing",
        "splashes rain puddles",
        "tramps muddy trails",
        "tall waterproof ankles",
        "thick lugged soles",
        "a mudroom mat",
    ),
    (
        "gloves",
        "clothing",
        "clothing",
        "warms cold fingers",
        "grips snowy sleds",
        "five knitted digits",
        "snug wrist cuffs",
        "a winter bin",
    ),
    (
        "scarf",
        "clothing",
        "clothing",
        "wraps chilly necks",
        "blocks crisp wind",
        "a long woven strip",
        "tasseled fringed ends",
        "a hall hook",
    ),
    (
        "belt",
        "clothing",
        "clothing",
        "holds loose pants",
        "cinches waistlines",
        "punched leather holes",
        "a shiny metal buckle",
        "a bedroom closet",
    ),
    (
        "socks",
        "clothing",
        "clothing",
        "cushions tired heels",
        "warms toes in shoes",
        "stretchy cotton cuffs",
        "matched knit pairs",
        "a top dresser",
    ),
    (
        "glasses",
        "clothing",
        "clothing",
        "sharpens blurry print",
        "focuses distant signs",
        "two clear curved lenses",
        "hinged ear frames",
        "a nightstand case",
    ),
    (
        "apron",
        "clothing",
        "clothing",
        "shields shirts from flour",
        "holds cooking spoons",
        "tied waist strings",
        "a wide front pocket",
        "a kitchen hook",
    ),
    (
        "sweater",
        "clothing",
        "clothing",
        "layers autumn outfits",
        "traps cozy warmth",
        "soft cable knit yarn",
        "ribbed sleeve cuffs",
        "a folded drawer",
    ),
    (
        "mittens",
        "clothing",
        "clothing",
        "keeps thumbs cozy",
        "builds snowy forts",
        "a single thumb pouch",
        "fleece lined palms",
        "a coat pocket",
    ),
    (
        "sandals",
        "clothing",
        "clothing",
        "cools summer feet",
        "walks sandy beaches",
        "open breezy straps",
        "flat cushioned footbeds",
        "a beach tote",
    ),
    # furniture (14)
    (
        "chair",
        "furniture",
        "piece of furniture",
        "seats dinner guests",
        "supports desk work",
        "four sturdy legs",
        "an upright backrest",
        "a dining room",
    ),
    (
        "bed",
        "furniture",
        "piece of furniture",
        "holds sleeping people",
        "supports nightly rest",
        "a cushioned mattress",
        "layered soft pillows",
        "a quiet bedroom",
    ),
    (
        "table",
        "furniture",
        "piece of furniture",
        "holds dinner plates",
        "gathers families for meals",
        "a wide flat wooden top",
        "four tall corner legs",
        "a dining room",
    ),
    (
        "sofa",
        "furniture",
        "piece of furniture",
        "seats several movie watchers",
        "offers afternoon naps",
        "plush padded cushions",
        "wide upholstered armrests",
        "a living room",
    ),
    (
        "desk",
        "furniture",
        "piece of furniture",
        "holds homework notebooks",
        "supports a study computer",
        "a flat writing surface",
        "side stationery drawers",
        "a home office",
    ),
    (
        "shelf",
        "furniture",
        "piece of furniture",
        "displays framed photos",
        "lines up storybooks",
        "a flat wooden board",
        "sturdy wall brackets",
        "a study wall",
    ),
    (
        "stool",
        "furniture",
        "piece of furniture",
        "boosts reach to counters",
        "seats counter diners",
        "a round backless top",
        "short braced wooden legs",
        "a kitchen counter",
    ),
    (
        "dresser",
        "furniture",
        "piece of furniture",
        "stores folded sweaters",
        "organizes bedroom socks",
        "stacked pull-out drawers",
        "matching brass drawer knobs",
        "a bedroom wall",
    ),
    (
        "bench",
        "furniture",
        "piece of furniture",
        "seats waiting park walkers",
        "holds shoes in entryways",
        "a long slatted plank",
        "sturdy iron end legs",
        "a hallway entry",
    ),
    (
        "cabinet",
        "furniture",
        "piece of furniture",
        "stores stacked dishware",
        "hides pantry supplies",
        "hinged wooden doors",
        "adjustable inner shelves",
        "a kitchen wall",
    ),
    (
        "crib",
        "furniture",
        "piece of furniture",
        "keeps sleeping infants safe",
        "cradles napping babies",
        "slatted vertical guard rails",
        "a snug baby mattress",
        "a baby nursery",
    ),
    (
        "bookcase",
        "furniture",
        "piece of furniture",
        "houses entire novel collections",
        "organizes tall reference volumes",
        "five stacked open tiers",
        "a tall wooden frame",
        "a reading room",
    ),
    (
        "wardrobe",
        "furniture",
        "piece of furniture",
        "hangs winter coats upright",
        "keeps formal outfits neat",
        "tall double closet doors",
        "an inner hanging rod",
        "a guest bedroom",
    ),
    (
        "nightstand",
        "furniture",
        "piece of furniture",
        "holds a bedside alarm",
        "keeps bedtime glasses handy",
        "a compact square tabletop",
        "a single bedside drawer",
        "a bed corner",
    ),
    # people (12)
    (
        "doctor",
        "people",
        "person",
        "heals sick patients",
        "listens to heartbeats",
        "a crisp white coat",
        "a draped stethoscope",
        "a medical clinic",
    ),
    (
        "baker",
        "people",
        "person",
        "kneads bread dough",
        "frosts birthday cakes",
        "a tall pleated hat",
        "a flour dusted apron",
        "a warm bakery",
    ),
    (
        "pilot",
        "people",
        "person",
        "flies passenger jets",
        "checks cockpit gauges",
        "a gold wings badge",
        "a radio headset",
        "an airplane cockpit",
    ),
    (
        "teacher",
        "people",
        "person",
        "explains math lessons",
        "guides curious students",
        "a classroom chalkboard",
        "graded lesson plans",
        "a bright schoolroom",
    ),
    (
        "farmer",
        "people",
        "person",
        "harvests ripe crops",
        "feeds barn livestock",
        "sturdy denim overalls",
        "a woven straw hat",
        "a sunny farm",
    ),
    (
        "dentist",
        "people",
        "person",
        "polishes smiling teeth",
        "fills tiny cavities",
        "an angled tooth mirror",
        "a bright exam lamp",
        "a dental office",
    ),
    (
        "sailor",
        "people",
        "person",
        "steers ocean ships",
        "ties nautical knots",
        "an anchor navy cap",
        "a weathered sea jacket",
        "a ship deck",
    ),
    (
        "painter",
        "people",
        "person",
        "mixes bright pigments",
        "creates canvas art",
        "a wooden paint palette",
        "stained studio brushes",
        "an art studio",
    ),
    (
        "firefighter",
        "people",
        "person",
        "sprays roaring flames",
        "rescues trapped families",
        "a yellow fire helmet",
        "heavy turnout gear",
        "a fire station",
    ),
    (
        "chef",
        "people",
        "person",
        "simmers gourmet sauces",
        "plates restaurant meals",
        "a double breasted jacket",
        "a sharp chopping knife",
        "a busy kitchen",
    ),
    (
        "librarian",
        "people",
        "person",
        "catalogs new books",
        "recommends good reads",
        "organized book carts",
        "quiet reading shelves",
        "a public library",
    ),
    (
        "carpenter",
        "people",
        "person",
        "frames timber houses",
        "builds oak cabinets",
        "a leather tool belt",
        "a tucked carpenter pencil",
        "a building site",
    ),
)


def _indefinite(phrase: str) -> str:
    return f"an {phrase}" if phrase[:1].lower() in "aeiou" else f"a {phrase}"


def _build_accumulated_items() -> tuple[AccumulatedLrffcItem, ...]:
    items: list[AccumulatedLrffcItem] = []
    for word, domain, cls_lbl, fn1, fn2, ft1, ft2, loc in _RAW_ACCUMULATED_ITEMS:
        uniq = f"acc_{word}"
        dom_tag = f"dom_{domain}"
        tags = frozenset({uniq, dom_tag})
        a_cls = _indefinite(cls_lbl)
        cues: tuple[tuple[str, FfcType, frozenset[str]], ...] = (
            (f"Find {a_cls} in the array.", FfcType.CLASS, frozenset({dom_tag})),
            (f"One example of {a_cls} is a ...", FfcType.CLASS, frozenset({dom_tag})),
            (f"The one that {fn1} is a ...", FfcType.FUNCTION, frozenset({uniq})),
            (f"Which {cls_lbl} {fn1}?", FfcType.FUNCTION, frozenset({uniq})),
            (f"What {fn2}?", FfcType.FUNCTION, frozenset({uniq})),
            (f"The one with {ft1} is a ...", FfcType.FEATURE, frozenset({uniq})),
            (f"Which one has {ft1}?", FfcType.FEATURE, frozenset({uniq})),
            (f"What has {ft2}?", FfcType.FEATURE, frozenset({uniq})),
            (f"Which {cls_lbl} belongs around {loc}?", FfcType.CLASS, frozenset({uniq})),
            (f"Which {cls_lbl} has {ft1} and {fn1}?", FfcType.FEATURE, frozenset({uniq})),
        )
        sents = (
            f"a {word} is {a_cls} found around {loc} .",
            f"a {word} {fn1} and {fn2} .",
            f"a {word} has {ft1} and {ft2} .",
        )
        items.append(
            AccumulatedLrffcItem(
                item_id=uniq,
                word=word,
                domain=domain,
                class_label=cls_lbl,
                tags=tags,
                cues=cues,
                sentences=sents,
            )
        )
    return tuple(items)


LRFFC_ACCUMULATED_ITEMS: tuple[AccumulatedLrffcItem, ...] = _build_accumulated_items()


def build_lrffc_level3_corpus() -> tuple[str, ...]:
    """Return plain-text sentences teaching all Level 3B, 3C, 3E, and 3F concepts."""
    corpus: list[str] = []
    for item in LRFFC_COMPOUND_ITEMS:
        corpus.extend(item.sentences)
    for topic in LRFFC_TOPICS:
        corpus.extend(topic.sentences)
    for acc in LRFFC_ACCUMULATED_ITEMS:
        corpus.extend(acc.sentences)
    return tuple(corpus)
