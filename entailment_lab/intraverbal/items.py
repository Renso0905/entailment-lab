"""Non-personal Intraverbal item banks (Levels 2A-2D and 3A 300-item bank) and plain-text corpus."""

from __future__ import annotations

from dataclasses import dataclass

from entailment_lab.lrffc.level3 import LRFFC_ACCUMULATED_ITEMS


@dataclass(frozen=True)
class IntraverbalQA:
    """One plain-text intraverbal stimulus-response item with canonical accepted answers."""

    item_id: str
    category: str  # "fun_fill_in" | "fill_in" | "what" | "who" | "where" | "accumulated"
    prompt_text: str
    acceptable_answers: tuple[str, ...]
    corpus_sentence: str


def _qa(
    item_id: str,
    category: str,
    prompt_text: str,
    answers: tuple[str, ...],
    corpus_sentence: str | None = None,
) -> IntraverbalQA:
    sent = corpus_sentence or f"{prompt_text} {answers[0]} ."
    return IntraverbalQA(
        item_id=item_id,
        category=category,
        prompt_text=prompt_text,
        acceptable_answers=answers,
        corpus_sentence=sent,
    )


# --- LEVEL 2A: 14 fun / song / social / sound fill-in phrases (4 teach + 10 held-out) ---
LEVEL_2A_FILL_INS: tuple[IntraverbalQA, ...] = (
    _qa("iv2a_star", "fun_fill_in", "Twinkle, twinkle, little ...", ("star",), "twinkle twinkle little star ."),
    _qa("iv2a_peekaboo", "fun_fill_in", "Peek-a-...", ("boo",), "peek a boo is a fun game ."),
    _qa("iv2a_go", "fun_fill_in", "Ready, set, ...", ("go",), "ready set go starts a race ."),
    _qa("iv2a_dog", "fun_fill_in", "A dog says ...", ("woof", "bark"), "a dog says woof and bark ."),
    _qa("iv2a_cow", "fun_fill_in", "A cow says ...", ("moo",), "a cow says moo in the barn ."),
    _qa("iv2a_cat", "fun_fill_in", "A cat says ...", ("meow", "purr"), "a cat says meow and purr ."),
    _qa("iv2a_duck", "fun_fill_in", "A duck says ...", ("quack",), "a duck says quack on the pond ."),
    _qa("iv2a_clock", "fun_fill_in", "A clock goes tick ...", ("tock",), "a clock goes tick tock ."),
    _qa("iv2a_boat", "fun_fill_in", "Row, row, row your ...", ("boat",), "row row row your boat gently ."),
    _qa("iv2a_farm", "fun_fill_in", "Old MacDonald had a ...", ("farm",), "old macdonald had a farm ."),
    _qa("iv2a_wall", "fun_fill_in", "Humpty Dumpty sat on a ...", ("wall",), "humpty dumpty sat on a wall ."),
    _qa("iv2a_there", "fun_fill_in", "Knock, knock, who is ...", ("there",), "knock knock who is there ."),
    _qa("iv2a_train", "fun_fill_in", "A train goes choo ...", ("choo",), "a train goes choo choo ."),
    _qa(
        "iv2a_round",
        "fun_fill_in",
        "The wheels on the bus go round and ...",
        ("round",),
        "the wheels on the bus go round and round .",
    ),
)

# --- LEVEL 2B: 30 non-song everyday fill-in phrases (5 teach + 25 held-out) ---
LEVEL_2B_FILL_INS: tuple[IntraverbalQA, ...] = (
    _qa("iv2b_eat", "fill_in", "You eat ...", ("food", "apple", "bread", "dinner", "lunch", "snacks")),
    _qa("iv2b_sleep", "fill_in", "You sleep in a ...", ("bed",)),
    _qa("iv2b_socks", "fill_in", "Shoes and ...", ("socks",)),
    _qa("iv2b_pepper", "fill_in", "Salt and ...", ("pepper",)),
    _qa("iv2b_jelly", "fill_in", "Peanut butter and ...", ("jelly", "jam")),
    _qa("iv2b_teeth", "fill_in", "You brush your ...", ("teeth", "hair")),
    _qa("iv2b_hands", "fill_in", "You wash your ...", ("hands", "face")),
    _qa("iv2b_sit", "fill_in", "You sit on a ...", ("chair", "bench", "sofa", "couch")),
    _qa("iv2b_cut", "fill_in", "You cut paper with ...", ("scissors",)),
    _qa("iv2b_read", "fill_in", "You read a ...", ("book", "story")),
    _qa("iv2b_write", "fill_in", "You write with a ...", ("pencil", "pen")),
    _qa("iv2b_drink", "fill_in", "You drink from a ...", ("cup", "glass", "mug")),
    _qa("iv2b_spoon", "fill_in", "Fork and ...", ("spoon", "knife")),
    _qa("iv2b_moon", "fill_in", "The sun and the ...", ("moon",)),
    _qa("iv2b_night", "fill_in", "Day and ...", ("night",)),
    _qa("iv2b_cold", "fill_in", "Hot and ...", ("cold",)),
    _qa("iv2b_down", "fill_in", "Up and ...", ("down",)),
    _qa("iv2b_out", "fill_in", "In and ...", ("out",)),
    _qa("iv2b_small", "fill_in", "Big and ...", ("small", "little")),
    _qa("iv2b_slow", "fill_in", "Fast and ...", ("slow",)),
    _qa("iv2b_sweep", "fill_in", "You sweep the floor with a ...", ("broom",)),
    _qa("iv2b_pound", "fill_in", "You pound nails with a ...", ("hammer",)),
    _qa("iv2b_door", "fill_in", "You unlock a door with a ...", ("key",)),
    _qa("iv2b_rain", "fill_in", "You stay dry in the rain under an ...", ("umbrella",)),
    _qa("iv2b_head", "fill_in", "You wear a hat on your ...", ("head",)),
    _qa("iv2b_neck", "fill_in", "You wrap a scarf around your ...", ("neck",)),
    _qa("iv2b_water", "fill_in", "Fish swim in ...", ("water", "ponds", "oceans")),
    _qa("iv2b_sky", "fill_in", "Birds fly in the ...", ("sky", "air")),
    _qa("iv2b_snow", "fill_in", "In winter you build a ...", ("snowman", "fort")),
    _qa("iv2b_soap", "fill_in", "You make bubbles with water and ...", ("soap",)),
)

# --- LEVEL 2C: 30 non-personal What questions (5 teach + 25 held-out) ---
LEVEL_2C_WHAT_QUESTIONS: tuple[IntraverbalQA, ...] = (
    _qa(
        "iv2c_eat",
        "what",
        "What do people eat for breakfast?",
        ("cereal", "toast", "eggs", "oatmeal", "bread", "pancakes", "fruit"),
    ),
    _qa("iv2c_drink", "what", "What do people drink when thirsty?", ("water", "milk", "juice", "tea", "lemonade")),
    _qa("iv2c_sky", "what", "What shines bright in the daytime sky?", ("sun",)),
    _qa("iv2c_night", "what", "What shines in the sky at night?", ("moon", "stars")),
    _qa("iv2c_rain", "what", "What falls from dark clouds during a storm?", ("rain", "water", "hail")),
    _qa("iv2c_winter", "what", "What cold white flakes fall in winter?", ("snow", "snowflakes")),
    _qa("iv2c_feet", "what", "What do people wear on their feet?", ("shoes", "socks", "boots", "sandals")),
    _qa("iv2c_hands", "what", "What keeps hands warm in winter?", ("gloves", "mittens")),
    _qa("iv2c_time", "what", "What tells the hours and minutes on a wall?", ("clock", "watch")),
    _qa("iv2c_dark", "what", "What lights up a dark bedroom?", ("lamp", "light", "flashlight")),
    _qa("iv2c_bread", "what", "What appliance bakes loaves of bread?", ("oven",)),
    _qa("iv2c_cold_food", "what", "What kitchen appliance keeps milk cold?", ("fridge", "refrigerator")),
    _qa("iv2c_grass", "what", "What color is healthy summer grass?", ("green",)),
    _qa("iv2c_banana", "what", "What color is a ripe banana?", ("yellow",)),
    _qa("iv2c_bee", "what", "What sweet food do bees make?", ("honey",)),
    _qa("iv2c_cow", "what", "What white drink comes from dairy cows?", ("milk",)),
    _qa("iv2c_chicken", "what", "What breakfast food do hens lay?", ("eggs", "egg")),
    _qa("iv2c_sheep", "what", "What warm fiber comes from sheep?", ("wool", "fleece")),
    _qa("iv2c_dig", "what", "What tool digs holes in garden soil?", ("shovel", "spade", "trowel")),
    _qa("iv2c_measure", "what", "What tool measures straight inches?", ("ruler",)),
    _qa("iv2c_sew", "what", "What pulls thread through torn cloth?", ("needle",)),
    _qa("iv2c_sail", "what", "What vehicle floats across a harbor?", ("boat", "ship", "sailboat")),
    _qa("iv2c_tracks", "what", "What vehicle rolls along steel tracks?", ("train",)),
    _qa("iv2c_orbit", "what", "What vehicle launches astronauts into space?", ("rocket",)),
    _qa("iv2c_bicycle", "what", "What has two pedals and handlebars?", ("bike", "bicycle")),
    _qa("iv2c_elephant", "what", "What large animal has a long trunk?", ("elephant",)),
    _qa("iv2c_giraffe", "what", "What tall spotted animal eats treetop leaves?", ("giraffe",)),
    _qa("iv2c_spider", "what", "What does a spider spin to catch bugs?", ("web", "silk")),
    _qa("iv2c_plant", "what", "What tiny kernel grows into a flower?", ("seed",)),
    _qa("iv2c_mail", "what", "What paper sleeve holds a mailed letter?", ("envelope",)),
)

# --- LEVEL 2D: 30 strictly non-personal Who & Where questions (15 who + 15 where; 5 teach + 25 held-out) ---
LEVEL_2D_WHO_WHERE_QUESTIONS: tuple[IntraverbalQA, ...] = (
    # WHO (15)
    _qa("iv2d_who_fire", "who", "Who puts out fires with a hose?", ("firefighter",)),
    _qa("iv2d_who_plane", "who", "Who flies an airplane through clouds?", ("pilot",)),
    _qa("iv2d_who_school", "who", "Who teaches lessons in a classroom?", ("teacher",)),
    _qa("iv2d_who_bread", "who", "Who bakes fresh bread in a bakery?", ("baker",)),
    _qa("iv2d_who_sick", "who", "Who treats sick patients at a clinic?", ("doctor", "nurse")),
    _qa("iv2d_who_teeth", "who", "Who checks teeth for cavities?", ("dentist",)),
    _qa("iv2d_who_farm", "who", "Who grows crops and milks cows?", ("farmer",)),
    _qa("iv2d_who_mail", "who", "Who delivers letters to mailboxes?", ("postman", "mail carrier", "letter carrier")),
    _qa("iv2d_who_cook", "who", "Who cooks meals in a restaurant kitchen?", ("chef", "cook")),
    _qa("iv2d_who_books", "who", "Who organizes shelves at a library?", ("librarian",)),
    _qa("iv2d_who_pet", "who", "Who treats sick dogs and cats?", ("vet", "veterinarian")),
    _qa("iv2d_who_ship", "who", "Who steers a ship across the ocean?", ("sailor", "captain")),
    _qa("iv2d_who_wood", "who", "Who builds wooden frames and cabinets?", ("carpenter",)),
    _qa("iv2d_who_space", "who", "Who travels into outer space in a rocket?", ("astronaut",)),
    _qa("iv2d_who_art", "who", "Who paints colorful portraits on canvas?", ("painter", "artist")),
    # WHERE (15)
    _qa("iv2d_where_pillow", "where", "Where does a sleeping pillow belong?", ("bed", "bedroom")),
    _qa("iv2d_where_fish", "where", "Where do fish live and swim?", ("water", "ocean", "sea", "pond", "river", "lake")),
    _qa("iv2d_where_books", "where", "Where do people borrow books to read?", ("library",)),
    _qa(
        "iv2d_where_groceries",
        "where",
        "Where do families buy groceries?",
        ("store", "market", "supermarket", "grocery store"),
    ),
    _qa("iv2d_where_planes", "where", "Where do passenger airplanes land?", ("airport", "runway")),
    _qa("iv2d_where_cows", "where", "Where do dairy cows live?", ("barn", "farm", "pasture")),
    _qa("iv2d_where_cook", "where", "Where do people cook dinner in a home?", ("kitchen", "stove")),
    _qa("iv2d_where_nests", "where", "Where do birds build their nests?", ("tree", "trees", "branch", "branches")),
    _qa("iv2d_where_bees", "where", "Where do honeybees store honey?", ("hive", "beehive")),
    _qa("iv2d_where_trains", "where", "Where do passengers board a train?", ("station", "depot")),
    _qa("iv2d_where_camp", "where", "Where do campers sleep at night?", ("tent", "campsite")),
    _qa("iv2d_where_mail", "where", "Where do delivered letters wait outside?", ("mailbox",)),
    _qa("iv2d_where_crops", "where", "Where do farmers plant vegetable seeds?", ("soil", "field", "garden", "farm")),
    _qa("iv2d_where_dishes", "where", "Where do dirty dishes get washed?", ("sink", "dishwasher", "kitchen")),
    _qa("iv2d_where_stars", "where", "Where do stars shine at night?", ("sky", "space")),
)

# Extra opposite & color facts to enrich the Level 3A 300+ accumulated bank.
_EXTRA_OPPOSITES: tuple[tuple[str, str], ...] = (
    ("hot", "cold"),
    ("big", "small"),
    ("fast", "slow"),
    ("tall", "short"),
    ("up", "down"),
    ("in", "out"),
    ("day", "night"),
    ("wet", "dry"),
    ("hard", "soft"),
    ("heavy", "light"),
    ("loud", "quiet"),
    ("open", "closed"),
    ("full", "empty"),
    ("clean", "dirty"),
    ("happy", "sad"),
    ("early", "late"),
    ("near", "far"),
    ("young", "old"),
    ("dark", "bright"),
    ("smooth", "rough"),
    ("sweet", "sour"),
    ("strong", "weak"),
    ("thick", "thin"),
    ("wide", "narrow"),
    ("deep", "shallow"),
    ("front", "back"),
    ("left", "right"),
    ("start", "stop"),
    ("push", "pull"),
    ("win", "lose"),
)


def _build_level_3a_accumulated() -> tuple[IntraverbalQA, ...]:
    """Generate 366 distinct non-personal intraverbal prompts (>= 300 held-out for Level 3A)."""
    items: list[IntraverbalQA] = []

    # 30 opposites
    for word_a, word_b in _EXTRA_OPPOSITES:
        items.append(
            _qa(
                item_id=f"iv3a_opp_{word_a}",
                category="accumulated",
                prompt_text=f"The opposite of {word_a} is ...",
                answers=(word_b,),
                corpus_sentence=f"the opposite of {word_a} is {word_b} .",
            )
        )

    # 112 accumulated concepts x 3 distinct generative intraverbal prompts = 336 prompts -> 366 total!
    for acc in LRFFC_ACCUMULATED_ITEMS:
        # Cue 1: Function fill-in -> word
        fn_cue = acc.cues[2][0]  # "The one that {fn1} is a ..."
        items.append(
            _qa(
                item_id=f"iv3a_fn_{acc.word}",
                category="accumulated",
                prompt_text=fn_cue,
                answers=(acc.word,),
                corpus_sentence=f"{fn_cue.replace('...', acc.word)}",
            )
        )
        # Cue 2: Feature WH -> word
        ft_cue = acc.cues[6][0]  # "Which one has {ft1}?"
        items.append(
            _qa(
                item_id=f"iv3a_ft_{acc.word}",
                category="accumulated",
                prompt_text=ft_cue,
                answers=(acc.word,),
                corpus_sentence=f"{ft_cue} a {acc.word} .",
            )
        )
        # Cue 3: Class / Category WH -> class_label (or domain)
        cls_answers = (acc.class_label, acc.domain) if acc.class_label != acc.domain else (acc.class_label,)
        items.append(
            _qa(
                item_id=f"iv3a_cls_{acc.word}",
                category="accumulated",
                prompt_text=f"What category does {acc.word} belong to?",
                answers=cls_answers,
                corpus_sentence=f"{acc.word} belongs to the {acc.class_label} category .",
            )
        )

    return tuple(items)


LEVEL_3A_ACCUMULATED: tuple[IntraverbalQA, ...] = _build_level_3a_accumulated()
