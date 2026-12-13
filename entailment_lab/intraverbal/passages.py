"""Short book passages (3B), 8+ word event descriptions (3C), and rotating WH topics (3D) for Intraverbal."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PassageQA:
    """One short book passage (15+ words) paired with 2 independent comprehension questions (Level 3B)."""

    passage_id: str
    passage: str
    questions: tuple[tuple[str, str, tuple[str, ...]], tuple[str, str, tuple[str, ...]]]
    # Each question tuple: (cue_id, question_text, acceptable_answers)


@dataclass(frozen=True)
class EventDescriptionItem:
    """One plain-text event scenario requiring an 8+ word semantic description (Level 3C)."""

    event_id: str
    event_notes: str
    prompt_cue: str
    required_concept_groups: tuple[tuple[str, ...], ...]
    min_concept_groups: int
    reference_description: str


@dataclass(frozen=True)
class RotatingTopicItem:
    """One non-personal topic paired with 4 rotating WH questions (Level 3D)."""

    topic_id: str
    topic_name: str
    questions: tuple[
        tuple[str, str, str, tuple[str, ...]],
        tuple[str, str, str, tuple[str, ...]],
        tuple[str, str, str, tuple[str, ...]],
        tuple[str, str, str, tuple[str, ...]],
    ]
    # Each question tuple: (cue_id, wh_word, question_text, acceptable_answers)


# --- LEVEL 3B: 30 short story passages (every passage >= 15 words), 2 questions each (5 teach + 25 held-out) ---
LEVEL_3B_PASSAGES: tuple[PassageQA, ...] = (
    PassageQA(
        passage_id="p_wolf_house",
        passage=(
            "A hungry gray wolf huffed and puffed loudly until he blew down the little straw house "
            "built near the edge of the forest."
        ),
        questions=(
            ("q1", "Who blew the house down?", ("wolf", "gray wolf", "hungry wolf")),
            ("q2", "What was the little house made of?", ("straw",)),
        ),
    ),
    PassageQA(
        passage_id="p_red_basket",
        passage=(
            "Maya carried a wicker basket filled with warm muffins through the pine woods to visit "
            "her grandmother in a cozy stone cottage."
        ),
        questions=(
            ("q1", "What was inside Maya's basket?", ("muffins", "warm muffins")),
            ("q2", "Where did her grandmother live?", ("cottage", "stone cottage", "woods")),
        ),
    ),
    PassageQA(
        passage_id="p_lost_kite",
        passage=(
            "A sudden gust of autumn wind snapped the cotton string and lifted Leo's bright orange kite "
            "high into the tallest oak tree."
        ),
        questions=(
            ("q1", "What color was Leo's kite?", ("orange", "bright orange")),
            ("q2", "Where did the kite get stuck?", ("tree", "oak tree", "tallest oak tree")),
        ),
    ),
    PassageQA(
        passage_id="p_frog_crown",
        passage=(
            "Beside the mossy stone well, a tiny green frog dived deep into the cool water and "
            "returned carrying a gleaming golden ball."
        ),
        questions=(
            ("q1", "Who dived into the well?", ("frog", "green frog", "tiny frog")),
            ("q2", "What did the frog bring back?", ("ball", "golden ball")),
        ),
    ),
    PassageQA(
        passage_id="p_baker_pie",
        passage=(
            "Early on Saturday morning, the cheerful baker cooled three cinnamon apple pies on the wooden "
            "window ledge above the cobblestone street."
        ),
        questions=(
            ("q1", "What kind of pies did the baker make?", ("apple", "apple pies", "cinnamon apple pies")),
            ("q2", "Where did the pies cool?", ("ledge", "window ledge", "window")),
        ),
    ),
    PassageQA(
        passage_id="p_owl_lantern",
        passage=(
            "After sunset, a wise snowy owl perched beside a brass lantern and watched two small mice "
            "scurry quietly beneath the wooden barn door."
        ),
        questions=(
            ("q1", "Which animal watched from beside the lantern?", ("owl", "snowy owl")),
            ("q2", "Where did the mice scurry?", ("barn", "barn door", "under the barn door")),
        ),
    ),
    PassageQA(
        passage_id="p_sailor_island",
        passage=(
            "Captain Nora steered her wooden sailboat past rocky cliffs until the crew discovered a "
            "quiet sandy cove filled with pink seashells."
        ),
        questions=(
            ("q1", "Who steered the wooden sailboat?", ("nora", "captain nora")),
            ("q2", "What filled the sandy cove?", ("shells", "seashells", "pink seashells")),
        ),
    ),
    PassageQA(
        passage_id="p_puppy_mud",
        passage=(
            "During the afternoon rainstorm, a playful spotted puppy jumped straight into a deep muddy "
            "puddle and splattered brown drops across the porch."
        ),
        questions=(
            ("q1", "Who jumped into the muddy puddle?", ("puppy", "spotted puppy")),
            ("q2", "Where did the brown drops splatter?", ("porch",)),
        ),
    ),
    PassageQA(
        passage_id="p_fox_grapes",
        passage=(
            "A clever red fox leaped three times beneath the wooden arbor trying to reach a heavy bunch "
            "of sweet purple grapes overhead."
        ),
        questions=(
            ("q1", "Which animal tried to reach the fruit?", ("fox", "red fox")),
            ("q2", "What fruit hung above the fox?", ("grapes", "purple grapes")),
        ),
    ),
    PassageQA(
        passage_id="p_turtle_race",
        passage=(
            "While the boastful rabbit napped peacefully under a shady willow tree, the steady brown "
            "turtle marched past the red flag to win."
        ),
        questions=(
            ("q1", "Who won the race?", ("turtle", "brown turtle")),
            ("q2", "Where did the rabbit take a nap?", ("tree", "willow tree", "under a willow tree")),
        ),
    ),
    PassageQA(
        passage_id="p_bee_meadow",
        passage=(
            "Throughout the sunny afternoon, a busy striped bee gathered golden nectar from purple clover "
            "blossoms and carried it back to the hive."
        ),
        questions=(
            ("q1", "What did the bee gather from clover?", ("nectar", "golden nectar")),
            ("q2", "Where did the bee carry the nectar?", ("hive",)),
        ),
    ),
    PassageQA(
        passage_id="p_bear_berry",
        passage=(
            "Near the rushing mountain creek, a shaggy brown bear picked wild blueberries from low bushes "
            "before catching a silver salmon for lunch."
        ),
        questions=(
            ("q1", "What berries did the bear pick?", ("blueberries", "wild blueberries")),
            ("q2", "What fish did the bear catch for lunch?", ("salmon", "silver salmon")),
        ),
    ),
    PassageQA(
        passage_id="p_train_bridge",
        passage=(
            "The shiny blue express train blew its loud brass whistle as it rattled smoothly across the "
            "tall steel bridge above the foggy river."
        ),
        questions=(
            ("q1", "What crossed the tall steel bridge?", ("train", "express train", "blue train")),
            ("q2", "What flowed beneath the bridge?", ("river", "foggy river")),
        ),
    ),
    PassageQA(
        passage_id="p_chef_soup",
        passage=(
            "Inside the bustling hotel kitchen, Chef Marco chopped fresh carrots and celery to simmer a "
            "steaming copper pot of hearty vegetable soup."
        ),
        questions=(
            ("q1", "Who made the vegetable soup?", ("marco", "chef marco", "chef")),
            ("q2", "What did Chef Marco simmer in the copper pot?", ("soup", "vegetable soup")),
        ),
    ),
    PassageQA(
        passage_id="p_cat_yarn",
        passage=(
            "When nobody was watching the living room sofa, a curious gray kitten batted a round ball of "
            "green yarn straight under the rocking chair."
        ),
        questions=(
            ("q1", "What color was the ball of yarn?", ("green",)),
            ("q2", "Where did the yarn roll?", ("chair", "rocking chair", "under the chair")),
        ),
    ),
    PassageQA(
        passage_id="p_gardener_rose",
        passage=(
            "Every cool spring morning, Elena watered her blooming red roses with a tin watering can "
            "and pulled tiny weeds along the brick walkway."
        ),
        questions=(
            ("q1", "What flowers did Elena water?", ("roses", "red roses")),
            ("q2", "What tool did Elena use to water them?", ("can", "watering can", "tin watering can")),
        ),
    ),
    PassageQA(
        passage_id="p_penguin_slide",
        passage=(
            "At the edge of the frozen glacier, a young emperor penguin slid smoothly on its white belly "
            "and splashed into the chilly sea."
        ),
        questions=(
            ("q1", "Which bird slid down the glacier?", ("penguin", "emperor penguin")),
            ("q2", "Where did the penguin splash?", ("sea", "chilly sea", "water")),
        ),
    ),
    PassageQA(
        passage_id="p_pilot_clouds",
        passage=(
            "High above the snowy mountain peaks, Pilot Sam guided the twin-engine cargo plane safely "
            "through thick gray clouds toward the valley airport."
        ),
        questions=(
            ("q1", "Who flew the cargo plane?", ("sam", "pilot sam", "pilot")),
            ("q2", "Where was the plane heading?", ("airport", "valley airport")),
        ),
    ),
    PassageQA(
        passage_id="p_squirrel_acorn",
        passage=(
            "Before the first October frost arrived, a nimble gray squirrel buried twelve shiny brown "
            "acorns deep beneath the roots of a maple tree."
        ),
        questions=(
            ("q1", "What did the squirrel bury?", ("acorns", "brown acorns")),
            ("q2", "Which tree sheltered the buried acorns?", ("maple", "maple tree")),
        ),
    ),
    PassageQA(
        passage_id="p_firefighter_cat",
        passage=(
            "When an orange tabby climbed onto the steep library roof, a brave firefighter raised a tall "
            "aluminum ladder and brought the pet down safely."
        ),
        questions=(
            ("q1", "Who rescued the tabby from the roof?", ("firefighter", "brave firefighter")),
            ("q2", "What tool did the firefighter raise?", ("ladder", "aluminum ladder")),
        ),
    ),
    PassageQA(
        passage_id="p_camel_oasis",
        passage=(
            "After walking for hours across hot golden sand dunes, the tired desert camel drank cool "
            "clear water beside tall green palm trees."
        ),
        questions=(
            ("q1", "Which animal crossed the golden dunes?", ("camel", "desert camel")),
            ("q2", "What trees grew beside the cool water?", ("palm", "palm trees")),
        ),
    ),
    PassageQA(
        passage_id="p_ant_crumb",
        passage=(
            "Along the sunny stone patio, a tiny black ant lifted a sweet cookie crumb twice its own "
            "size and marched toward the underground tunnel."
        ),
        questions=(
            ("q1", "What did the tiny black ant lift?", ("crumb", "cookie crumb")),
            ("q2", "Where did the ant march with it?", ("tunnel", "underground tunnel")),
        ),
    ),
    PassageQA(
        passage_id="p_painter_sunset",
        passage=(
            "Standing beside the quiet harbor dock, the young painter dipped a wide bristle brush into "
            "gold paint to capture the glowing evening sunset."
        ),
        questions=(
            ("q1", "What did the painter paint on canvas?", ("sunset", "evening sunset")),
            ("q2", "Where was the painter standing?", ("dock", "harbor dock", "harbor")),
        ),
    ),
    PassageQA(
        passage_id="p_farmer_pumpkin",
        passage=(
            "In late October, Farmer Rosa loaded twenty giant orange pumpkins into her rusty green wagon "
            "to sell at the weekend village market."
        ),
        questions=(
            ("q1", "What did Farmer Rosa load into the wagon?", ("pumpkins", "orange pumpkins", "giant pumpkins")),
            ("q2", "Where did Rosa plan to sell them?", ("market", "village market")),
        ),
    ),
    PassageQA(
        passage_id="p_duck_bread",
        passage=(
            "Near the arched wooden footbridge, three speckled ducks paddled quickly across the calm lake "
            "to nibble floating oats tossed from the shore."
        ),
        questions=(
            ("q1", "Which birds paddled across the calm lake?", ("ducks", "speckled ducks")),
            ("q2", "What food floated on the water?", ("oats", "floating oats")),
        ),
    ),
    PassageQA(
        passage_id="p_clockmaker_gear",
        passage=(
            "Inside a quiet corner workshop, the careful clockmaker replaced a tiny broken brass gear so "
            "the tall grandfather clock chimed right at noon."
        ),
        questions=(
            ("q1", "What broken part did the clockmaker replace?", ("gear", "brass gear")),
            ("q2", "When did the grandfather clock chime?", ("noon",)),
        ),
    ),
    PassageQA(
        passage_id="p_astronaut_rock",
        passage=(
            "Stepping lightly across the dusty gray lunar crater, Commander Lin scooped a speckled moon "
            "rock into a sealed silver sample box."
        ),
        questions=(
            ("q1", "Who collected the lunar sample?", ("lin", "commander lin")),
            ("q2", "What did Commander Lin scoop into the box?", ("rock", "moon rock")),
        ),
    ),
    PassageQA(
        passage_id="p_horse_barn",
        passage=(
            "When thunder rumbled above the open pasture, the fast chestnut horse trotted smoothly "
            "through the wide wooden gate into the dry barn."
        ),
        questions=(
            ("q1", "Which animal trotted out of the pasture?", ("horse", "chestnut horse")),
            ("q2", "Where did the horse go to stay dry?", ("barn", "dry barn")),
        ),
    ),
    PassageQA(
        passage_id="p_librarian_map",
        passage=(
            "Behind the front oak desk, the helpful librarian unrolled an old colorful world map so two "
            "students could trace the winding Nile River."
        ),
        questions=(
            ("q1", "What did the librarian unroll on the desk?", ("map", "world map")),
            ("q2", "Which river did the students trace?", ("nile", "nile river")),
        ),
    ),
    PassageQA(
        passage_id="p_violin_stage",
        passage=(
            "Under warm golden spotlights on the concert stage, a young musician raised a polished wooden "
            "violin and played a lively spring melody."
        ),
        questions=(
            ("q1", "What instrument did the musician play?", ("violin", "wooden violin")),
            ("q2", "Where did the musician perform?", ("stage", "concert stage")),
        ),
    ),
)


# --- LEVEL 3C: 30 distinct events/stories requiring 8+ word descriptions (5 teach + 25 held-out) ---
LEVEL_3C_EVENTS: tuple[EventDescriptionItem, ...] = (
    EventDescriptionItem(
        event_id="ev_monster",
        event_notes="big monster | roared loudly | scared everybody | everyone ran into the house",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("monster",),
            ("scared", "frightened", "roared"),
            ("ran", "fled"),
            ("house", "inside"),
        ),
        min_concept_groups=3,
        reference_description="The big monster scared everybody and they all ran into the house.",
    ),
    EventDescriptionItem(
        event_id="ev_rain_picnic",
        event_notes="dark storm clouds | heavy rain started | family packed basket | hurried under pavilion",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("rain", "storm", "clouds"),
            ("family", "people"),
            ("packed", "basket", "picnic"),
            ("pavilion", "shelter", "hurried"),
        ),
        min_concept_groups=3,
        reference_description=(
            "Heavy rain started falling so the family packed the picnic basket and hurried under the pavilion."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_dog_ball",
        event_notes="brown dog | chased red ball | splashed through puddle | brought ball back",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(("dog", "puppy"), ("chased", "ran"), ("ball",), ("puddle", "splashed", "back")),
        min_concept_groups=3,
        reference_description="The brown dog chased the red ball through a puddle and brought it right back.",
    ),
    EventDescriptionItem(
        event_id="ev_cat_vase",
        event_notes="curious cat | jumped onto table | knocked over glass vase | water spilled everywhere",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(("cat", "kitten"), ("jumped", "table"), ("vase", "knocked"), ("water", "spilled")),
        min_concept_groups=3,
        reference_description=(
            "A curious cat jumped onto the table and knocked over the glass vase spilling water everywhere."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_bike_tire",
        event_notes="cyclist rode trail | hit sharp rock | front tire went flat | walked bike home",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(("cyclist", "rider", "bike"), ("rock", "hit"), ("flat", "tire"), ("walked", "home")),
        min_concept_groups=3,
        reference_description="The cyclist hit a sharp rock on the trail so the tire went flat and walked home.",
    ),
    EventDescriptionItem(
        event_id="ev_baker_cake",
        event_notes="baker frosted tall cake | lit bright candles | guests clapped hands | sang birthday song",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(("baker",), ("cake", "frosted"), ("candles", "lit"), ("clapped", "sang", "birthday")),
        min_concept_groups=3,
        reference_description="The baker frosted a tall cake with bright candles while the guests clapped and sang.",
    ),
    EventDescriptionItem(
        event_id="ev_kite_wind",
        event_notes="strong breeze blew | blue kite soared high | string got tangled | kids pulled kite free",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("wind", "breeze"),
            ("kite", "soared"),
            ("tangled", "string"),
            ("pulled", "free", "kids"),
        ),
        min_concept_groups=3,
        reference_description=(
            "A strong breeze lifted the blue kite high until the string tangled and the kids pulled it free."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_snowman_sun",
        event_notes="kids built tall snowman | added carrot nose | warm afternoon sun shone | snowman slowly melted",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(("snowman",), ("carrot", "built"), ("sun", "warm"), ("melted",)),
        min_concept_groups=3,
        reference_description="The kids built a tall snowman with a carrot nose and the warm sun slowly melted it.",
    ),
    EventDescriptionItem(
        event_id="ev_frog_fly",
        event_notes="green frog sat on lily pad | buzzing fly flew close | frog flicked tongue | caught snack",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(("frog",), ("lily", "pad", "sat"), ("fly", "bug"), ("tongue", "caught")),
        min_concept_groups=3,
        reference_description="A green frog sat quietly on a lily pad and flicked its tongue to catch a buzzing fly.",
    ),
    EventDescriptionItem(
        event_id="ev_bird_nest",
        event_notes="mother bird collected dry twigs | wove round nest | laid three blue eggs | guarded tree branch",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(("bird",), ("twigs", "nest"), ("eggs", "laid"), ("branch", "tree", "guarded")),
        min_concept_groups=3,
        reference_description=(
            "The mother bird gathered dry twigs to build a nest and laid three blue eggs on the branch."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_fire_rescue",
        event_notes="smoke rose from barn | fire alarm rang | firefighters sprayed cold water | flames went out",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("smoke", "barn", "flames", "fire"),
            ("alarm", "rang"),
            ("firefighters", "sprayed", "water"),
            ("out", "extinguished"),
        ),
        min_concept_groups=3,
        reference_description=(
            "Smoke rose from the barn so the firefighters arrived quickly and sprayed water until the flames went out."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_train_snow",
        event_notes=(
            "heavy blizzard covered tracks | giant snowplow cleared rails | passenger train "
            "resumed trip | arrived safely"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("blizzard", "snow", "tracks"),
            ("snowplow", "cleared"),
            ("train",),
            ("arrived", "safely", "resumed"),
        ),
        min_concept_groups=3,
        reference_description=(
            "Heavy snow covered the tracks until a giant snowplow cleared the rails and the train arrived safely."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_garden_seed",
        event_notes="gardener planted tiny seeds | poured cool water | warm sunlight shone | tall sunflowers bloomed",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("gardener", "planted", "seeds"),
            ("water", "poured"),
            ("sunlight", "sun"),
            ("sunflowers", "bloomed", "grew"),
        ),
        min_concept_groups=3,
        reference_description=(
            "The gardener planted tiny seeds and watered them under warm sunlight until tall yellow sunflowers bloomed."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_boat_wave",
        event_notes=(
            "tall ocean wave rocked boat | sailor gripped wooden wheel | steered into calm harbor | dropped anchor"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("wave", "ocean", "rocked"),
            ("boat",),
            ("sailor", "steered", "wheel"),
            ("harbor", "anchor"),
        ),
        min_concept_groups=3,
        reference_description=(
            "A tall ocean wave rocked the boat so the sailor steered carefully into the calm harbor and anchored."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_squirrel_hat",
        event_notes=(
            "bench traveler dropped wool hat | bold squirrel grabbed hat | climbed tall oak tree | dropped hat back"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("hat", "dropped"),
            ("squirrel", "grabbed"),
            ("tree", "climbed"),
            ("back", "returned"),
        ),
        min_concept_groups=3,
        reference_description=(
            "A bold squirrel grabbed a dropped wool hat, climbed up the oak tree, and tossed it back down."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_power_out",
        event_notes=(
            "bright lightning flashed | house lights turned off | family switched on flashlights | played board games"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("lightning", "storm"),
            ("lights", "off", "power"),
            ("flashlights",),
            ("games", "played"),
        ),
        min_concept_groups=3,
        reference_description=(
            "Lightning flashed and the house lights went out so the family used flashlights and played board games."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_ducklings_road",
        event_notes=(
            "mother duck led five ducklings | cars stopped at crosswalk | little birds waddled across | reached pond"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("duck", "ducklings"),
            ("cars", "stopped"),
            ("crossed", "waddled", "crosswalk"),
            ("pond", "water"),
        ),
        min_concept_groups=3,
        reference_description=(
            "Cars stopped at the crosswalk while the mother duck led five little ducklings safely to the pond."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_chef_pancake",
        event_notes="chef flipped golden pancake | pancake soared high | landed cleanly on plate | diners cheered",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(("chef", "flipped"), ("pancake",), ("plate", "landed"), ("cheered", "diners")),
        min_concept_groups=3,
        reference_description=(
            "The chef flipped a golden pancake high into the air and it landed cleanly while diners cheered."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_rocket_launch",
        event_notes=(
            "countdown reached zero | fiery boosters roared | silver rocket lifted upward | vanished above clouds"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("countdown", "zero"),
            ("boosters", "roared", "fire", "fiery"),
            ("rocket", "lifted"),
            ("clouds", "sky", "upward"),
        ),
        min_concept_groups=3,
        reference_description=(
            "When the countdown reached zero, the fiery boosters roared and the silver rocket lifted above the clouds."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_cow_gate",
        event_notes=(
            "brown cow nudged loose gate | wandered into apple orchard | munched sweet apples | farmer led cow back"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(("cow",), ("gate", "orchard"), ("apples", "munched", "ate"), ("farmer", "back")),
        min_concept_groups=3,
        reference_description=(
            "A brown cow pushed open the loose gate to munch sweet apples until the farmer led her back."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_library_story",
        event_notes=(
            "librarian opened giant storybook | read funny voices | children laughed loudly | borrowed extra books"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("librarian",),
            ("storybook", "book", "read"),
            ("children", "laughed"),
            ("borrowed", "books"),
        ),
        min_concept_groups=3,
        reference_description=(
            "The librarian read a giant storybook in funny voices so the children laughed and borrowed extra books."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_soccer_goal",
        event_notes="striker kicked soccer ball | ball curved past goalie | hit back of net | crowd jumped cheering",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("kicked", "striker"),
            ("ball", "soccer"),
            ("goalie", "net", "goal"),
            ("crowd", "cheering", "cheered"),
        ),
        min_concept_groups=3,
        reference_description=(
            "The striker kicked the soccer ball past the goalie into the net and the whole crowd cheered."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_crab_castle",
        event_notes=(
            "children built tall sandcastle | tiny crab crawled out | ocean tide rolled in | washed castle away"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("sandcastle", "castle", "built"),
            ("crab",),
            ("tide", "wave", "ocean"),
            ("washed", "away"),
        ),
        min_concept_groups=3,
        reference_description=(
            "The children built a tall sandcastle where a tiny crab crawled before the ocean tide washed it away."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_butterfly_bloom",
        event_notes=(
            "caterpillar spun green cocoon | rested quietly inside | emerged with orange wings | fluttered over flowers"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("caterpillar", "cocoon"),
            ("wings", "butterfly", "emerged"),
            ("orange", "fluttered"),
            ("flowers",),
        ),
        min_concept_groups=3,
        reference_description=(
            "The caterpillar spun a green cocoon and later emerged with bright orange wings to flutter over flowers."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_camp_raccoon",
        event_notes=(
            "campers left snacks outside | masked raccoon sneaked close | opened plastic cooler | ran off with crackers"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(("campers", "snacks"), ("raccoon",), ("cooler", "opened"), ("crackers", "ran")),
        min_concept_groups=3,
        reference_description=(
            "A masked raccoon sneaked into camp, opened the plastic cooler, and ran off with the crackers."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_sled_hill",
        event_notes=(
            "friends climbed snowy slope | jumped onto wooden sled | zoomed quickly downhill | tumbled into soft drift"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("snowy", "hill", "slope"),
            ("sled",),
            ("zoomed", "downhill", "slid"),
            ("tumbled", "drift", "snow"),
        ),
        min_concept_groups=3,
        reference_description=(
            "Two friends hopped onto a wooden sled, zoomed fast down the snowy hill, and tumbled into soft snow."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_band_parade",
        event_notes=(
            "marching band beat loud drums | brass trumpets gleamed | parade moved down main "
            "street | spectators waved flags"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("band", "drums", "trumpets"),
            ("parade", "street"),
            ("spectators", "crowd"),
            ("waved", "flags"),
        ),
        min_concept_groups=3,
        reference_description=(
            "The marching band beat loud drums down main street while the spectators waved "
            "colorful flags at the parade."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_bee_picnic",
        event_notes=(
            "yellow bee buzzed around lemonade | hiker set cup aside | bee landed on clover | flew peacefully away"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(("bee", "buzzed"), ("lemonade", "cup"), ("clover", "landed"), ("flew", "away")),
        min_concept_groups=3,
        reference_description=(
            "A yellow bee buzzed near the lemonade cup before landing on clover and flying peacefully away."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_paint_rainbow",
        event_notes="artist mixed red yellow blue | painted wide curved rainbow | hung canvas to dry | smiled proudly",
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("artist", "mixed", "painted"),
            ("rainbow",),
            ("canvas", "dry"),
            ("smiled", "proudly"),
        ),
        min_concept_groups=3,
        reference_description=(
            "The artist mixed bright colors to paint a wide curved rainbow and hung the canvas to dry."
        ),
    ),
    EventDescriptionItem(
        event_id="ev_bridge_repair",
        event_notes=(
            "wooden plank cracked on bridge | carpenters sawed fresh oak | hammered strong "
            "nails | hikers crossed safely"
        ),
        prompt_cue="Tell me what happened.",
        required_concept_groups=(
            ("bridge", "plank", "cracked"),
            ("carpenters", "sawed", "oak"),
            ("hammered", "nails"),
            ("hikers", "crossed", "safely"),
        ),
        min_concept_groups=3,
        reference_description=(
            "A bridge plank cracked so carpenters hammered fresh oak boards in place and hikers crossed safely again."
        ),
    ),
)


# --- LEVEL 3D: 12 non-personal topics x 4 rotating WH questions (2 teach + 10 held-out) ---
LEVEL_3D_TOPICS: tuple[RotatingTopicItem, ...] = (
    RotatingTopicItem(
        topic_id="iv3d_school",
        topic_name="school",
        questions=(
            ("who", "who", "Who teaches lessons to students at school?", ("teacher", "teachers", "instructor")),
            ("where", "where", "Where do students borrow quiet books at school?", ("library", "media center")),
            (
                "what",
                "what",
                "What bag holds notebooks and pencils for school?",
                ("backpack", "bag", "bookbag", "satchel"),
            ),
            (
                "when",
                "when",
                "When does the morning school bell ring?",
                ("morning", "start of school", "start of class", "eight", "nine"),
            ),
        ),
    ),
    RotatingTopicItem(
        topic_id="iv3d_bakery",
        topic_name="bakery",
        questions=(
            ("who", "who", "Who kneads dough and frosts cakes at a bakery?", ("baker", "bakers", "pastry chef")),
            ("what", "what", "What hot appliance bakes bread inside a bakery?", ("oven", "ovens")),
            (
                "where",
                "where",
                "Where do warm loaves cool in a bakery?",
                ("rack", "racks", "shelf", "shelves", "counter", "tray", "table"),
            ),
            ("which", "which", "Which white powder is mixed into bakery dough?", ("flour", "sugar")),
        ),
    ),
    RotatingTopicItem(
        topic_id="iv3d_hospital",
        topic_name="hospital",
        questions=(
            (
                "who",
                "who",
                "Who examines sick patients at a hospital?",
                ("doctor", "doctors", "physician", "nurse", "nurses"),
            ),
            ("what", "what", "What emergency vehicle carries patients to a hospital?", ("ambulance", "ambulances")),
            (
                "where",
                "where",
                "Where do recovering patients rest inside a hospital?",
                ("ward", "room", "bed", "beds", "icu"),
            ),
            (
                "which",
                "which",
                "Which strip covers a scraped knee at a hospital?",
                ("bandage", "band-aid", "bandaid", "gauze", "plaster"),
            ),
        ),
    ),
    RotatingTopicItem(
        topic_id="iv3d_fire_station",
        topic_name="fire station",
        questions=(
            (
                "who",
                "who",
                "Who responds to alarms from a fire station?",
                ("firefighter", "firefighters", "fireman", "crew"),
            ),
            ("what", "what", "What long tube sprays water from a firetruck?", ("hose", "fire hose")),
            (
                "where",
                "where",
                "Where do big red firetrucks park between calls?",
                ("fire station", "station", "garage", "firehouse", "bay"),
            ),
            ("which", "which", "Which tool helps firefighters climb to tall windows?", ("ladder", "ladders")),
        ),
    ),
    RotatingTopicItem(
        topic_id="iv3d_farm",
        topic_name="farm",
        questions=(
            ("who", "who", "Who harvests crops and feeds animals on a farm?", ("farmer", "farmers", "rancher")),
            (
                "where",
                "where",
                "Where do cows and horses shelter on a farm?",
                ("barn", "barns", "stable", "stables", "shed"),
            ),
            ("what", "what", "What large green vehicle pulls plows on a farm?", ("tractor", "tractors")),
            ("which", "which", "Which white drink comes from dairy cows on a farm?", ("milk",)),
        ),
    ),
    RotatingTopicItem(
        topic_id="iv3d_airport",
        topic_name="airport",
        questions=(
            ("who", "who", "Who flies commercial jets from an airport?", ("pilot", "pilots", "captain")),
            ("where", "where", "Where do planes take off and land at an airport?", ("runway", "runways", "tarmac")),
            (
                "what",
                "what",
                "What wheeled bag do travelers pack for an airport trip?",
                ("suitcase", "luggage", "carry-on", "bag"),
            ),
            ("which", "which", "Which paper pass lets travelers board a flight?", ("ticket", "boarding pass", "pass")),
        ),
    ),
    RotatingTopicItem(
        topic_id="iv3d_garden",
        topic_name="garden",
        questions=(
            ("who", "who", "Who plants flowers and pulls weeds in a garden?", ("gardener", "gardeners", "farmer")),
            ("what", "what", "What handheld tool digs holes in garden soil?", ("shovel", "spade", "trowel")),
            (
                "where",
                "where",
                "Where do vegetable roots grow in a garden?",
                ("soil", "dirt", "ground", "earth", "underground"),
            ),
            ("which", "which", "Which tiny kernel sprouts into a garden plant?", ("seed", "seeds")),
        ),
    ),
    RotatingTopicItem(
        topic_id="iv3d_kitchen",
        topic_name="kitchen",
        questions=(
            ("who", "who", "Who cooks meals in a restaurant kitchen?", ("chef", "chefs", "cook", "cooks")),
            ("what", "what", "What appliance keeps milk cold in a kitchen?", ("fridge", "refrigerator")),
            ("where", "where", "Where do dirty plates get washed in a kitchen?", ("sink", "dishwasher")),
            (
                "which",
                "which",
                "Which deep metal vessel boils pasta in a kitchen?",
                ("pot", "saucepan", "stockpot", "kettle"),
            ),
        ),
    ),
    RotatingTopicItem(
        topic_id="iv3d_ocean",
        topic_name="ocean",
        questions=(
            ("who", "who", "Who steers large ships across the ocean?", ("sailor", "captain", "helmsman", "navigator")),
            ("where", "where", "Where do ocean waves crash onto sand?", ("shore", "beach", "coast", "shoreline")),
            ("what", "what", "What giant blue mammal swims in the ocean?", ("whale", "blue whale")),
            (
                "which",
                "which",
                "Which underwater vehicle dives deep in the ocean?",
                ("submarine", "sub", "submersible"),
            ),
        ),
    ),
    RotatingTopicItem(
        topic_id="iv3d_camping",
        topic_name="camping",
        questions=(
            (
                "where",
                "where",
                "Where do campers sleep overnight in the woods?",
                ("tent", "tents", "cabin", "sleeping bag"),
            ),
            ("what", "what", "What handheld beam lights a dark camping path?", ("flashlight", "torch", "lantern")),
            ("which", "which", "Which magnetic dial points north while hiking?", ("compass",)),
            (
                "when",
                "when",
                "When do campers light a glowing campfire?",
                ("night", "evening", "dusk", "dark", "sunset"),
            ),
        ),
    ),
    RotatingTopicItem(
        topic_id="iv3d_winter",
        topic_name="winter",
        questions=(
            ("what", "what", "What cold white flakes fall during winter storms?", ("snow", "snowflakes")),
            ("where", "where", "Where do sleds glide fast in winter?", ("hill", "hills", "slope", "slopes", "snow")),
            (
                "which",
                "which",
                "Which hot chocolate drink warms people in winter?",
                ("cocoa", "hot chocolate", "hot cocoa"),
            ),
            ("when", "when", "When do trees stay bare and ponds freeze?", ("winter",)),
        ),
    ),
    RotatingTopicItem(
        topic_id="iv3d_library",
        topic_name="library",
        questions=(
            ("who", "who", "Who catalogs books and helps readers at a library?", ("librarian", "librarians")),
            ("what", "what", "What do people borrow from a public library?", ("books", "book", "media", "magazines")),
            (
                "where",
                "where",
                "Where are sorted books stored inside a library?",
                ("shelves", "shelf", "bookcase", "stacks"),
            ),
            (
                "why",
                "why",
                "Why do visitors whisper softly inside a library?",
                ("quiet", "reading", "study", "disturb", "concentrate"),
            ),
        ),
    ),
)
