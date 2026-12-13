"""Concept bank and plain-text word-prediction corpus for VB-MAPP LRFFC."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class FfcType(StrEnum):
    """Listener Responding by Function, Feature, or Class dimension."""

    FUNCTION = "function"
    FEATURE = "feature"
    CLASS = "class"


@dataclass(frozen=True)
class LrffcCue:
    """One verbal LRFFC prompt cue with semantic conflict tags for unambiguous distractor filtering."""

    text: str
    ffc_type: FfcType
    conflict_tags: frozenset[str]
    wh_word: str | None = None  # "what", "which", "who", or None for fill-in / imperative


@dataclass(frozen=True)
class LrffcItem:
    """One everyday vocabulary concept with Function, Feature, and Class cues and corpus sentences."""

    item_id: str
    word: str
    domain: str
    tags: frozenset[str]
    consumable_cue: LrffcCue | None
    fill_in_cue: LrffcCue
    wh_cue: LrffcCue
    class_cue: LrffcCue
    function_cue: LrffcCue
    feature_cue: LrffcCue
    sentences: tuple[str, ...]


def _cue(
    text: str,
    ffc_type: FfcType,
    conflict_tags: tuple[str, ...],
    wh_word: str | None = None,
) -> LrffcCue:
    return LrffcCue(
        text=text,
        ffc_type=ffc_type,
        conflict_tags=frozenset(conflict_tags),
        wh_word=wh_word,
    )


def _make_item(
    *,
    word: str,
    domain: str,
    tags: tuple[str, ...],
    consumable_cue: LrffcCue | None,
    fill_in_cue: LrffcCue,
    wh_cue: LrffcCue,
    class_cue: LrffcCue,
    function_cue: LrffcCue,
    feature_cue: LrffcCue,
    sentences: tuple[str, ...],
) -> LrffcItem:
    return LrffcItem(
        item_id=f"{domain}_{word}",
        word=word,
        domain=domain,
        tags=frozenset(tags),
        consumable_cue=consumable_cue,
        fill_in_cue=fill_in_cue,
        wh_cue=wh_cue,
        class_cue=class_cue,
        function_cue=function_cue,
        feature_cue=feature_cue,
        sentences=sentences,
    )


_EAT_CUE = _cue("You eat ...", FfcType.FUNCTION, ("food", "drink", "consumable"))
_DRINK_CUE = _cue("You drink ...", FfcType.FUNCTION, ("food", "drink", "consumable"))

# 64 distinct everyday items across 8 semantic domains (8 per domain).
# Every `word` is globally unique. Every cue declares `conflict_tags` that are a subset of the
# target item's `tags`; distractor sampling enforces `other.tags.isdisjoint(cue.conflict_tags)`
# so every generated LRFFC trial has strictly one valid answer in the array.
LRFFC_ITEMS: tuple[LrffcItem, ...] = (
    # --- FOOD (8 items) ---
    _make_item(
        word="apple",
        domain="food",
        tags=("food", "consumable", "fruit", "sweet", "crunchy", "orchard", "red_skin", "pie_filling"),
        consumable_cue=_EAT_CUE,
        fill_in_cue=_cue("A crunchy red fruit you eat is an ...", FfcType.FEATURE, ("food", "fruit", "crunchy")),
        wh_cue=_cue("Which one grows on an orchard tree?", FfcType.FEATURE, ("fruit", "orchard"), wh_word="which"),
        class_cue=_cue("Find a food.", FfcType.CLASS, ("food", "consumable")),
        function_cue=_cue("What do you slice to bake a fruit pie?", FfcType.FUNCTION, ("food", "fruit", "pie_filling")),
        feature_cue=_cue("What has shiny red skin and crisp flesh?", FfcType.FEATURE, ("fruit", "red_skin", "crunchy")),
        sentences=(
            "an apple is a food that you eat .",
            "you slice an apple to bake a fruit pie .",
            "an apple has shiny red skin , crisp flesh , and grows on an orchard tree .",
        ),
    ),
    _make_item(
        word="banana",
        domain="food",
        tags=("food", "consumable", "fruit", "sweet", "yellow_peel", "peelable"),
        consumable_cue=_EAT_CUE,
        fill_in_cue=_cue("You peel a yellow ...", FfcType.FUNCTION, ("fruit", "yellow_peel", "peelable")),
        wh_cue=_cue("What do you peel before taking a bite?", FfcType.FUNCTION, ("food", "peelable"), wh_word="what"),
        class_cue=_cue("Find a food.", FfcType.CLASS, ("food", "consumable")),
        function_cue=_cue("What do you peel to eat as a sweet fruit?", FfcType.FUNCTION, ("food", "peelable")),
        feature_cue=_cue("What has a curved yellow peel?", FfcType.FEATURE, ("fruit", "yellow_peel")),
        sentences=(
            "a banana is a sweet food that you eat .",
            "you peel a banana before taking a bite .",
            "a banana has a curved yellow peel .",
        ),
    ),
    _make_item(
        word="bread",
        domain="food",
        tags=("food", "consumable", "baked", "crust", "sandwich_base", "toastable"),
        consumable_cue=_EAT_CUE,
        fill_in_cue=_cue("You make a sandwich with slices of ...", FfcType.FUNCTION, ("food", "sandwich_base")),
        wh_cue=_cue("What do you toast in the morning?", FfcType.FUNCTION, ("food", "toastable"), wh_word="what"),
        class_cue=_cue("Find a food.", FfcType.CLASS, ("food", "consumable")),
        function_cue=_cue("What do you slice to make a sandwich?", FfcType.FUNCTION, ("food", "sandwich_base")),
        feature_cue=_cue("What has a soft loaf and brown crust?", FfcType.FEATURE, ("baked", "crust")),
        sentences=(
            "bread is a baked food that you eat .",
            "you toast bread in the morning and slice bread for a sandwich .",
            "bread comes in a soft loaf with a brown crust .",
        ),
    ),
    _make_item(
        word="cheese",
        domain="food",
        tags=("food", "consumable", "dairy", "melts", "savory", "wedge"),
        consumable_cue=_EAT_CUE,
        fill_in_cue=_cue("A dairy food that melts on pizza is ...", FfcType.CLASS, ("food", "dairy", "melts")),
        wh_cue=_cue("Which one melts over hot pizza?", FfcType.FUNCTION, ("food", "melts"), wh_word="which"),
        class_cue=_cue("Find a food.", FfcType.CLASS, ("food", "consumable")),
        function_cue=_cue("What do you grate onto warm pasta?", FfcType.FUNCTION, ("food", "dairy", "melts")),
        feature_cue=_cue("What comes in a yellow dairy wedge?", FfcType.FEATURE, ("dairy", "wedge")),
        sentences=(
            "cheese is a savory dairy food that you eat .",
            "you grate cheese onto pasta and melt cheese over hot pizza .",
            "cheese comes in a yellow dairy wedge .",
        ),
    ),
    _make_item(
        word="carrot",
        domain="food",
        tags=("food", "consumable", "vegetable", "crunchy", "orange_root"),
        consumable_cue=_EAT_CUE,
        fill_in_cue=_cue("An orange vegetable that crunches is a ...", FfcType.CLASS, ("food", "vegetable")),
        wh_cue=_cue(
            "Which one grows underground as an orange root?",
            FfcType.FEATURE,
            ("vegetable", "orange_root"),
            wh_word="which",
        ),
        class_cue=_cue("Find a food.", FfcType.CLASS, ("food", "consumable")),
        function_cue=_cue("What vegetable do rabbits nibble?", FfcType.FUNCTION, ("food", "vegetable")),
        feature_cue=_cue("What has a long orange root and leafy top?", FfcType.FEATURE, ("vegetable", "orange_root")),
        sentences=(
            "a carrot is a crunchy vegetable food that you eat .",
            "rabbits like to nibble a carrot from the garden .",
            "a carrot has a long orange root and a green leafy top .",
        ),
    ),
    _make_item(
        word="cookie",
        domain="food",
        tags=("food", "consumable", "baked", "sweet", "crunchy", "chocolate_chips"),
        consumable_cue=_EAT_CUE,
        fill_in_cue=_cue(
            "A sweet baked treat with chocolate chips is a ...", FfcType.FEATURE, ("baked", "chocolate_chips")
        ),
        wh_cue=_cue("What do you dunk into cold milk?", FfcType.FUNCTION, ("food", "baked", "sweet"), wh_word="what"),
        class_cue=_cue("Find a food.", FfcType.CLASS, ("food", "consumable")),
        function_cue=_cue("What sweet treat do you dunk in milk?", FfcType.FUNCTION, ("food", "baked", "sweet")),
        feature_cue=_cue("What is round and dotted with chocolate chips?", FfcType.FEATURE, ("chocolate_chips",)),
        sentences=(
            "a cookie is a sweet baked food that you eat .",
            "you dunk a cookie into cold milk as a treat .",
            "a cookie is round and dotted with chocolate chips .",
        ),
    ),
    _make_item(
        word="pasta",
        domain="food",
        tags=("food", "consumable", "savory", "noodles", "boiled"),
        consumable_cue=_EAT_CUE,
        fill_in_cue=_cue("You boil noodles of ...", FfcType.FUNCTION, ("food", "noodles", "boiled")),
        wh_cue=_cue("What do you twirl onto a fork with sauce?", FfcType.FUNCTION, ("food", "noodles"), wh_word="what"),
        class_cue=_cue("Find a food.", FfcType.CLASS, ("food", "consumable")),
        function_cue=_cue(
            "What do you boil and cover with tomato sauce?", FfcType.FUNCTION, ("food", "noodles", "boiled")
        ),
        feature_cue=_cue("What is made of long twisted noodles?", FfcType.FEATURE, ("noodles",)),
        sentences=(
            "pasta is a savory food that you eat .",
            "you boil pasta and twirl it onto a fork with tomato sauce .",
            "pasta is made of long twisted noodles .",
        ),
    ),
    _make_item(
        word="grape",
        domain="food",
        tags=("food", "consumable", "fruit", "sweet", "vine", "cluster"),
        consumable_cue=_EAT_CUE,
        fill_in_cue=_cue("A tiny purple fruit from a vine is a ...", FfcType.FEATURE, ("fruit", "vine", "cluster")),
        wh_cue=_cue("Which one grows in a bunch on a vine?", FfcType.FEATURE, ("vine", "cluster"), wh_word="which"),
        class_cue=_cue("Find a food.", FfcType.CLASS, ("food", "consumable")),
        function_cue=_cue("What fruit do you press to make raisins?", FfcType.FUNCTION, ("food", "fruit", "vine")),
        feature_cue=_cue("What grows in small purple clusters on a vine?", FfcType.FEATURE, ("vine", "cluster")),
        sentences=(
            "a grape is a small sweet food that you eat .",
            "you press a grape or dry it to make raisins .",
            "a grape grows in small purple clusters on a vine .",
        ),
    ),
    # --- DRINK (8 items) ---
    _make_item(
        word="water",
        domain="drink",
        tags=("drink", "consumable", "liquid", "clear", "faucet", "hydrating"),
        consumable_cue=_DRINK_CUE,
        fill_in_cue=_cue("A clear liquid from the faucet is ...", FfcType.FEATURE, ("drink", "clear", "faucet")),
        wh_cue=_cue(
            "What flows clear from a kitchen faucet?", FfcType.FEATURE, ("liquid", "clear", "faucet"), wh_word="what"
        ),
        class_cue=_cue("Find a drink.", FfcType.CLASS, ("drink", "consumable")),
        function_cue=_cue(
            "What do you pour to water plants and quench thirst?", FfcType.FUNCTION, ("drink", "hydrating")
        ),
        feature_cue=_cue("What is completely clear and tasteless?", FfcType.FEATURE, ("clear", "faucet")),
        sentences=(
            "water is a clear drink that you drink every day .",
            "you pour water to hydrate plants and quench thirst .",
            "water is clear , tasteless , and flows from a faucet .",
        ),
    ),
    _make_item(
        word="milk",
        domain="drink",
        tags=("drink", "consumable", "liquid", "dairy", "white_liquid", "cereal_pour"),
        consumable_cue=_DRINK_CUE,
        fill_in_cue=_cue("You pour white dairy ... on cereal.", FfcType.FUNCTION, ("drink", "dairy", "cereal_pour")),
        wh_cue=_cue(
            "What do you pour over a bowl of cereal?", FfcType.FUNCTION, ("drink", "cereal_pour"), wh_word="what"
        ),
        class_cue=_cue("Find a drink.", FfcType.CLASS, ("drink", "consumable")),
        function_cue=_cue("What do you pour on breakfast cereal?", FfcType.FUNCTION, ("drink", "cereal_pour")),
        feature_cue=_cue("What is a cold white liquid from cows?", FfcType.FEATURE, ("dairy", "white_liquid")),
        sentences=(
            "milk is a white dairy drink that you drink .",
            "you pour milk over a bowl of breakfast cereal .",
            "milk is a cold white liquid that comes from cows .",
        ),
    ),
    _make_item(
        word="juice",
        domain="drink",
        tags=("drink", "consumable", "liquid", "sweet", "squeezed_fruit"),
        consumable_cue=_DRINK_CUE,
        fill_in_cue=_cue("A sweet drink squeezed from oranges is ...", FfcType.FEATURE, ("drink", "squeezed_fruit")),
        wh_cue=_cue(
            "What do you squeeze from fresh oranges?", FfcType.FUNCTION, ("drink", "squeezed_fruit"), wh_word="what"
        ),
        class_cue=_cue("Find a drink.", FfcType.CLASS, ("drink", "consumable")),
        function_cue=_cue(
            "What fruit drink do you squeeze for breakfast?", FfcType.FUNCTION, ("drink", "squeezed_fruit")
        ),
        feature_cue=_cue("What is bright orange and squeezed from fruit?", FfcType.FEATURE, ("squeezed_fruit",)),
        sentences=(
            "juice is a sweet drink that you drink at breakfast .",
            "you squeeze fresh oranges to make juice .",
            "juice is bright orange and full of fruit flavor .",
        ),
    ),
    _make_item(
        word="tea",
        domain="drink",
        tags=("drink", "consumable", "liquid", "hot_drink", "steeped_leaves"),
        consumable_cue=_DRINK_CUE,
        fill_in_cue=_cue("You steep dried leaves to brew ...", FfcType.FUNCTION, ("drink", "steeped_leaves")),
        wh_cue=_cue(
            "What do you brew from steeped leaves?", FfcType.FUNCTION, ("drink", "steeped_leaves"), wh_word="what"
        ),
        class_cue=_cue("Find a drink.", FfcType.CLASS, ("drink", "consumable")),
        function_cue=_cue("What hot drink do you steep in a teapot?", FfcType.FUNCTION, ("drink", "steeped_leaves")),
        feature_cue=_cue("What is brewed from dried tea bag leaves?", FfcType.FEATURE, ("steeped_leaves",)),
        sentences=(
            "tea is a warm drink that you drink from a cup .",
            "you steep dried leaves in a teapot to brew tea .",
            "tea is brewed from steeped tea bag leaves .",
        ),
    ),
    _make_item(
        word="cocoa",
        domain="drink",
        tags=("drink", "consumable", "liquid", "hot_drink", "sweet", "chocolate_drink"),
        consumable_cue=_DRINK_CUE,
        fill_in_cue=_cue(
            "A warm chocolate drink with marshmallows is ...", FfcType.FEATURE, ("drink", "chocolate_drink")
        ),
        wh_cue=_cue(
            "Which one tastes like warm melted chocolate?",
            FfcType.FEATURE,
            ("drink", "chocolate_drink"),
            wh_word="which",
        ),
        class_cue=_cue("Find a drink.", FfcType.CLASS, ("drink", "consumable")),
        function_cue=_cue(
            "What sweet chocolate drink warms you after snow play?", FfcType.FUNCTION, ("drink", "chocolate_drink")
        ),
        feature_cue=_cue("What is brown, sweet, and topped with marshmallows?", FfcType.FEATURE, ("chocolate_drink",)),
        sentences=(
            "cocoa is a sweet hot drink that you drink in winter .",
            "cocoa warms you up after playing in the snow .",
            "cocoa tastes like warm chocolate and is topped with marshmallows .",
        ),
    ),
    _make_item(
        word="lemonade",
        domain="drink",
        tags=("drink", "consumable", "liquid", "sweet", "sour_citrus", "summer_stand"),
        consumable_cue=_DRINK_CUE,
        fill_in_cue=_cue("A tart yellow summer drink is ...", FfcType.FEATURE, ("drink", "sour_citrus")),
        wh_cue=_cue(
            "What do kids sell at a sunny sidewalk stand?", FfcType.FUNCTION, ("drink", "summer_stand"), wh_word="what"
        ),
        class_cue=_cue("Find a drink.", FfcType.CLASS, ("drink", "consumable")),
        function_cue=_cue(
            "What cold citrus drink cools you at a summer stand?", FfcType.FUNCTION, ("drink", "summer_stand")
        ),
        feature_cue=_cue("What is pale yellow, tart, and made from lemons?", FfcType.FEATURE, ("sour_citrus",)),
        sentences=(
            "lemonade is a cold yellow drink that you drink in summer .",
            "kids sell lemonade at a sunny sidewalk stand .",
            "lemonade is pale yellow , tart , and made from lemons .",
        ),
    ),
    _make_item(
        word="coffee",
        domain="drink",
        tags=("drink", "consumable", "liquid", "hot_drink", "roasted_beans"),
        consumable_cue=_DRINK_CUE,
        fill_in_cue=_cue("A dark drink brewed from roasted beans is ...", FfcType.FEATURE, ("drink", "roasted_beans")),
        wh_cue=_cue(
            "Which one is brewed from dark roasted beans?", FfcType.FEATURE, ("drink", "roasted_beans"), wh_word="which"
        ),
        class_cue=_cue("Find a drink.", FfcType.CLASS, ("drink", "consumable")),
        function_cue=_cue(
            "What dark morning drink wakes up sleepy adults?", FfcType.FUNCTION, ("drink", "roasted_beans")
        ),
        feature_cue=_cue("What is dark brown and smells like roasted beans?", FfcType.FEATURE, ("roasted_beans",)),
        sentences=(
            "coffee is a dark hot drink that adults drink in the morning .",
            "coffee helps wake up sleepy adults .",
            "coffee is dark brown and brewed from roasted beans .",
        ),
    ),
    _make_item(
        word="broth",
        domain="drink",
        tags=("drink", "consumable", "liquid", "hot_drink", "savory_liquid"),
        consumable_cue=_DRINK_CUE,
        fill_in_cue=_cue("A warm salty soup liquid you sip is ...", FfcType.FEATURE, ("drink", "savory_liquid")),
        wh_cue=_cue(
            "Which one is a warm savory liquid simmered in soup?",
            FfcType.FEATURE,
            ("drink", "savory_liquid"),
            wh_word="which",
        ),
        class_cue=_cue("Find a drink.", FfcType.CLASS, ("drink", "consumable")),
        function_cue=_cue(
            "What warm salty liquid do you sip when you have a cold?", FfcType.FUNCTION, ("drink", "savory_liquid")
        ),
        feature_cue=_cue("What is golden, savory, and simmered from soup stock?", FfcType.FEATURE, ("savory_liquid",)),
        sentences=(
            "broth is a warm savory drink that you sip from a mug .",
            "you sip warm broth when you have a cold .",
            "broth is golden , salty , and simmered from soup stock .",
        ),
    ),
    # --- ANIMALS (8 items) ---
    _make_item(
        word="dog",
        domain="animals",
        tags=("animal", "animate", "pet", "paws", "fur", "barks", "wagging_tail"),
        consumable_cue=None,
        fill_in_cue=_cue("A friendly pet that barks is a ...", FfcType.FUNCTION, ("animal", "barks")),
        wh_cue=_cue("Which one barks?", FfcType.FUNCTION, ("animal", "barks"), wh_word="which"),
        class_cue=_cue("Find an animal.", FfcType.CLASS, ("animal",)),
        function_cue=_cue("What barks?", FfcType.FUNCTION, ("animal", "barks")),
        feature_cue=_cue("What has paws?", FfcType.FEATURE, ("paws",)),
        sentences=(
            "a dog is an animal and a loyal pet .",
            "a dog barks loudly and fetches sticks .",
            "a dog has four paws , soft fur , and a wagging tail .",
        ),
    ),
    _make_item(
        word="cat",
        domain="animals",
        tags=("animal", "animate", "pet", "paws", "fur", "purrs", "whiskers"),
        consumable_cue=None,
        fill_in_cue=_cue("A soft pet that purrs is a ...", FfcType.FUNCTION, ("animal", "purrs")),
        wh_cue=_cue("Which one purrs?", FfcType.FUNCTION, ("animal", "purrs"), wh_word="which"),
        class_cue=_cue("Find an animal.", FfcType.CLASS, ("animal",)),
        function_cue=_cue("What purrs on a warm lap?", FfcType.FUNCTION, ("animal", "purrs")),
        feature_cue=_cue("What has long whiskers?", FfcType.FEATURE, ("whiskers",)),
        sentences=(
            "a cat is an animal and a quiet pet .",
            "a cat purrs softly on a warm lap .",
            "a cat has long whiskers , paws , and soft fur .",
        ),
    ),
    _make_item(
        word="bird",
        domain="animals",
        tags=("animal", "animate", "wings", "feathers", "beak", "chirps", "flies_air"),
        consumable_cue=None,
        fill_in_cue=_cue("An animal with feathers that chirps is a ...", FfcType.FEATURE, ("feathers", "chirps")),
        wh_cue=_cue("Which one chirps in a tree?", FfcType.FUNCTION, ("animal", "chirps"), wh_word="which"),
        class_cue=_cue("Find an animal.", FfcType.CLASS, ("animal",)),
        function_cue=_cue("What chirps and builds a nest?", FfcType.FUNCTION, ("animal", "chirps")),
        feature_cue=_cue("What has feathers?", FfcType.FEATURE, ("feathers",)),
        sentences=(
            "a bird is an animal that lives in trees .",
            "a bird chirps at dawn and builds a nest .",
            "a bird has feathers , wings , and a sharp beak .",
        ),
    ),
    _make_item(
        word="frog",
        domain="animals",
        tags=("animal", "animate", "hops", "croaks", "pond_dweller", "webbed_feet"),
        consumable_cue=None,
        fill_in_cue=_cue("A green pond animal that hops is a ...", FfcType.FUNCTION, ("animal", "hops")),
        wh_cue=_cue("Who can hop?", FfcType.FUNCTION, ("hops",), wh_word="who"),
        class_cue=_cue("Find an animal.", FfcType.CLASS, ("animal",)),
        function_cue=_cue("What hops onto lily pads?", FfcType.FUNCTION, ("hops", "croaks")),
        feature_cue=_cue("What has smooth green skin and webbed feet?", FfcType.FEATURE, ("webbed_feet",)),
        sentences=(
            "a frog is a green animal that lives by a pond .",
            "a frog can hop onto lily pads and croak at dusk .",
            "a frog has smooth green skin and webbed feet .",
        ),
    ),
    _make_item(
        word="duck",
        domain="animals",
        tags=(
            "animal",
            "animate",
            "wings",
            "feathers",
            "flies_air",
            "quacks",
            "pond_dweller",
            "webbed_feet",
            "flat_bill",
        ),
        consumable_cue=None,
        fill_in_cue=_cue("A swimming bird that quacks is a ...", FfcType.FUNCTION, ("animal", "quacks")),
        wh_cue=_cue("Which one quacks on a pond?", FfcType.FUNCTION, ("quacks",), wh_word="which"),
        class_cue=_cue("Find an animal.", FfcType.CLASS, ("animal",)),
        function_cue=_cue("What quacks and paddles on a lake?", FfcType.FUNCTION, ("quacks",)),
        feature_cue=_cue("What has a wide flat bill?", FfcType.FEATURE, ("flat_bill",)),
        sentences=(
            "a duck is an animal that swims on ponds .",
            "a duck quacks loudly and paddles across the lake .",
            "a duck has feathers , webbed feet , and a wide flat bill .",
        ),
    ),
    _make_item(
        word="cow",
        domain="animals",
        tags=("animal", "animate", "farm_animal", "moos", "hooves", "gives_milk"),
        consumable_cue=None,
        fill_in_cue=_cue("A farm animal that says moo is a ...", FfcType.CLASS, ("farm_animal", "moos")),
        wh_cue=_cue("Who gives fresh milk on a farm?", FfcType.FUNCTION, ("gives_milk",), wh_word="who"),
        class_cue=_cue("Find an animal.", FfcType.CLASS, ("animal",)),
        function_cue=_cue("What moos in a barn?", FfcType.FUNCTION, ("moos",)),
        feature_cue=_cue("What has black spots and hooves?", FfcType.FEATURE, ("hooves",)),
        sentences=(
            "a cow is a large farm animal .",
            "a cow moos in the barn and gives fresh milk .",
            "a cow has black spots and sturdy hooves .",
        ),
    ),
    _make_item(
        word="lion",
        domain="animals",
        tags=("animal", "animate", "wild_animal", "paws", "fur", "roars", "mane"),
        consumable_cue=None,
        fill_in_cue=_cue("A wild cat that roars is a ...", FfcType.FUNCTION, ("wild_animal", "roars")),
        wh_cue=_cue("Which one roars across the plain?", FfcType.FUNCTION, ("roars",), wh_word="which"),
        class_cue=_cue("Find an animal.", FfcType.CLASS, ("animal",)),
        function_cue=_cue("What roars loudly in the savanna?", FfcType.FUNCTION, ("roars",)),
        feature_cue=_cue("What has a big golden mane?", FfcType.FEATURE, ("mane",)),
        sentences=(
            "a lion is a wild animal of the savanna .",
            "a lion roars loudly across the plain .",
            "a lion has strong paws and a big golden mane .",
        ),
    ),
    _make_item(
        word="bee",
        domain="animals",
        tags=("animal", "animate", "insect", "wings", "flies_air", "buzzes", "makes_honey", "stripes"),
        consumable_cue=None,
        fill_in_cue=_cue("A striped insect that buzzes is a ...", FfcType.FEATURE, ("insect", "buzzes")),
        wh_cue=_cue("Who makes sweet honey in a hive?", FfcType.FUNCTION, ("makes_honey",), wh_word="who"),
        class_cue=_cue("Find an animal.", FfcType.CLASS, ("animal",)),
        function_cue=_cue("What buzzes from flower to flower?", FfcType.FUNCTION, ("buzzes",)),
        feature_cue=_cue("What has yellow and black stripes and tiny wings?", FfcType.FEATURE, ("stripes", "insect")),
        sentences=(
            "a bee is a tiny insect animal .",
            "a bee buzzes around flowers and makes sweet honey in a hive .",
            "a bee has yellow and black stripes and tiny wings .",
        ),
    ),
    # --- PEOPLE (8 items) ---
    _make_item(
        word="doctor",
        domain="people",
        tags=("person", "animate", "helper", "heals_sick", "stethoscope"),
        consumable_cue=None,
        fill_in_cue=_cue("A person who treats sick patients is a ...", FfcType.CLASS, ("person", "heals_sick")),
        wh_cue=_cue("Who helps sick patients feel better?", FfcType.FUNCTION, ("heals_sick",), wh_word="who"),
        class_cue=_cue("Find a person.", FfcType.CLASS, ("person",)),
        function_cue=_cue("Who listens to your heartbeat at a clinic?", FfcType.FUNCTION, ("heals_sick",)),
        feature_cue=_cue("Who wears a white coat and stethoscope?", FfcType.FEATURE, ("stethoscope",)),
        sentences=(
            "a doctor is a person who treats sick patients .",
            "a doctor listens to your heartbeat at a clinic .",
            "a doctor wears a white coat and carries a stethoscope .",
        ),
    ),
    _make_item(
        word="baker",
        domain="people",
        tags=("person", "animate", "helper", "bakes_loaves", "flour_apron"),
        consumable_cue=None,
        fill_in_cue=_cue("A person who bakes fresh loaves is a ...", FfcType.FUNCTION, ("person", "bakes_loaves")),
        wh_cue=_cue("Who bakes warm loaves in an oven?", FfcType.FUNCTION, ("bakes_loaves",), wh_word="who"),
        class_cue=_cue("Find a person.", FfcType.CLASS, ("person",)),
        function_cue=_cue("Who kneads dough at dawn?", FfcType.FUNCTION, ("bakes_loaves",)),
        feature_cue=_cue("Who wears a tall white hat dusted with flour?", FfcType.FEATURE, ("flour_apron",)),
        sentences=(
            "a baker is a person who bakes fresh loaves .",
            "a baker kneads dough and bakes warm loaves in an oven .",
            "a baker wears a tall white hat dusted with flour .",
        ),
    ),
    _make_item(
        word="pilot",
        domain="people",
        tags=("person", "animate", "helper", "flies_planes", "cockpit_wings_badge"),
        consumable_cue=None,
        fill_in_cue=_cue("The person who flies an airplane is a ...", FfcType.FUNCTION, ("person", "flies_planes")),
        wh_cue=_cue("Who flies an airplane through the clouds?", FfcType.FUNCTION, ("flies_planes",), wh_word="who"),
        class_cue=_cue("Find a person.", FfcType.CLASS, ("person",)),
        function_cue=_cue("Who steers a jet down the runway?", FfcType.FUNCTION, ("flies_planes",)),
        feature_cue=_cue("Who wears a headset and gold wings badge?", FfcType.FEATURE, ("cockpit_wings_badge",)),
        sentences=(
            "a pilot is a skilled person who flies jets .",
            "a pilot flies an airplane through the clouds and steers down the runway .",
            "a pilot wears a cockpit headset and a gold wings badge .",
        ),
    ),
    _make_item(
        word="teacher",
        domain="people",
        tags=("person", "animate", "helper", "teaches_class", "chalkboard_desk"),
        consumable_cue=None,
        fill_in_cue=_cue("A person who leads a classroom is a ...", FfcType.CLASS, ("person", "teaches_class")),
        wh_cue=_cue("Who teaches students in a classroom?", FfcType.FUNCTION, ("teaches_class",), wh_word="who"),
        class_cue=_cue("Find a person.", FfcType.CLASS, ("person",)),
        function_cue=_cue("Who explains lessons and grades homework?", FfcType.FUNCTION, ("teaches_class",)),
        feature_cue=_cue("Who stands beside a classroom chalkboard?", FfcType.FEATURE, ("chalkboard_desk",)),
        sentences=(
            "a teacher is a person who leads a classroom .",
            "a teacher explains lessons and teaches students in a classroom .",
            "a teacher stands beside a classroom chalkboard .",
        ),
    ),
    _make_item(
        word="farmer",
        domain="people",
        tags=("person", "animate", "helper", "grows_crops", "straw_hat"),
        consumable_cue=None,
        fill_in_cue=_cue("A person who grows crops in fields is a ...", FfcType.FUNCTION, ("person", "grows_crops")),
        wh_cue=_cue("Who plants seeds and harvests crops?", FfcType.FUNCTION, ("grows_crops",), wh_word="who"),
        class_cue=_cue("Find a person.", FfcType.CLASS, ("person",)),
        function_cue=_cue("Who drives a tractor across fields?", FfcType.FUNCTION, ("grows_crops",)),
        feature_cue=_cue("Who wears denim overalls and a straw hat?", FfcType.FEATURE, ("straw_hat",)),
        sentences=(
            "a farmer is a hardworking person on a farm .",
            "a farmer plants seeds , harvests crops , and drives a tractor .",
            "a farmer wears denim overalls and a straw hat .",
        ),
    ),
    _make_item(
        word="dentist",
        domain="people",
        tags=("person", "animate", "helper", "checks_teeth", "dental_mirror"),
        consumable_cue=None,
        fill_in_cue=_cue("A person who cleans your teeth is a ...", FfcType.FUNCTION, ("person", "checks_teeth")),
        wh_cue=_cue("Who checks your teeth for cavities?", FfcType.FUNCTION, ("checks_teeth",), wh_word="who"),
        class_cue=_cue("Find a person.", FfcType.CLASS, ("person",)),
        function_cue=_cue("Who polishes teeth and fixes cavities?", FfcType.FUNCTION, ("checks_teeth",)),
        feature_cue=_cue("Who holds a tiny angled tooth mirror?", FfcType.FEATURE, ("dental_mirror",)),
        sentences=(
            "a dentist is a person who cares for teeth .",
            "a dentist checks your teeth and cleans away plaque .",
            "a dentist holds a tiny angled tooth mirror .",
        ),
    ),
    _make_item(
        word="sailor",
        domain="people",
        tags=("person", "animate", "helper", "steers_ships", "anchor_cap"),
        consumable_cue=None,
        fill_in_cue=_cue("A person who works aboard a ship is a ...", FfcType.CLASS, ("person", "steers_ships")),
        wh_cue=_cue("Who steers a ship across the ocean?", FfcType.FUNCTION, ("steers_ships",), wh_word="who"),
        class_cue=_cue("Find a person.", FfcType.CLASS, ("person",)),
        function_cue=_cue("Who ties ropes and hoists sails at sea?", FfcType.FUNCTION, ("steers_ships",)),
        feature_cue=_cue("Who wears a navy cap with an anchor emblem?", FfcType.FEATURE, ("anchor_cap",)),
        sentences=(
            "a sailor is a person who works at sea .",
            "a sailor steers a ship and hoists sails across the ocean .",
            "a sailor wears a navy cap with an anchor emblem .",
        ),
    ),
    _make_item(
        word="painter",
        domain="people",
        tags=("person", "animate", "helper", "paints_art", "paint_palette"),
        consumable_cue=None,
        fill_in_cue=_cue("A person who paints pictures is a ...", FfcType.FUNCTION, ("person", "paints_art")),
        wh_cue=_cue("Who paints colorful pictures on canvas?", FfcType.FUNCTION, ("paints_art",), wh_word="who"),
        class_cue=_cue("Find a person.", FfcType.CLASS, ("person",)),
        function_cue=_cue("Who mixes colors to paint portraits?", FfcType.FUNCTION, ("paints_art",)),
        feature_cue=_cue("Who holds a wooden paint palette?", FfcType.FEATURE, ("paint_palette",)),
        sentences=(
            "a painter is a creative person who makes art .",
            "a painter mixes colors and paints colorful pictures on canvas .",
            "a painter holds a wooden paint palette .",
        ),
    ),
    # --- VEHICLES (8 items) ---
    _make_item(
        word="car",
        domain="vehicles",
        tags=("vehicle", "wheels", "roads", "drives_highway", "trunk_headlights"),
        consumable_cue=None,
        fill_in_cue=_cue("You drive down the highway in a ...", FfcType.FUNCTION, ("vehicle", "drives_highway")),
        wh_cue=_cue(
            "What do you drive on the highway?", FfcType.FUNCTION, ("vehicle", "drives_highway"), wh_word="what"
        ),
        class_cue=_cue("Find a vehicle.", FfcType.CLASS, ("vehicle",)),
        function_cue=_cue("What drives families along paved roads?", FfcType.FUNCTION, ("vehicle", "drives_highway")),
        feature_cue=_cue("What has four tires, headlights, and a trunk?", FfcType.FEATURE, ("trunk_headlights",)),
        sentences=(
            "a car is a road vehicle .",
            "you drive a car along paved roads and highways .",
            "a car has four tires , bright headlights , and a trunk .",
        ),
    ),
    _make_item(
        word="boat",
        domain="vehicles",
        tags=("vehicle", "watercraft", "floats", "sails_harbor", "hull_sail"),
        consumable_cue=None,
        fill_in_cue=_cue("A vehicle that floats on water is a ...", FfcType.CLASS, ("vehicle", "watercraft")),
        wh_cue=_cue(
            "Which one sails across a harbor?", FfcType.FUNCTION, ("watercraft", "sails_harbor"), wh_word="which"
        ),
        class_cue=_cue("Find a vehicle.", FfcType.CLASS, ("vehicle",)),
        function_cue=_cue("What sails across lakes and harbors?", FfcType.FUNCTION, ("watercraft", "sails_harbor")),
        feature_cue=_cue("What has a curved hull and white sail?", FfcType.FEATURE, ("hull_sail",)),
        sentences=(
            "a boat is a water vehicle .",
            "a boat floats and sails across lakes and harbors .",
            "a boat has a curved hull and a tall white sail .",
        ),
    ),
    _make_item(
        word="plane",
        domain="vehicles",
        tags=("vehicle", "wings", "flies_air", "jet_engines"),
        consumable_cue=None,
        fill_in_cue=_cue("A vehicle that flies above clouds is a ...", FfcType.CLASS, ("vehicle", "flies_air")),
        wh_cue=_cue("Which one flies high above the clouds?", FfcType.FUNCTION, ("flies_air",), wh_word="which"),
        class_cue=_cue("Find a vehicle.", FfcType.CLASS, ("vehicle",)),
        function_cue=_cue("What flies passengers across oceans?", FfcType.FUNCTION, ("vehicle", "flies_air")),
        feature_cue=_cue("What has metal wings and jet engines?", FfcType.FEATURE, ("jet_engines",)),
        sentences=(
            "a plane is an air vehicle .",
            "a plane flies passengers high above the clouds .",
            "a plane has wide metal wings and roaring jet engines .",
        ),
    ),
    _make_item(
        word="bike",
        domain="vehicles",
        tags=("vehicle", "wheels", "rideable", "two_pedals"),
        consumable_cue=None,
        fill_in_cue=_cue("You pedal down a trail on a ...", FfcType.FUNCTION, ("vehicle", "two_pedals")),
        wh_cue=_cue("What do you ride?", FfcType.FUNCTION, ("rideable",), wh_word="what"),
        class_cue=_cue("Find a vehicle.", FfcType.CLASS, ("vehicle",)),
        function_cue=_cue("What do you pedal along a park path?", FfcType.FUNCTION, ("two_pedals", "rideable")),
        feature_cue=_cue("What has two wheels, handlebars, and pedals?", FfcType.FEATURE, ("two_pedals",)),
        sentences=(
            "a bike is a two-wheeled vehicle .",
            "you ride and pedal a bike along a park path .",
            "a bike has two wheels , handlebars , and two pedals .",
        ),
    ),
    _make_item(
        word="train",
        domain="vehicles",
        tags=("vehicle", "wheels", "rail_tracks", "locomotive_cars"),
        consumable_cue=None,
        fill_in_cue=_cue("A vehicle that rolls on steel tracks is a ...", FfcType.CLASS, ("vehicle", "rail_tracks")),
        wh_cue=_cue("Which one chugs along steel tracks?", FfcType.FUNCTION, ("rail_tracks",), wh_word="which"),
        class_cue=_cue("Find a vehicle.", FfcType.CLASS, ("vehicle",)),
        function_cue=_cue("What pulls linked cars along railroad tracks?", FfcType.FUNCTION, ("rail_tracks",)),
        feature_cue=_cue("What has a locomotive engine and long linked cars?", FfcType.FEATURE, ("locomotive_cars",)),
        sentences=(
            "a train is a rail vehicle .",
            "a train chugs along steel railroad tracks .",
            "a train has a locomotive engine and long linked cars .",
        ),
    ),
    _make_item(
        word="sled",
        domain="vehicles",
        tags=("vehicle", "snow_glide", "metal_runners"),
        consumable_cue=None,
        fill_in_cue=_cue("You slide down a snowy hill on a ...", FfcType.FUNCTION, ("vehicle", "snow_glide")),
        wh_cue=_cue("What glides down a snowy hill?", FfcType.FUNCTION, ("snow_glide",), wh_word="what"),
        class_cue=_cue("Find a vehicle.", FfcType.CLASS, ("vehicle",)),
        function_cue=_cue("What glides over winter snow?", FfcType.FUNCTION, ("snow_glide",)),
        feature_cue=_cue("What has flat runners instead of wheels?", FfcType.FEATURE, ("metal_runners",)),
        sentences=(
            "a sled is a winter vehicle .",
            "you glide down a snowy hill on a sled .",
            "a sled has curved metal runners instead of wheels .",
        ),
    ),
    _make_item(
        word="rocket",
        domain="vehicles",
        tags=("vehicle", "space_launch", "nose_cone_thrusters"),
        consumable_cue=None,
        fill_in_cue=_cue("A vehicle that blasts into space is a ...", FfcType.CLASS, ("vehicle", "space_launch")),
        wh_cue=_cue("Which one launches astronauts into orbit?", FfcType.FUNCTION, ("space_launch",), wh_word="which"),
        class_cue=_cue("Find a vehicle.", FfcType.CLASS, ("vehicle",)),
        function_cue=_cue("What blasts off into outer space?", FfcType.FUNCTION, ("space_launch",)),
        feature_cue=_cue(
            "What has a pointed nose cone and fiery thrusters?", FfcType.FEATURE, ("nose_cone_thrusters",)
        ),
        sentences=(
            "a rocket is a space vehicle .",
            "a rocket launches astronauts into outer space .",
            "a rocket has a pointed nose cone and fiery thrusters .",
        ),
    ),
    _make_item(
        word="bus",
        domain="vehicles",
        tags=("vehicle", "wheels", "roads", "carries_riders", "long_rows_seats"),
        consumable_cue=None,
        fill_in_cue=_cue(
            "A big yellow vehicle that takes kids to school is a ...", FfcType.FEATURE, ("vehicle", "carries_riders")
        ),
        wh_cue=_cue(
            "Which one carries dozens of students to school?", FfcType.FUNCTION, ("carries_riders",), wh_word="which"
        ),
        class_cue=_cue("Find a vehicle.", FfcType.CLASS, ("vehicle",)),
        function_cue=_cue("What carries a crowd of riders along city stops?", FfcType.FUNCTION, ("carries_riders",)),
        feature_cue=_cue("What is long, yellow, and lined with rows of seats?", FfcType.FEATURE, ("long_rows_seats",)),
        sentences=(
            "a bus is a large road vehicle .",
            "a bus carries students to school and riders along city stops .",
            "a bus is long , yellow , and lined with rows of seats .",
        ),
    ),
    # --- TOOLS (8 items) ---
    _make_item(
        word="scissors",
        domain="tools",
        tags=("tool", "sharp_blades", "cuts_paper", "finger_loops"),
        consumable_cue=None,
        fill_in_cue=_cue("You cut paper with ...", FfcType.FUNCTION, ("tool", "cuts_paper")),
        wh_cue=_cue("What do you use to cut paper?", FfcType.FUNCTION, ("cuts_paper",), wh_word="what"),
        class_cue=_cue("Find a tool.", FfcType.CLASS, ("tool",)),
        function_cue=_cue("What snips paper and ribbon?", FfcType.FUNCTION, ("cuts_paper",)),
        feature_cue=_cue("What has two blades and finger loops?", FfcType.FEATURE, ("finger_loops",)),
        sentences=(
            "scissors are a handy cutting tool .",
            "you use scissors to cut paper and snip ribbon .",
            "scissors have two crossed blades and finger loops .",
        ),
    ),
    _make_item(
        word="hammer",
        domain="tools",
        tags=("tool", "pounds_nails", "iron_claw_head"),
        consumable_cue=None,
        fill_in_cue=_cue("You pound nails with a ...", FfcType.FUNCTION, ("tool", "pounds_nails")),
        wh_cue=_cue("What do you swing to pound nails?", FfcType.FUNCTION, ("pounds_nails",), wh_word="what"),
        class_cue=_cue("Find a tool.", FfcType.CLASS, ("tool",)),
        function_cue=_cue("What drives nails into wood?", FfcType.FUNCTION, ("pounds_nails",)),
        feature_cue=_cue("What has a heavy metal claw head?", FfcType.FEATURE, ("iron_claw_head",)),
        sentences=(
            "a hammer is a building tool .",
            "you swing a hammer to pound nails into wood .",
            "a hammer has a sturdy handle and a heavy metal claw head .",
        ),
    ),
    _make_item(
        word="broom",
        domain="tools",
        tags=("tool", "sweeps_floor", "straw_bristles"),
        consumable_cue=None,
        fill_in_cue=_cue("You sweep dusty floors with a ...", FfcType.FUNCTION, ("tool", "sweeps_floor")),
        wh_cue=_cue("What do you use to sweep dust off a floor?", FfcType.FUNCTION, ("sweeps_floor",), wh_word="what"),
        class_cue=_cue("Find a tool.", FfcType.CLASS, ("tool",)),
        function_cue=_cue("What sweeps crumbs into a pile?", FfcType.FUNCTION, ("sweeps_floor",)),
        feature_cue=_cue("What has a long wooden stick and stiff bristles?", FfcType.FEATURE, ("straw_bristles",)),
        sentences=(
            "a broom is a cleaning tool .",
            "you use a broom to sweep dust and crumbs off the floor .",
            "a broom has a long wooden stick and stiff bristles .",
        ),
    ),
    _make_item(
        word="saw",
        domain="tools",
        tags=("tool", "sharp_blades", "cuts_wood", "jagged_teeth"),
        consumable_cue=None,
        fill_in_cue=_cue("A jagged tool for cutting planks is a ...", FfcType.CLASS, ("tool", "cuts_wood")),
        wh_cue=_cue("Which one slices thick wooden planks?", FfcType.FUNCTION, ("cuts_wood",), wh_word="which"),
        class_cue=_cue("Find a tool.", FfcType.CLASS, ("tool",)),
        function_cue=_cue("What slices timber and wood boards?", FfcType.FUNCTION, ("cuts_wood",)),
        feature_cue=_cue("What has a flat metal blade with jagged teeth?", FfcType.FEATURE, ("jagged_teeth",)),
        sentences=(
            "a saw is a woodworking tool .",
            "you use a saw to slice timber and thick wooden planks .",
            "a saw has a flat metal blade lined with jagged teeth .",
        ),
    ),
    _make_item(
        word="wrench",
        domain="tools",
        tags=("tool", "tightens_bolts", "c_shaped_jaw"),
        consumable_cue=None,
        fill_in_cue=_cue("You tighten metal bolts with a ...", FfcType.FUNCTION, ("tool", "tightens_bolts")),
        wh_cue=_cue("What do you turn to tighten a bolt?", FfcType.FUNCTION, ("tightens_bolts",), wh_word="what"),
        class_cue=_cue("Find a tool.", FfcType.CLASS, ("tool",)),
        function_cue=_cue("What grips and turns hex nuts and bolts?", FfcType.FUNCTION, ("tightens_bolts",)),
        feature_cue=_cue("What has a curved steel jaw that grips nuts?", FfcType.FEATURE, ("c_shaped_jaw",)),
        sentences=(
            "a wrench is a repair tool .",
            "you turn a wrench to tighten metal nuts and bolts .",
            "a wrench has a curved steel jaw that grips nuts .",
        ),
    ),
    _make_item(
        word="shovel",
        domain="tools",
        tags=("tool", "digs_soil", "wide_scoop_blade"),
        consumable_cue=None,
        fill_in_cue=_cue("You dig garden holes with a ...", FfcType.FUNCTION, ("tool", "digs_soil")),
        wh_cue=_cue("What do you use to dig dirt in a yard?", FfcType.FUNCTION, ("digs_soil",), wh_word="what"),
        class_cue=_cue("Find a tool.", FfcType.CLASS, ("tool",)),
        function_cue=_cue("What digs holes in soil or snow?", FfcType.FUNCTION, ("digs_soil",)),
        feature_cue=_cue("What has a wide metal scoop at the end of a shaft?", FfcType.FEATURE, ("wide_scoop_blade",)),
        sentences=(
            "a shovel is a digging tool .",
            "you use a shovel to dig dirt and garden holes .",
            "a shovel has a wide metal scoop at the end of a long shaft .",
        ),
    ),
    _make_item(
        word="needle",
        domain="tools",
        tags=("tool", "sews_cloth", "tiny_eye_hole"),
        consumable_cue=None,
        fill_in_cue=_cue("You sew torn fabric with thread and a ...", FfcType.FUNCTION, ("tool", "sews_cloth")),
        wh_cue=_cue("Which one pulls thread through cloth?", FfcType.FUNCTION, ("sews_cloth",), wh_word="which"),
        class_cue=_cue("Find a tool.", FfcType.CLASS, ("tool",)),
        function_cue=_cue("What stitches cloth and hems?", FfcType.FUNCTION, ("sews_cloth",)),
        feature_cue=_cue("What is thin, silver, and has a tiny eye for thread?", FfcType.FEATURE, ("tiny_eye_hole",)),
        sentences=(
            "a needle is a sewing tool .",
            "you use a needle to stitch cloth and pull thread through fabric .",
            "a needle is thin , silver , and has a tiny eye for thread .",
        ),
    ),
    _make_item(
        word="ruler",
        domain="tools",
        tags=("tool", "measures_length", "inch_marks"),
        consumable_cue=None,
        fill_in_cue=_cue("You measure straight inches with a ...", FfcType.FUNCTION, ("tool", "measures_length")),
        wh_cue=_cue("What do you use to measure length?", FfcType.FUNCTION, ("measures_length",), wh_word="what"),
        class_cue=_cue("Find a tool.", FfcType.CLASS, ("tool",)),
        function_cue=_cue("What measures inches and draws straight lines?", FfcType.FUNCTION, ("measures_length",)),
        feature_cue=_cue("What has numbered inch and centimeter marks?", FfcType.FEATURE, ("inch_marks",)),
        sentences=(
            "a ruler is a measuring tool .",
            "you use a ruler to measure length and draw straight lines .",
            "a ruler has numbered inch and centimeter marks .",
        ),
    ),
    # --- CLOTHING (8 items) ---
    _make_item(
        word="coat",
        domain="clothing",
        tags=("clothing", "wearable", "warms_torso", "sleeves_buttons"),
        consumable_cue=None,
        fill_in_cue=_cue("A warm piece of winter clothing is a ...", FfcType.CLASS, ("clothing", "warms_torso")),
        wh_cue=_cue(
            "What do you wear outside in freezing snow?", FfcType.FUNCTION, ("clothing", "warms_torso"), wh_word="what"
        ),
        class_cue=_cue("Find a piece of clothing.", FfcType.CLASS, ("clothing", "wearable")),
        function_cue=_cue("What keeps your body warm in winter?", FfcType.FUNCTION, ("warms_torso",)),
        feature_cue=_cue("What has thick padded sleeves and a zipper?", FfcType.FEATURE, ("sleeves_buttons",)),
        sentences=(
            "a coat is a warm piece of clothing .",
            "you wear a coat outside to keep your body warm in winter .",
            "a coat has thick padded sleeves and a front zipper .",
        ),
    ),
    _make_item(
        word="hat",
        domain="clothing",
        tags=("clothing", "wearable", "shades_head", "round_brim"),
        consumable_cue=None,
        fill_in_cue=_cue("You wear a ... on top of your head.", FfcType.FUNCTION, ("clothing", "shades_head")),
        wh_cue=_cue("What do you put on your head for shade?", FfcType.FUNCTION, ("shades_head",), wh_word="what"),
        class_cue=_cue("Find a piece of clothing.", FfcType.CLASS, ("clothing", "wearable")),
        function_cue=_cue("What shades your eyes and head from sun?", FfcType.FUNCTION, ("shades_head",)),
        feature_cue=_cue("What has a round crown and sun brim?", FfcType.FEATURE, ("round_brim",)),
        sentences=(
            "a hat is a piece of clothing for your head .",
            "you wear a hat to shade your eyes from the sun .",
            "a hat has a round crown and a wide sun brim .",
        ),
    ),
    _make_item(
        word="boots",
        domain="clothing",
        tags=("clothing", "wearable", "footwear", "stomps_puddles", "rubber_soles"),
        consumable_cue=None,
        fill_in_cue=_cue("Waterproof footwear for rain puddles are ...", FfcType.CLASS, ("footwear", "stomps_puddles")),
        wh_cue=_cue(
            "What do you wear on your feet in mud?", FfcType.FUNCTION, ("footwear", "stomps_puddles"), wh_word="what"
        ),
        class_cue=_cue("Find a piece of clothing.", FfcType.CLASS, ("clothing", "wearable")),
        function_cue=_cue("What keeps your feet dry in muddy puddles?", FfcType.FUNCTION, ("stomps_puddles",)),
        feature_cue=_cue("What has tall waterproof ankles and thick rubber soles?", FfcType.FEATURE, ("rubber_soles",)),
        sentences=(
            "boots are a sturdy piece of clothing for your feet .",
            "you wear boots to keep your feet dry in muddy puddles .",
            "boots have tall waterproof ankles and thick rubber soles .",
        ),
    ),
    _make_item(
        word="gloves",
        domain="clothing",
        tags=("clothing", "wearable", "warms_hands", "five_fingers"),
        consumable_cue=None,
        fill_in_cue=_cue("You warm your fingers inside ...", FfcType.FUNCTION, ("clothing", "warms_hands")),
        wh_cue=_cue("What do you slip onto cold hands?", FfcType.FUNCTION, ("warms_hands",), wh_word="what"),
        class_cue=_cue("Find a piece of clothing.", FfcType.CLASS, ("clothing", "wearable")),
        function_cue=_cue("What keeps your hands warm in winter?", FfcType.FUNCTION, ("warms_hands",)),
        feature_cue=_cue("What has five separate finger pockets?", FfcType.FEATURE, ("five_fingers",)),
        sentences=(
            "gloves are a piece of clothing for your hands .",
            "you slip gloves onto cold hands to stay warm .",
            "gloves have five separate finger pockets .",
        ),
    ),
    _make_item(
        word="scarf",
        domain="clothing",
        tags=("clothing", "wearable", "wraps_neck", "knit_fringe"),
        consumable_cue=None,
        fill_in_cue=_cue("You wrap a knit ... around your neck.", FfcType.FUNCTION, ("clothing", "wraps_neck")),
        wh_cue=_cue(
            "What do you wrap around your neck in chilly wind?", FfcType.FUNCTION, ("wraps_neck",), wh_word="what"
        ),
        class_cue=_cue("Find a piece of clothing.", FfcType.CLASS, ("clothing", "wearable")),
        function_cue=_cue("What blocks cold wind around your neck?", FfcType.FUNCTION, ("wraps_neck",)),
        feature_cue=_cue("What is a long knit strip with fringed ends?", FfcType.FEATURE, ("knit_fringe",)),
        sentences=(
            "a scarf is a cozy piece of clothing .",
            "you wrap a scarf around your neck in chilly wind .",
            "a scarf is a long knit strip with fringed ends .",
        ),
    ),
    _make_item(
        word="belt",
        domain="clothing",
        tags=("clothing", "wearable", "holds_waist", "metal_buckle"),
        consumable_cue=None,
        fill_in_cue=_cue("A leather strap with a buckle is a ...", FfcType.FEATURE, ("clothing", "metal_buckle")),
        wh_cue=_cue("Which one fastens around your waist?", FfcType.FUNCTION, ("holds_waist",), wh_word="which"),
        class_cue=_cue("Find a piece of clothing.", FfcType.CLASS, ("clothing", "wearable")),
        function_cue=_cue("What holds loose pants up around your waist?", FfcType.FUNCTION, ("holds_waist",)),
        feature_cue=_cue("What has punched holes and a metal buckle?", FfcType.FEATURE, ("metal_buckle",)),
        sentences=(
            "a belt is a piece of clothing worn at the waist .",
            "a belt fastens around your waist to hold up pants .",
            "a belt has punched leather holes and a metal buckle .",
        ),
    ),
    _make_item(
        word="socks",
        domain="clothing",
        tags=("clothing", "wearable", "footwear", "cushions_feet", "cotton_toes"),
        consumable_cue=None,
        fill_in_cue=_cue(
            "You pull soft ... onto your feet inside shoes.", FfcType.FUNCTION, ("footwear", "cushions_feet")
        ),
        wh_cue=_cue(
            "What do you put on your feet before shoes?",
            FfcType.FUNCTION,
            ("footwear", "cushions_feet"),
            wh_word="what",
        ),
        class_cue=_cue("Find a piece of clothing.", FfcType.CLASS, ("clothing", "wearable")),
        function_cue=_cue("What cushions your heels inside sneakers?", FfcType.FUNCTION, ("cushions_feet",)),
        feature_cue=_cue("What are stretchy cotton tubes worn in pairs on feet?", FfcType.FEATURE, ("cotton_toes",)),
        sentences=(
            "socks are a soft piece of clothing for your feet .",
            "you put socks on before shoes to cushion your heels .",
            "socks are stretchy cotton tubes worn in pairs .",
        ),
    ),
    _make_item(
        word="glasses",
        domain="clothing",
        tags=("clothing", "wearable", "helps_see", "clear_lenses"),
        consumable_cue=None,
        fill_in_cue=_cue("You wear ... to see tiny print clearly.", FfcType.FUNCTION, ("helps_see",)),
        wh_cue=_cue("Which one helps blurry eyes read signs?", FfcType.FUNCTION, ("helps_see",), wh_word="which"),
        class_cue=_cue("Find a piece of clothing.", FfcType.CLASS, ("clothing", "wearable")),
        function_cue=_cue("What helps you focus on small print?", FfcType.FUNCTION, ("helps_see",)),
        feature_cue=_cue("What has two clear lenses in thin frames?", FfcType.FEATURE, ("clear_lenses",)),
        sentences=(
            "glasses are a wearable piece of clothing you put on your face .",
            "glasses help you see tiny print and read signs clearly .",
            "glasses have two clear lenses set in thin frames .",
        ),
    ),
    # --- FURNITURE (8 items) ---
    _make_item(
        word="chair",
        domain="furniture",
        tags=("furniture", "sit_on", "four_legs_backrest"),
        consumable_cue=None,
        fill_in_cue=_cue("You sit on a ...", FfcType.FUNCTION, ("sit_on",)),
        wh_cue=_cue("What do you sit on at a dining table?", FfcType.FUNCTION, ("sit_on",), wh_word="what"),
        class_cue=_cue("Find a piece of furniture.", FfcType.CLASS, ("furniture",)),
        function_cue=_cue("What do you sit on while eating dinner?", FfcType.FUNCTION, ("sit_on",)),
        feature_cue=_cue(
            "What has four legs, a flat seat, and an upright backrest?", FfcType.FEATURE, ("four_legs_backrest",)
        ),
        sentences=(
            "a chair is a piece of furniture .",
            "you sit on a chair at the dining table .",
            "a chair has four legs , a flat seat , and an upright backrest .",
        ),
    ),
    _make_item(
        word="bed",
        domain="furniture",
        tags=("furniture", "sleep_in", "mattress_pillow"),
        consumable_cue=None,
        fill_in_cue=_cue("You sleep at night in a ...", FfcType.FUNCTION, ("sleep_in",)),
        wh_cue=_cue("What do you sleep in at night?", FfcType.FUNCTION, ("sleep_in",), wh_word="what"),
        class_cue=_cue("Find a piece of furniture.", FfcType.CLASS, ("furniture",)),
        function_cue=_cue("What do you lie down on to rest overnight?", FfcType.FUNCTION, ("sleep_in",)),
        feature_cue=_cue("What has a soft mattress, blankets, and pillows?", FfcType.FEATURE, ("mattress_pillow",)),
        sentences=(
            "a bed is a piece of bedroom furniture .",
            "you sleep in a bed at night to rest .",
            "a bed has a soft mattress , blankets , and pillows .",
        ),
    ),
    _make_item(
        word="table",
        domain="furniture",
        tags=("furniture", "serves_meals", "wide_flat_top"),
        consumable_cue=None,
        fill_in_cue=_cue("You set dinner plates on a ...", FfcType.FUNCTION, ("serves_meals",)),
        wh_cue=_cue(
            "What do families gather around to eat meals?", FfcType.FUNCTION, ("serves_meals",), wh_word="what"
        ),
        class_cue=_cue("Find a piece of furniture.", FfcType.CLASS, ("furniture",)),
        function_cue=_cue("What holds bowls and dinner plates at mealtime?", FfcType.FUNCTION, ("serves_meals",)),
        feature_cue=_cue("What has a wide flat wooden top and four tall legs?", FfcType.FEATURE, ("wide_flat_top",)),
        sentences=(
            "a table is a piece of dining furniture .",
            "families set plates and gather around a table to eat meals .",
            "a table has a wide flat wooden top and four tall legs .",
        ),
    ),
    _make_item(
        word="sofa",
        domain="furniture",
        tags=("furniture", "lounges_family", "plush_cushions"),
        consumable_cue=None,
        fill_in_cue=_cue("A whole family relaxes together on a soft ...", FfcType.FUNCTION, ("lounges_family",)),
        wh_cue=_cue(
            "Which living room seat holds three people at once?", FfcType.FUNCTION, ("lounges_family",), wh_word="which"
        ),
        class_cue=_cue("Find a piece of furniture.", FfcType.CLASS, ("furniture",)),
        function_cue=_cue(
            "What soft living room seat lets several people watch movies?", FfcType.FUNCTION, ("lounges_family",)
        ),
        feature_cue=_cue("What has wide armrests and plush padded cushions?", FfcType.FEATURE, ("plush_cushions",)),
        sentences=(
            "a sofa is a piece of living room furniture .",
            "a family relaxes together on a soft sofa to watch movies .",
            "a sofa has wide armrests and plush padded cushions .",
        ),
    ),
    _make_item(
        word="desk",
        domain="furniture",
        tags=("furniture", "homework_surface", "study_drawers"),
        consumable_cue=None,
        fill_in_cue=_cue("You write homework at a study ...", FfcType.FUNCTION, ("homework_surface",)),
        wh_cue=_cue(
            "What do students study and write homework at?", FfcType.FUNCTION, ("homework_surface",), wh_word="what"
        ),
        class_cue=_cue("Find a piece of furniture.", FfcType.CLASS, ("furniture",)),
        function_cue=_cue(
            "What work surface holds a notebook and computer for study?", FfcType.FUNCTION, ("homework_surface",)
        ),
        feature_cue=_cue("What has a smooth writing top and side supply drawers?", FfcType.FEATURE, ("study_drawers",)),
        sentences=(
            "a desk is a piece of study furniture .",
            "students write homework and read at a wooden desk .",
            "a desk has a smooth writing top and side supply drawers .",
        ),
    ),
    _make_item(
        word="shelf",
        domain="furniture",
        tags=("furniture", "displays_books", "wall_ledge"),
        consumable_cue=None,
        fill_in_cue=_cue("You line up storybooks neatly along a ...", FfcType.FUNCTION, ("displays_books",)),
        wh_cue=_cue("Which wooden ledge holds rows of books?", FfcType.FUNCTION, ("displays_books",), wh_word="which"),
        class_cue=_cue("Find a piece of furniture.", FfcType.CLASS, ("furniture",)),
        function_cue=_cue("What holds neat rows of books and framed photos?", FfcType.FUNCTION, ("displays_books",)),
        feature_cue=_cue("What is a flat horizontal board mounted on wall brackets?", FfcType.FEATURE, ("wall_ledge",)),
        sentences=(
            "a shelf is a piece of storage furniture .",
            "you line up storybooks and framed photos along a shelf .",
            "a shelf is a flat horizontal board mounted on brackets .",
        ),
    ),
    _make_item(
        word="stool",
        domain="furniture",
        tags=("furniture", "step_seat", "backless_seat"),
        consumable_cue=None,
        fill_in_cue=_cue("You step up to reach a high cabinet on a ...", FfcType.FUNCTION, ("step_seat",)),
        wh_cue=_cue(
            "Which backless seat sits beside a kitchen counter?", FfcType.FEATURE, ("backless_seat",), wh_word="which"
        ),
        class_cue=_cue("Find a piece of furniture.", FfcType.CLASS, ("furniture",)),
        function_cue=_cue("What small backless seat helps you reach high counters?", FfcType.FUNCTION, ("step_seat",)),
        feature_cue=_cue("What has a round wooden seat with no backrest or arms?", FfcType.FEATURE, ("backless_seat",)),
        sentences=(
            "a stool is a compact piece of furniture .",
            "you step up on a stool to reach a high kitchen counter .",
            "a stool has a round wooden seat with no backrest or arms .",
        ),
    ),
    _make_item(
        word="dresser",
        domain="furniture",
        tags=("furniture", "stores_clothes", "stacked_drawers"),
        consumable_cue=None,
        fill_in_cue=_cue("You store folded shirts inside a bedroom ...", FfcType.FUNCTION, ("stores_clothes",)),
        wh_cue=_cue(
            "What bedroom cabinet stores folded clothes in drawers?",
            FfcType.FUNCTION,
            ("stores_clothes",),
            wh_word="what",
        ),
        class_cue=_cue("Find a piece of furniture.", FfcType.CLASS, ("furniture",)),
        function_cue=_cue("What stores folded sweaters and socks in a bedroom?", FfcType.FUNCTION, ("stores_clothes",)),
        feature_cue=_cue("What has tall stacked pull-out drawers with knobs?", FfcType.FEATURE, ("stacked_drawers",)),
        sentences=(
            "a dresser is a piece of bedroom furniture .",
            "you store folded shirts and socks inside a bedroom dresser .",
            "a dresser has tall stacked pull-out drawers with knobs .",
        ),
    ),
)


def build_lrffc_word_prediction_corpus(items: tuple[LrffcItem, ...] = LRFFC_ITEMS) -> tuple[str, ...]:
    """Return plain-text sentences exposing Class, Function, and Feature for every LRFFC item."""
    corpus: list[str] = []
    for item in items:
        corpus.extend(item.sentences)
    return tuple(corpus)
