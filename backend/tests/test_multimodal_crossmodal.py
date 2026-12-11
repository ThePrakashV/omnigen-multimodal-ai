"""Phase 22B-3: spoken words versus detections (pure functions, no model)."""
from types import SimpleNamespace

import pytest

from src.multimodal import crossmodal as cm
from src.multimodal import scene as sc
from src.multimodal import service
from src.multimodal.errors import MultimodalInputError

W, H = 1000, 600


def det(label, x1=10, y1=10, x2=60, y2=90, conf=0.9):
    return SimpleNamespace(label=label, confidence=conf, x1=x1, y1=y1, x2=x2, y2=y2)


def scene_of(*labels) -> sc.Scene:
    return sc.build_scene([det(label, 10 + 80 * i, 10, 60 + 80 * i, 90) for i, label in enumerate(labels)], W, H)


def labels_of(text):
    return [(m["label"], m["negated"]) for m in cm.extract_mentions(text)]


# ------------------------------------------------------------------ mentions
def test_mentions_basic():
    assert labels_of("I can see a person and a dog") == [("person", False), ("dog", False)]


def test_mentions_plurals_and_synonyms():
    assert labels_of("two cars and three people") == [("car", False), ("person", False)]
    assert labels_of("a man with a bike") == [("person", False), ("bicycle", False)]


def test_mentions_prefer_two_word_class_names():
    assert labels_of("a teddy bear and a hot dog") == [("teddy bear", False), ("hot dog", False)]
    assert labels_of("a cell phone on the dining table") == [("cell phone", False), ("dining table", False)]


def test_mentions_negation():
    assert labels_of("there is no dog") == [("dog", True)]
    assert labels_of("I don't see a car") == [("car", True)]
    assert labels_of("a person without a bag") == [("person", False), ("handbag", True)]
    assert labels_of("no dog but a person") == [("dog", True), ("person", False)]


def test_mentions_are_listed_once_and_positive_wins():
    assert labels_of("a dog, a dog and another dog") == [("dog", False)]
    assert labels_of("no dog, wait, there is a dog") == [("dog", False)]


def test_mentions_none_found():
    assert cm.extract_mentions("hello there, nice weather today") == []
    assert cm.extract_mentions("") == []


def test_mentions_homonyms_are_a_known_limit():
    assert labels_of("I like the colour orange") == [("orange", False)]  # documented limitation


# ------------------------------------------------------------------- compare
def test_compare_all_groups():
    mentions = cm.extract_mentions("a person and a dog, but no car and no bus")
    result = cm.compare_mentions(mentions, scene_of("person", "car", "tie"))
    assert result["confirmed"] == ["person"]
    assert result["mentioned_not_detected"] == ["dog"]
    assert result["absence_contradicted"] == ["car"]
    assert result["absence_consistent"] == ["bus"]
    assert result["detected_not_mentioned"] == ["tie"]
    assert "Matches the photo: person." in result["summary"]
    assert "Mentioned but not detected: dog." in result["summary"]
    assert "Said to be absent but detected: car." in result["summary"]
    assert "Detected but not mentioned: tie." in result["summary"]


def test_compare_nothing_mentioned():
    result = cm.compare_mentions([], scene_of("person"))
    assert result["summary"] == "No known objects were mentioned. Detected but not mentioned: person."
    empty = cm.compare_mentions([], scene_of())
    assert empty["summary"] == "No known objects were mentioned and none were detected."


def test_compare_empty_scene_with_mentions():
    result = cm.compare_mentions(cm.extract_mentions("a dog"), scene_of())
    assert result["mentioned_not_detected"] == ["dog"] and result["confirmed"] == []


# ------------------------------------------------------------- spoken question
@pytest.mark.parametrize(
    "spoken,expected",
    [
        ("Hey, how many people are there?", "how many people are there?"),
        ("Okay, can you tell me how many cars are there", "how many cars are there"),
        ("Um... uh, is there a car?", "is there a car?"),
        ("  How many dogs?  ", "How many dogs?"),
        ("please tell me where is the car", "where is the car"),
    ],
)
def test_clean_spoken_question(spoken, expected):
    assert cm.clean_spoken_question(spoken) == expected


@pytest.mark.parametrize("spoken", ["", "   ", None, "Hey, um, okay"])
def test_clean_spoken_question_rejects_empty(spoken):
    with pytest.raises(MultimodalInputError):
        cm.clean_spoken_question(spoken)


def test_require_speech():
    assert cm.require_speech("  a   b ") == "a b"
    with pytest.raises(MultimodalInputError, match="No speech"):
        cm.require_speech("   ")


def test_language_notes():
    assert cm.language_notes("en") == []
    assert "'ta'" in cm.language_notes("ta")[0]


# ------------------------------------------------------------------- service
def test_ask_by_voice_answers_from_the_detections():
    dets = [det("person"), det("person", 100, 10, 160, 90), det("car", 300, 300, 500, 450)]
    result = service.ask_by_voice(dets, W, H, "Hey, how many people are there?")
    assert result["question"] == "how many people are there?"
    assert result["answer"]["kind"] == "count" and result["answer"]["value"] == 2
    assert result["object_count"] == 3


def test_ask_by_voice_non_question_is_unsupported_not_a_crash():
    result = service.ask_by_voice([det("person")], W, H, "What a lovely day")
    assert result["answer"]["kind"] == "unsupported"


def test_check_description_service():
    result = service.check_description([det("person"), det("tie", 20, 20, 40, 40)], W, H, "I see a person and a dog")
    assert [m["label"] for m in result["mentions"]] == ["person", "dog"]
    assert result["comparison"]["detected_not_mentioned"] == ["tie"]
    assert result["scene"]["counts"] == {"person": 1, "tie": 1}


def test_check_description_needs_speech():
    with pytest.raises(MultimodalInputError):
        service.check_description([], W, H, "  ")