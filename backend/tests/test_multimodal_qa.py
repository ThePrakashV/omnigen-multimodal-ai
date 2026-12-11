"""Phase 22A: rule-based question answering over a scene (no model, no network)."""
from types import SimpleNamespace

import pytest

from src.multimodal import qa
from src.multimodal import scene as sc
from src.multimodal.errors import MultimodalInputError

W, H = 1000, 600


def det(label, x1, y1, x2, y2, conf=0.9):
    return SimpleNamespace(label=label, confidence=conf, x1=x1, y1=y1, x2=x2, y2=y2)


@pytest.fixture()
def scene() -> sc.Scene:
    return sc.build_scene(
        [
            det("person", 100, 100, 200, 300),
            det("person", 700, 100, 800, 300),
            det("car", 300, 350, 600, 550),
        ],
        W,
        H,
    )


def ask(question, scene):
    return qa.answer_question(question, scene)


# ------------------------------------------------------------------- count
@pytest.mark.parametrize(
    "question,value",
    [
        ("How many people are in the image?", 2),
        ("how many persons", 2),
        ("How many cars are there?", 1),
        ("how many dogs are there", 0),
        ("how many buses", 0),
        ("how many men are visible", 2),
    ],
)
def test_count(scene, question, value):
    result = ask(question, scene)
    assert result["kind"] == "count"
    assert result["value"] == value


def test_count_multiword_label():
    scene = sc.build_scene([det("cell phone", 1, 1, 20, 40), det("cell phone", 50, 1, 70, 40)], W, H)
    assert ask("how many cell phones are there?", scene)["value"] == 2


# ------------------------------------------------------------------ exists
def test_exists_yes_and_no(scene):
    assert ask("Is there a car?", scene)["value"] is True
    no = ask("is there a dog in the picture", scene)
    assert no["value"] is False and "may still be there" in no["answer"]


def test_exists_anything(scene):
    assert ask("is there anything", scene)["value"] is True
    assert ask("is there anything", sc.build_scene([], W, H))["value"] is False


# ------------------------------------------------------------------- where
def test_where(scene):
    result = ask("Where is the car?", scene)
    assert result["kind"] == "where"
    assert result["answer"] == "car: bottom (medium)."
    assert ask("where is the dog", scene)["value"] == 0


def test_where_lists_each_instance(scene):
    answer = ask("where are the people in the image", scene)["answer"]
    assert "person 1: left" in answer and "person 2: right" in answer


# ---------------------------------------------------------------- relations
def test_relation_yes(scene):
    result = ask("Is the person above the car?", scene)
    assert result["value"] is True
    assert result["answer"] == "Yes, person 1 is above car."
    assert ask("is the car below the person", scene)["value"] is True


def test_relation_no(scene):
    result = ask("is the person left of the car?", scene)
    assert result["value"] is False
    assert result["answer"] == "No, I found no person that is left of a car."


def test_relation_with_to_the(scene):
    assert ask("is the person to the left of the person", scene)["value"] is True


def test_relation_between_same_label_never_pairs_object_with_itself():
    scene = sc.build_scene([det("person", 100, 100, 200, 300)], W, H)
    assert ask("is the person near the person", scene)["value"] is False


def test_relation_near(scene):
    assert ask("is the car near the person", scene)["value"] is False
    close = sc.build_scene([det("cat", 100, 100, 200, 200), det("dog", 230, 100, 330, 200)], W, H)
    assert ask("is the cat next to the dog", close)["value"] is True


def test_relation_inside():
    scene = sc.build_scene([det("person", 100, 100, 300, 500), det("backpack", 150, 150, 220, 250)], W, H)
    assert ask("is the backpack inside the person", scene)["value"] is True


def test_relation_missing_object_is_cannot_tell(scene):
    result = ask("is the dog above the car", scene)
    assert result["value"] is None
    assert "did not detect a dog" in result["answer"]


# ---------------------------------------------------------------- other kinds
def test_describe(scene):
    result = ask("What do you see?", scene)
    assert result["kind"] == "describe"
    assert "3 objects detected" in result["answer"]
    assert ask("what is in the image", scene)["kind"] == "describe"


def test_unknown_object(scene):
    result = ask("how many unicorns are there", scene)
    assert result["kind"] == "unknown_object"
    assert "80" in result["answer"]


def test_unsupported_question_is_honest(scene):
    result = ask("Why is the sky grey?", scene)
    assert result["kind"] == "unsupported"
    assert result["value"] is None
    assert "vision-language" in result["answer"]


def test_every_answer_states_its_basis(scene):
    for question in ["how many cars", "what do you see", "why"]:
        result = ask(question, scene)
        assert result["basis"] == "detections"
        assert result["limitations"]


# --------------------------------------------------------------------- helpers
@pytest.mark.parametrize(
    "phrase,expected",
    [
        ("the people", "person"),
        ("a bus", "bus"),
        ("buses", "bus"),
        ("vases", "vase"),
        ("sandwiches", "sandwich"),
        ("tvs", "tv"),
        ("sofa", "couch"),
        ("skis", "skis"),
        ("traffic lights", "traffic light"),
        ("unicorn", None),
        ("", None),
    ],
)
def test_resolve_label(phrase, expected):
    assert qa.resolve_label(phrase, set()) == expected


def test_resolve_label_prefers_labels_in_the_scene():
    assert qa.resolve_label("widgets", {"widget"}) == "widget"


@pytest.mark.parametrize("bad", ["", "   ", "?", "x" * (qa.MAX_QUESTION_CHARS + 1), None, 5])
def test_bad_question_is_rejected(scene, bad):
    with pytest.raises(MultimodalInputError):
        ask(bad, scene)