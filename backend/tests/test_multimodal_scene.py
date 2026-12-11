"""Phase 22A: scene geometry (pure functions, no model, no network)."""
import json
import math
from types import SimpleNamespace

import pytest

from src.multimodal import scene as sc
from src.multimodal.errors import MultimodalInputError

W, H = 1000, 600


def det(label, x1, y1, x2, y2, conf=0.9):
    return SimpleNamespace(label=label, confidence=conf, x1=x1, y1=y1, x2=x2, y2=y2)


def base_scene() -> sc.Scene:
    return sc.build_scene(
        [
            det("person", 100, 100, 200, 300),
            det("person", 700, 100, 800, 300),
            det("car", 300, 350, 600, 550),
        ],
        W,
        H,
    )


def predicates(scene: sc.Scene) -> list[tuple[str, str, str]]:
    return [(scene.names[r.subject], r.predicate, scene.names[r.object]) for r in scene.relations]


# ------------------------------------------------------------------- scene
def test_counts_and_names():
    scene = base_scene()
    assert scene.counts == {"person": 2, "car": 1}
    assert scene.names == {0: "person 1", 1: "person 2", 2: "car"}
    assert scene.dropped == 0


def test_relations_between_separate_objects():
    assert predicates(base_scene()) == [
        ("person 1", "left_of", "person 2"),
        ("person 1", "above", "car"),
        ("person 2", "above", "car"),
    ]


def test_region_and_size():
    scene = base_scene()
    assert [sc.region_of(o, W, H) for o in scene.objects] == ["left", "right", "bottom"]
    assert sc.size_class(scene.objects[2], W, H) == "medium"


def test_size_small_and_large():
    scene = sc.build_scene([det("cup", 10, 10, 40, 40), det("bus", 0, 0, 900, 550)], W, H)
    assert sc.size_class(scene.objects[0], W, H) == "small"
    assert sc.size_class(scene.objects[1], W, H) == "large"


def test_inside_and_contains():
    scene = sc.build_scene([det("person", 100, 100, 300, 500), det("backpack", 150, 150, 220, 250)], W, H)
    assert sc.contact(scene.objects[1], scene.objects[0]) == "inside"
    assert sc.contact(scene.objects[0], scene.objects[1]) == "contains"
    assert predicates(scene) == [("person", "contains", "backpack")]


def test_overlap_gets_direction():
    scene = sc.build_scene([det("person", 100, 100, 300, 400), det("car", 250, 150, 600, 450)], W, H)
    assert sc.contact(scene.objects[0], scene.objects[1]) == "overlaps"
    assert predicates(scene) == [("person", "overlaps", "car"), ("person", "left_of", "car")]


def test_near_only_when_close_and_separate():
    close = sc.build_scene([det("cat", 100, 100, 200, 200), det("dog", 230, 100, 330, 200)], W, H)
    assert ("cat", "near", "dog") in predicates(close)
    far = base_scene()
    assert all(p != "near" for _, p, _ in predicates(far))


def test_holds_near_is_true_for_touching_boxes():
    scene = sc.build_scene([det("person", 100, 100, 300, 400), det("car", 250, 150, 600, 450)], W, H)
    assert sc.holds("near", scene.objects[0], scene.objects[1], W, H)


def test_direction_none_when_centres_almost_equal():
    scene = sc.build_scene([det("a", 100, 100, 200, 200), det("b", 110, 105, 210, 205)], W, H)
    assert sc.direction(scene.objects[0], scene.objects[1], W, H) is None


def test_boxes_are_clipped_to_the_image():
    scene = sc.build_scene([det("car", -50, -20, 1200, 700)], W, H)
    o = scene.objects[0]
    assert (o.x1, o.y1, o.x2, o.y2) == (0, 0, W, H)


def test_min_confidence_filters_and_reindexes():
    scene = sc.build_scene([det("a", 0, 0, 10, 10, 0.2), det("b", 20, 20, 30, 30, 0.8)], W, H, min_confidence=0.5)
    assert [o.label for o in scene.objects] == ["b"]
    assert scene.objects[0].index == 0


def test_object_limit_keeps_most_confident_in_input_order():
    rows = [det(f"o{i}", i * 5, 0, i * 5 + 4, 10, conf=0.5 + i / 1000) for i in range(sc.MAX_OBJECTS + 3)]
    scene = sc.build_scene(rows, W, H)
    assert len(scene.objects) == sc.MAX_OBJECTS
    assert scene.dropped == 3
    labels = [o.label for o in scene.objects]
    assert labels == sorted(labels, key=lambda s: int(s[1:]))
    assert "o0" not in labels and f"o{sc.MAX_OBJECTS + 2}" in labels


# ----------------------------------------------------------------- summary
def test_summary_empty_scene():
    text = sc.summarize(sc.build_scene([], W, H))
    assert text.startswith("No objects were detected")


def test_summary_mentions_counts_and_relations():
    text = sc.summarize(base_scene())
    assert "3 objects detected: 2 person, 1 car." in text
    assert "person 1 is left of person 2" in text
    assert "Largest: car" in text


def test_to_dict_is_json_ready():
    data = sc.to_dict(base_scene())
    json.dumps(data)
    assert data["object_count"] == 3
    assert data["objects"][2]["name"] == "car"
    assert data["objects"][2]["box"] == {"x1": 300.0, "y1": 350.0, "x2": 600.0, "y2": 550.0}
    assert data["relations"][0]["text"] == "person 1 is left of person 2"
    assert data["limitations"]


def test_real_detection_dataclass_shape_works():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Detection:  # same fields as src.vision.detector.Detection
        class_id: int
        label: str
        confidence: float
        x1: float
        y1: float
        x2: float
        y2: float

    scene = sc.build_scene([Detection(0, "person", 0.9, 10, 10, 50, 90)], W, H)
    assert scene.counts == {"person": 1}


# ------------------------------------------------------------------ errors
@pytest.mark.parametrize(
    "bad",
    [
        det("car", 10, 10, 10, 50),  # zero width
        det("car", 2000, 10, 2100, 50),  # fully outside the image
        det("", 1, 1, 5, 5),
        det("car", math.nan, 1, 5, 5),
        SimpleNamespace(label="car"),  # missing fields
        det("car", "x", 1, 5, 5),
    ],
)
def test_invalid_detection_is_rejected(bad):
    with pytest.raises(MultimodalInputError):
        sc.build_scene([bad], W, H)


@pytest.mark.parametrize("w,h", [(0, 100), (100, -1), (100.5, 100), (True, 100), (30000, 100)])
def test_invalid_image_size_is_rejected(w, h):
    with pytest.raises(MultimodalInputError):
        sc.build_scene([], w, h)


def test_invalid_min_confidence_is_rejected():
    with pytest.raises(MultimodalInputError):
        sc.build_scene([], W, H, min_confidence=1.5)