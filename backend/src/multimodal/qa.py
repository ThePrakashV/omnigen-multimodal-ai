"""Rule-based question answering over a scene (Phase 22A).

This is the detection-only fallback for Visual Question Answering: it answers a
small set of question shapes from the detections and nothing else. It never
guesses. Open questions ("why is he sad?") need a vision-language model, which
is a later part of Phase 22.
"""
from __future__ import annotations

import re

from src.multimodal import scene as sc
from src.multimodal.errors import MultimodalInputError

MAX_QUESTION_CHARS = 300

COCO_LABELS = frozenset(
    [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
        "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
        "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
        "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
        "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
        "hair drier", "toothbrush",
    ]
)

SYNONYMS = {
    "man": "person", "men": "person", "woman": "person", "women": "person",
    "people": "person", "child": "person", "children": "person", "kid": "person",
    "kids": "person", "boy": "person", "girl": "person", "human": "person",
    "humans": "person", "pedestrian": "person", "pedestrians": "person",
    "bike": "bicycle", "bikes": "bicycle", "motorbike": "motorcycle",
    "plane": "airplane", "aeroplane": "airplane", "sofa": "couch",
    "television": "tv", "phone": "cell phone", "phones": "cell phone",
    "mobile": "cell phone", "smartphone": "cell phone", "ball": "sports ball",
    "balls": "sports ball", "table": "dining table", "plant": "potted plant",
    "plants": "potted plant", "glass": "wine glass", "glasses": "wine glass",
    "knives": "knife", "mice": "mouse", "bag": "handbag", "bags": "handbag",
}

PREDICATES = {
    "left of": "left_of", "right of": "right_of", "above": "above", "over": "above",
    "on top of": "above", "below": "below", "under": "below", "beneath": "below",
    "inside": "inside", "near": "near", "next to": "near", "close to": "near",
}
_PREDICATE_TEXT = "|".join(sorted(map(re.escape, PREDICATES), key=len, reverse=True))

_ARTICLES = re.compile(r"^(?:the|a|an|any|some)\s+")
_IMAGE_TAIL = re.compile(r"\s+(?:in|on|of|from)\s+(?:the|this)\s+(?:image|picture|photo|scene|frame)$")
_DESCRIBE = re.compile(
    r"^(?:describe\b.*|what (?:do|can) you see\b.*|what(?:'s| is| are) (?:in|on|visible in) "
    r"(?:the|this) (?:image|picture|photo|scene|frame)|what (?:objects|things|items)\b.*)$"
)
_RELATION = re.compile(
    rf"^(?:is|are) (?!there\b)(.+?)(?: to the)? ({_PREDICATE_TEXT}) (?:the |a |an )?(.+)$"
)
_COUNT = re.compile(r"^how many (.+?)(?: (?:are|is|can|do|does|there|visible)\b.*)?$")
_WHERE = re.compile(r"^where (?:is|are) (.+)$")
_EXISTS = re.compile(
    r"^(?:is there|are there|do you see|can you see|is there any|are there any)\s+(.+)$"
)
_ANYTHING = {"anything", "something", "object", "objects", "any object", "any objects"}


def _normalize(question: str) -> str:
    if not isinstance(question, str):
        raise MultimodalInputError("The question must be text.")
    text = re.sub(r"[?!.]+$", "", question.strip().lower())
    text = re.sub(r"\s+", " ", text)
    if not text:
        raise MultimodalInputError("The question is empty.")
    if len(question) > MAX_QUESTION_CHARS:
        raise MultimodalInputError(f"The question is longer than {MAX_QUESTION_CHARS} characters.")
    return text


def _forms(word: str) -> list[str]:
    forms = [word]
    if word in SYNONYMS:
        forms.append(SYNONYMS[word])
    if word.endswith("ies") and len(word) > 3:
        forms.append(word[:-3] + "y")
    if word.endswith("es") and len(word) > 2:
        forms.append(word[:-2])
    if word.endswith("s") and len(word) > 1:
        forms.append(word[:-1])
    return forms


def resolve_label(phrase: str, scene_labels: set[str]) -> str | None:
    """Map words from a question to a detector label, or None if unknown."""
    text = _ARTICLES.sub("", phrase.strip())
    if not text:
        return None
    known = set(scene_labels) | COCO_LABELS
    for candidate in [text] + [
        " ".join(text.split()[:-1] + [form]) for form in _forms(text.split()[-1])
    ]:
        if candidate in known:
            return candidate
        if candidate in SYNONYMS and SYNONYMS[candidate] in known:
            return SYNONYMS[candidate]
    return None


def _result(kind: str, answer: str, value=None, evidence: list[str] | None = None) -> dict:
    return {
        "kind": kind,
        "answer": answer,
        "value": value,
        "evidence": evidence or [],
        "basis": "detections",
        "limitations": list(sc.LIMITATIONS),
    }


def _unknown(phrase: str) -> dict:
    return _result(
        "unknown_object",
        f"I do not know the object '{phrase}'. The detector only knows 80 everyday "
        "classes (people, vehicles, animals, furniture, food and similar).",
    )


def _of_label(scene: sc.Scene, label: str) -> list[sc.SceneObject]:
    return [o for o in scene.objects if o.label == label]


def answer_question(question: str, scene: sc.Scene) -> dict:
    """Answer one question from the scene. Returns kind, answer, value, evidence."""
    text = _normalize(question)
    labels = {o.label for o in scene.objects}

    if _DESCRIBE.match(text):
        return _result("describe", sc.summarize(scene), len(scene.objects),
                       [scene.names[o.index] for o in scene.objects])

    text = _IMAGE_TAIL.sub("", text)

    match = _RELATION.match(text)
    if match:
        return _answer_relation(scene, labels, match.group(1), match.group(2), match.group(3))

    match = _COUNT.match(text)
    if match:
        label = resolve_label(match.group(1), labels)
        if label is None:
            return _unknown(match.group(1))
        found = _of_label(scene, label)
        return _result(
            "count",
            f"I counted {len(found)} {label}. (Objects that are hidden or too small can be missed.)",
            len(found),
            [scene.names[o.index] for o in found],
        )

    match = _WHERE.match(text)
    if match:
        label = resolve_label(match.group(1), labels)
        if label is None:
            return _unknown(match.group(1))
        found = _of_label(scene, label)
        if not found:
            return _result("where", f"I did not detect any {label}.", 0)
        places = "; ".join(
            f"{scene.names[o.index]}: {sc.region_of(o, scene.width, scene.height)} "
            f"({sc.size_class(o, scene.width, scene.height)})"
            for o in found
        )
        return _result("where", places + ".", len(found), [scene.names[o.index] for o in found])

    match = _EXISTS.match(text)
    if match:
        phrase = _ARTICLES.sub("", match.group(1))
        if phrase in _ANYTHING:
            return _result(
                "exists",
                "Yes, I detected objects." if scene.objects else "No, I detected no objects.",
                bool(scene.objects),
            )
        label = resolve_label(phrase, labels)
        if label is None:
            return _unknown(phrase)
        found = _of_label(scene, label)
        if found:
            return _result("exists", f"Yes, I detected {len(found)} {label}.", True,
                           [scene.names[o.index] for o in found])
        return _result(
            "exists",
            f"No, I did not detect a {label}. (It may still be there: the detector can miss objects.)",
            False,
        )

    return _result(
        "unsupported",
        "I can answer: how many X, is there X, where is X, is X left of / right of / above / "
        "below / inside / near Y, and what do you see. Open questions need the "
        "vision-language model, which is a later part of Phase 22.",
    )


def _answer_relation(
    scene: sc.Scene, labels: set[str], first: str, word: str, second: str
) -> dict:
    label_a = resolve_label(first, labels)
    if label_a is None:
        return _unknown(first)
    label_b = resolve_label(second, labels)
    if label_b is None:
        return _unknown(second)
    predicate = PREDICATES[word]
    group_a, group_b = _of_label(scene, label_a), _of_label(scene, label_b)
    if not group_a or not group_b:
        missing = label_a if not group_a else label_b
        return _result("relation", f"I cannot tell: I did not detect a {missing}.", None)
    for a in group_a:
        for b in group_b:
            if a.index != b.index and sc.holds(predicate, a, b, scene.width, scene.height):
                names = [scene.names[a.index], scene.names[b.index]]
                return _result(
                    "relation",
                    f"Yes, {names[0]} {sc.PHRASES[predicate]} {names[1]}.",
                    True,
                    names,
                )
    return _result(
        "relation",
        f"No, I found no {label_a} that {sc.PHRASES[predicate]} a {label_b}.",
        False,
    )