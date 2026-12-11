"""Scene understanding from object detections (Phase 22A).

Pure functions: no model, no network, no file access. The input is the list of
detections that the Phase 8 detector already produces, so this module can be
tested without YOLO. Everything here is geometry on boxes, so it can say
"person is left of car", but it cannot see anything that YOLO did not detect.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from src.multimodal.errors import MultimodalInputError

MAX_OBJECTS = 50  # pairs grow with the square of this, so keep it small
MAX_IMAGE_SIDE = 20000
SMALL_AREA = 0.02  # below 2% of the image area -> "small"
LARGE_AREA = 0.15  # from 15% of the image area -> "large"
INSIDE_FRACTION = 0.90  # this much of box A must lie inside box B for "inside"
NEAR_FRACTION = 0.08  # boxes closer than 8% of the image diagonal are "near"
DIRECTION_MIN_OFFSET = 0.05  # centres must differ by 5% of the image to give a direction

PHRASES = {
    "left_of": "is left of",
    "right_of": "is right of",
    "above": "is above",
    "below": "is below",
    "inside": "is inside",
    "contains": "contains",
    "overlaps": "overlaps",
    "near": "is near",
}
_PRIORITY = {"inside": 0, "contains": 0, "overlaps": 1, "near": 2}  # others: 3

LIMITATIONS = [
    "Based only on YOLO detections: objects the detector misses are not in the scene.",
    "Positions are box geometry in a 2D image; depth (what is in front) is unknown.",
]

_GRID = (
    ("top-left", "top", "top-right"),
    ("left", "center", "right"),
    ("bottom-left", "bottom", "bottom-right"),
)


@dataclass(frozen=True)
class SceneObject:
    index: int
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2


@dataclass(frozen=True)
class Relation:
    subject: int  # SceneObject.index
    predicate: str
    object: int


@dataclass(frozen=True)
class Scene:
    width: int
    height: int
    objects: list[SceneObject]
    counts: dict[str, int]
    relations: list[Relation]
    names: dict[int, str]
    dropped: int = 0
    limitations: list[str] = field(default_factory=lambda: list(LIMITATIONS))


# --------------------------------------------------------------------- input
def _check_size(image_width: int, image_height: int) -> None:
    for value in (image_width, image_height):
        if isinstance(value, bool) or not isinstance(value, int):
            raise MultimodalInputError("Image width and height must be whole numbers.")
        if value <= 0 or value > MAX_IMAGE_SIDE:
            raise MultimodalInputError(
                f"Image width and height must be between 1 and {MAX_IMAGE_SIDE}."
            )


def _read_detection(det: Any, image_width: int, image_height: int) -> tuple:
    try:
        label = str(det.label).strip()
        confidence = float(det.confidence)
        x1, y1, x2, y2 = (float(det.x1), float(det.y1), float(det.x2), float(det.y2))
    except (AttributeError, TypeError, ValueError) as exc:
        raise MultimodalInputError(
            "Each detection needs label, confidence, x1, y1, x2 and y2."
        ) from exc
    if not label:
        raise MultimodalInputError("A detection has an empty label.")
    if not all(math.isfinite(v) for v in (confidence, x1, y1, x2, y2)):
        raise MultimodalInputError("Detection numbers must be finite.")
    x1, x2 = max(0.0, min(x1, image_width)), max(0.0, min(x2, image_width))
    y1, y2 = max(0.0, min(y1, image_height)), max(0.0, min(y2, image_height))
    if x2 <= x1 or y2 <= y1:
        raise MultimodalInputError(f"The box of '{label}' has no area inside the image.")
    return label, confidence, x1, y1, x2, y2


def build_objects(
    detections: Iterable[Any],
    image_width: int,
    image_height: int,
    min_confidence: float = 0.0,
) -> tuple[list[SceneObject], int]:
    """Validate detections. Returns (objects in input order, number dropped by the limit)."""
    _check_size(image_width, image_height)
    if not 0.0 <= min_confidence <= 1.0:
        raise MultimodalInputError("min_confidence must be between 0 and 1.")
    rows = [_read_detection(d, image_width, image_height) for d in detections]
    rows = [r for r in rows if r[1] >= min_confidence]
    dropped = 0
    if len(rows) > MAX_OBJECTS:
        dropped = len(rows) - MAX_OBJECTS
        keep = sorted(range(len(rows)), key=lambda i: -rows[i][1])[:MAX_OBJECTS]
        rows = [rows[i] for i in sorted(keep)]  # back to input order
    objects = [
        SceneObject(i, label, conf, x1, y1, x2, y2)
        for i, (label, conf, x1, y1, x2, y2) in enumerate(rows)
    ]
    return objects, dropped


# ------------------------------------------------------------------ geometry
def object_names(objects: list[SceneObject]) -> dict[int, str]:
    """'person' if there is one, 'person 1' and 'person 2' if there are two."""
    totals: dict[str, int] = {}
    for obj in objects:
        totals[obj.label] = totals.get(obj.label, 0) + 1
    seen: dict[str, int] = {}
    names: dict[int, str] = {}
    for obj in objects:
        seen[obj.label] = seen.get(obj.label, 0) + 1
        names[obj.index] = (
            obj.label if totals[obj.label] == 1 else f"{obj.label} {seen[obj.label]}"
        )
    return names


def region_of(obj: SceneObject, image_width: int, image_height: int) -> str:
    col = min(2, int(obj.cx / (image_width / 3)))
    row = min(2, int(obj.cy / (image_height / 3)))
    return _GRID[row][col]


def size_class(obj: SceneObject, image_width: int, image_height: int) -> str:
    fraction = obj.area / (image_width * image_height)
    if fraction < SMALL_AREA:
        return "small"
    if fraction >= LARGE_AREA:
        return "large"
    return "medium"


def _intersection(a: SceneObject, b: SceneObject) -> float:
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    return w * h if w > 0 and h > 0 else 0.0


def contact(a: SceneObject, b: SceneObject) -> str:
    """'inside' (a in b), 'contains' (b in a), 'overlaps' or 'separate'."""
    inter = _intersection(a, b)
    if inter <= 0:
        return "separate"
    if inter / a.area >= INSIDE_FRACTION:
        return "inside"
    if inter / b.area >= INSIDE_FRACTION:
        return "contains"
    return "overlaps"


def gap(a: SceneObject, b: SceneObject) -> float:
    """Distance between the two boxes in pixels (0 when they touch or overlap)."""
    dx = max(b.x1 - a.x2, a.x1 - b.x2, 0.0)
    dy = max(b.y1 - a.y2, a.y1 - b.y2, 0.0)
    return math.hypot(dx, dy)


def is_near(a: SceneObject, b: SceneObject, image_width: int, image_height: int) -> bool:
    return gap(a, b) <= NEAR_FRACTION * math.hypot(image_width, image_height)


def direction(
    a: SceneObject, b: SceneObject, image_width: int, image_height: int
) -> str | None:
    """Where is a compared with b: left_of, right_of, above, below (or None if too close)."""
    dx = (b.cx - a.cx) / image_width  # positive: b is to the right of a
    dy = (b.cy - a.cy) / image_height  # positive: b is lower than a
    if max(abs(dx), abs(dy)) < DIRECTION_MIN_OFFSET:
        return None
    if abs(dx) >= abs(dy):
        return "left_of" if dx > 0 else "right_of"
    return "above" if dy > 0 else "below"


def relations_between(
    a: SceneObject, b: SceneObject, image_width: int, image_height: int
) -> list[str]:
    """Predicates that hold from a to b."""
    kind = contact(a, b)
    if kind in ("inside", "contains", "overlaps"):
        found = [kind]
    else:
        found = []
    if kind in ("separate", "overlaps"):
        way = direction(a, b, image_width, image_height)
        if way:
            found.append(way)
    if kind == "separate" and is_near(a, b, image_width, image_height):
        found.append("near")
    return found


def holds(
    predicate: str, a: SceneObject, b: SceneObject, image_width: int, image_height: int
) -> bool:
    """Does 'a <predicate> b' hold? 'near' is also true for touching boxes."""
    if predicate == "near":
        return is_near(a, b, image_width, image_height)
    return predicate in relations_between(a, b, image_width, image_height)


def find_relations(
    objects: list[SceneObject], image_width: int, image_height: int
) -> list[Relation]:
    """One direction per pair (first object -> later object); the reverse is implied."""
    found: list[Relation] = []
    for i, a in enumerate(objects):
        for b in objects[i + 1 :]:
            for predicate in relations_between(a, b, image_width, image_height):
                found.append(Relation(a.index, predicate, b.index))
    return found


def describe_relation(relation: Relation, names: dict[int, str]) -> str:
    return f"{names[relation.subject]} {PHRASES[relation.predicate]} {names[relation.object]}"


# --------------------------------------------------------------------- scene
def build_scene(
    detections: Iterable[Any],
    image_width: int,
    image_height: int,
    min_confidence: float = 0.0,
) -> Scene:
    objects, dropped = build_objects(detections, image_width, image_height, min_confidence)
    totals: dict[str, int] = {}
    for obj in objects:
        totals[obj.label] = totals.get(obj.label, 0) + 1
    counts = dict(sorted(totals.items(), key=lambda item: (-item[1], item[0])))
    return Scene(
        width=image_width,
        height=image_height,
        objects=objects,
        counts=counts,
        relations=find_relations(objects, image_width, image_height),
        names=object_names(objects),
        dropped=dropped,
    )


def summarize(scene: Scene, max_relations: int = 3) -> str:
    """A short plain-English summary built only from the scene (no LLM)."""
    if not scene.objects:
        return (
            "No objects were detected. This only means the detector found none of "
            "its known classes, not that the scene is empty."
        )
    total = len(scene.objects)
    listing = ", ".join(f"{n} {label}" for label, n in scene.counts.items())
    parts = [f"{total} object{'s' if total != 1 else ''} detected: {listing}."]
    ranked = sorted(
        enumerate(scene.relations),
        key=lambda item: (_PRIORITY.get(item[1].predicate, 3), item[0]),
    )
    shown = [describe_relation(rel, scene.names) for _, rel in ranked[:max_relations]]
    if shown:
        parts.append("Notable: " + "; ".join(shown) + ".")
    largest = max(scene.objects, key=lambda o: o.area)
    parts.append(
        f"Largest: {scene.names[largest.index]} "
        f"({size_class(largest, scene.width, scene.height)}, "
        f"{region_of(largest, scene.width, scene.height)})."
    )
    if scene.dropped:
        parts.append(f"{scene.dropped} lower-confidence object(s) were left out (limit {MAX_OBJECTS}).")
    return " ".join(parts)


def to_dict(scene: Scene) -> dict:
    """JSON-friendly version for the API."""
    return {
        "width": scene.width,
        "height": scene.height,
        "object_count": len(scene.objects),
        "objects": [
            {
                "index": o.index,
                "name": scene.names[o.index],
                "label": o.label,
                "confidence": round(o.confidence, 3),
                "box": {
                    "x1": round(o.x1, 1),
                    "y1": round(o.y1, 1),
                    "x2": round(o.x2, 1),
                    "y2": round(o.y2, 1),
                },
                "region": region_of(o, scene.width, scene.height),
                "size": size_class(o, scene.width, scene.height),
            }
            for o in scene.objects
        ],
        "counts": dict(scene.counts),
        "relations": [
            {
                "subject": r.subject,
                "predicate": r.predicate,
                "object": r.object,
                "text": describe_relation(r, scene.names),
            }
            for r in scene.relations
        ],
        "summary": summarize(scene),
        "dropped": scene.dropped,
        "limitations": list(scene.limitations),
    }