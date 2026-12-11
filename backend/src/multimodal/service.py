"""Glue between the detector output and the scene engines (Phase 22B).

Pure functions: they take detections (and a transcript), not images or audio, so
they can be tested without a model. Raise MultimodalInputError for bad input; the
route turns it into HTTP 400.
"""
from typing import Any, Iterable

from src.multimodal import crossmodal, qa
from src.multimodal import scene as sc


def analyze(detections: Iterable[Any], width: int, height: int) -> dict:
    """Detections -> scene dict (objects, counts, relations, summary)."""
    return sc.to_dict(sc.build_scene(detections, width, height))


def ask(detections: Iterable[Any], width: int, height: int, question: str) -> dict:
    """Detections + question -> rule-based answer with the scene summary."""
    scene = sc.build_scene(detections, width, height)
    return {
        "answer": qa.answer_question(question, scene),
        "summary": sc.summarize(scene),
        "object_count": len(scene.objects),
    }


def ask_by_voice(detections: Iterable[Any], width: int, height: int, transcript: str) -> dict:
    """Detections + spoken question (as text) -> rule-based answer."""
    question = crossmodal.clean_spoken_question(transcript)
    result = ask(detections, width, height, question)
    result["question"] = question
    return result


def check_description(detections: Iterable[Any], width: int, height: int, transcript: str) -> dict:
    """Detections + spoken description (as text) -> what matches and what does not."""
    text = crossmodal.require_speech(transcript)
    scene = sc.build_scene(detections, width, height)
    mentions = crossmodal.extract_mentions(text)
    return {
        "mentions": mentions,
        "comparison": crossmodal.compare_mentions(mentions, scene),
        "scene": sc.to_dict(scene),
    }