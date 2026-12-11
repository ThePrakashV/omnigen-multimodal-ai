import importlib.util
import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.core.exceptions import ServiceUnavailableError

logger = logging.getLogger("omnigen.nlp")

DEFAULT_MODEL = "en_core_web_sm"


@dataclass(frozen=True)
class Entity:
    """One named entity found in the text. start/end are character positions."""

    text: str
    label: str
    start: int
    end: int


@dataclass(frozen=True)
class Analysis:
    token_count: int
    sentences: list[str]
    entities: list[Entity]


class NlpEngine(ABC):
    """Common interface, so routes and tests do not depend on spaCy directly."""

    @abstractmethod
    def analyze(self, text: str) -> Analysis:
        """Blocking call (CPU work). Routes run it in a worker thread."""

    @abstractmethod
    def describe(self) -> dict:
        """Small status dict for GET /nlp/status. Must never load the model."""


class SpacyEngine(NlpEngine):
    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self._model_name = model_name
        self._nlp = None
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()

    def describe(self) -> dict:
        try:
            installed = importlib.util.find_spec(self._model_name) is not None
        except (ImportError, ValueError):
            installed = False
        return {
            "model": self._model_name,
            "installed": installed,
            "loaded": self._nlp is not None,
        }

    def _load(self):
        """Load the spaCy model on first use."""
        with self._load_lock:
            if self._nlp is None:
                try:
                    import spacy

                    logger.info("Loading spaCy model: %s", self._model_name)
                    self._nlp = spacy.load(self._model_name)
                except OSError as exc:
                    logger.error("spaCy model not installed: %s", self._model_name)
                    raise ServiceUnavailableError(
                        f"NLP model '{self._model_name}' is not installed. "
                        f"Run: python -m spacy download {self._model_name}"
                    ) from exc
                except Exception as exc:
                    logger.exception("spaCy model failed to load")
                    raise ServiceUnavailableError("NLP model could not be loaded") from exc
        return self._nlp

    def analyze(self, text: str) -> Analysis:
        nlp = self._load()
        # One analysis at a time keeps the CPU-only laptop calm
        with self._run_lock:
            try:
                doc = nlp(text)
            except Exception as exc:
                logger.exception("NLP analysis failed")
                raise ServiceUnavailableError("Text analysis failed") from exc

        sentences = [s.text.strip() for s in doc.sents if s.text.strip()]
        entities = [
            Entity(text=e.text, label=e.label_, start=e.start_char, end=e.end_char)
            for e in doc.ents
        ]
        token_count = sum(1 for token in doc if not token.is_space)
        return Analysis(token_count=token_count, sentences=sentences, entities=entities)


_engine: NlpEngine | None = None


def get_engine() -> NlpEngine:
    """FastAPI dependency. Creates the (still unloaded) engine once and reuses it."""
    global _engine
    if _engine is None:
        _engine = SpacyEngine()
    return _engine