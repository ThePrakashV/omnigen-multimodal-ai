"""Model settings of the Deep Learning Studio (Phase 24A). No torch is imported here.

A request describes a network with a small dictionary. This module checks that dictionary
strictly (allowlists, ranges, types) and turns it into a frozen ModelSpec. Nothing from the
request is ever executed. Bad values give a BadRequestError (HTTP 400).

The torch code that builds the real network is in models.py.
"""
import math
from dataclasses import dataclass

from src.core.exceptions import BadRequestError

ARCHS = ("ann", "cnn", "rnn", "lstm", "transformer")
TASKS = ("classification", "regression")
ACTIVATIONS = ("relu", "tanh", "gelu")
HEADS = (1, 2, 4, 8)

# Hard upper limits: this is a CPU-only laptop, so every network stays small.
MAX_HIDDEN_LAYERS = 4
MAX_WIDTH = 256
MAX_CONV_LAYERS = 3
MAX_CHANNELS = 64
MAX_RECURRENT_HIDDEN = 128
MAX_RECURRENT_LAYERS = 2
MAX_D_MODEL = 128
MAX_ENCODER_LAYERS = 2
MAX_FF_DIM = 256
MAX_DROPOUT = 0.5

_COMMON_KEYS = {"arch", "task", "dropout"}
_ARCH_KEYS = {
    "ann": {"hidden_sizes", "activation"},
    "cnn": {"channels"},
    "rnn": {"hidden_size", "num_layers"},
    "lstm": {"hidden_size", "num_layers"},
    "transformer": {"d_model", "n_heads", "num_layers", "ff_dim"},
}


def _int(data: dict, key: str, default: int, low: int, high: int) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise BadRequestError(f"'{key}' must be a whole number")
    if not low <= value <= high:
        raise BadRequestError(f"'{key}' must be between {low} and {high}")
    return value


def _int_list(
    data: dict, key: str, default: tuple[int, ...], max_items: int, low: int, high: int
) -> tuple[int, ...]:
    value = data.get(key, list(default))
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= max_items:
        raise BadRequestError(f"'{key}' must be a list of 1 to {max_items} whole numbers")
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or not low <= item <= high:
            raise BadRequestError(f"Every value in '{key}' must be a whole number from {low} to {high}")
    return tuple(value)


def _dropout(data: dict) -> float:
    value = data.get("dropout", 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise BadRequestError("'dropout' must be a number")
    if not 0.0 <= value <= MAX_DROPOUT:
        raise BadRequestError(f"'dropout' must be between 0 and {MAX_DROPOUT}")
    return float(value)


@dataclass(frozen=True)
class ModelSpec:
    arch: str
    task: str = "classification"
    dropout: float = 0.0
    # ann
    hidden_sizes: tuple[int, ...] = (32, 16)
    activation: str = "relu"
    # cnn
    channels: tuple[int, ...] = (8, 16)
    # rnn and lstm
    hidden_size: int = 32
    # rnn, lstm and transformer
    num_layers: int = 1
    # transformer
    d_model: int = 32
    n_heads: int = 2
    ff_dim: int = 64

    @classmethod
    def from_dict(cls, data: object) -> "ModelSpec":
        """Strict parsing of a request body: unknown keys and wrong types are refused."""
        if not isinstance(data, dict):
            raise BadRequestError("The model settings must be an object")
        arch = data.get("arch")
        if arch not in ARCHS:
            raise BadRequestError(f"Unknown architecture. Choose one of: {', '.join(ARCHS)}")
        unknown = sorted(str(key) for key in set(data) - _COMMON_KEYS - _ARCH_KEYS[arch])
        if unknown:
            raise BadRequestError(f"Unknown setting(s) for {arch}: {', '.join(unknown)}")
        task = data.get("task", "classification")
        if task not in TASKS:
            raise BadRequestError(f"'task' must be one of: {', '.join(TASKS)}")

        values: dict = {"arch": arch, "task": task, "dropout": _dropout(data)}
        if arch == "ann":
            values["hidden_sizes"] = _int_list(
                data, "hidden_sizes", (32, 16), MAX_HIDDEN_LAYERS, 1, MAX_WIDTH
            )
            activation = data.get("activation", "relu")
            if activation not in ACTIVATIONS:
                raise BadRequestError(f"'activation' must be one of: {', '.join(ACTIVATIONS)}")
            values["activation"] = activation
        elif arch == "cnn":
            values["channels"] = _int_list(
                data, "channels", (8, 16), MAX_CONV_LAYERS, 1, MAX_CHANNELS
            )
        elif arch in ("rnn", "lstm"):
            values["hidden_size"] = _int(data, "hidden_size", 32, 1, MAX_RECURRENT_HIDDEN)
            values["num_layers"] = _int(data, "num_layers", 1, 1, MAX_RECURRENT_LAYERS)
        else:  # transformer
            n_heads = _int(data, "n_heads", 2, 1, max(HEADS))
            if n_heads not in HEADS:
                raise BadRequestError(f"'n_heads' must be one of: {', '.join(map(str, HEADS))}")
            d_model = _int(data, "d_model", 32, 8, MAX_D_MODEL)
            if d_model % n_heads != 0:
                raise BadRequestError("'d_model' must be divisible by 'n_heads'")
            values["n_heads"] = n_heads
            values["d_model"] = d_model
            values["num_layers"] = _int(data, "num_layers", 1, 1, MAX_ENCODER_LAYERS)
            values["ff_dim"] = _int(data, "ff_dim", 64, 8, MAX_FF_DIM)
        return cls(**values)

    def to_dict(self) -> dict:
        """Only the settings that matter for this architecture (used for logging)."""
        result: dict = {"arch": self.arch, "task": self.task, "dropout": self.dropout}
        for key in sorted(_ARCH_KEYS[self.arch]):
            value = getattr(self, key)
            result[key] = list(value) if isinstance(value, tuple) else value
        return result