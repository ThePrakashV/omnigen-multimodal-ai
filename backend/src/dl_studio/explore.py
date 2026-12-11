"""Transformer exploration (Phase 24E): the attention maps of a trained network.

attention_report() runs a few validation rows through a trained TinyTransformer and returns
the attention weights of every encoder block (averaged over the heads). Each map is a
(time x time) table: row i shows how much step i looks at every other step. Every row adds up
to 1, so a page can draw it as a heat map.
"""
import numpy as np
import torch

from src.core.exceptions import BadRequestError

MAX_SAMPLES = 4
DECIMALS = 4


def attention_report(outcome, samples: int = 2) -> dict:
    """Blocking (a few milliseconds): call it with asyncio.to_thread."""
    from src.dl_studio.models import TinyTransformer

    model = outcome.model
    if not isinstance(model, TinyTransformer):
        raise BadRequestError("Attention maps exist only for transformer networks")
    if isinstance(samples, bool) or not isinstance(samples, int) or not 1 <= samples <= MAX_SAMPLES:
        raise BadRequestError(f"'samples' must be a whole number from 1 to {MAX_SAMPLES}")

    data = outcome.dataset
    rows = data.x_val[:samples]
    targets = data.y_val[:samples]
    maps = model.attention_maps(rows)  # list of (batch, time, time), one per encoder block

    was_training = model.training
    model.eval()
    with torch.no_grad():
        outputs = model(rows)
    model.train(was_training)

    classification = data.task == "classification"
    described = []
    for index in range(rows.shape[0]):
        if classification:
            target = data.class_names[int(targets[index])]
            prediction = data.class_names[int(outputs[index].argmax())]
        else:
            target = round(float(targets[index][0]), DECIMALS)
            prediction = round(float(outputs[index][0]), DECIMALS)
        described.append(
            {
                "values": np.round(rows[index].numpy(), DECIMALS).tolist(),  # (time, features)
                "target": target,
                "prediction": prediction,
            }
        )

    return {
        "task": data.task,
        "heads": "averaged",
        "blocks": len(maps),
        "sequence_length": int(rows.shape[1]),
        "samples": described,
        # attention[block][sample] is a (time x time) table
        "attention": [
            [np.round(block[index].numpy(), DECIMALS).tolist() for index in range(rows.shape[0])]
            for block in maps
        ],
    }