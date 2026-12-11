from src.images.base import ImageParams


def build_workflow(
    params: ImageParams, checkpoint: str, sampler: str, scheduler: str
) -> dict:
    """Build the ComfyUI API-format graph for text-to-image.

    Each key is a node id. A value like ["4", 1] means: output number 1 of node "4".
    4 = load model, 6/7 = positive/negative prompt, 5 = empty canvas, 3 = sampler,
    8 = decode to pixels, 9 = save PNG.
    """
    return {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": params.seed,
                "steps": params.steps,
                "cfg": params.cfg,
                "sampler_name": sampler,
                "scheduler": scheduler,
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": checkpoint},
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": params.width, "height": params.height, "batch_size": 1},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": params.prompt, "clip": ["4", 1]},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": params.negative_prompt, "clip": ["4", 1]},
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "omnigen", "images": ["8", 0]},
        },
    }