import io
import logging

import cv2
import numpy as np
from PIL import Image

from src.core.exceptions import BadRequestError, ServiceUnavailableError

logger = logging.getLogger("omnigen.vision")


def sniff_format(data: bytes) -> str | None:
    """Identify the image type from the first bytes (the file name can lie)."""
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data.startswith(b"BM"):
        return "bmp"
    return None


def decode_image(data: bytes, max_pixels: int) -> np.ndarray:
    """Turn uploaded bytes into an OpenCV image (BGR, uint8).

    Checks the signature and the pixel count BEFORE decoding, so a tiny file that
    expands into a gigantic image cannot eat all the RAM.
    """
    if not data:
        raise BadRequestError("The image file is empty")
    if sniff_format(data) is None:
        raise BadRequestError("Unsupported image. Use JPEG, PNG, WebP or BMP.")

    try:
        # Pillow reads only the header here, it does not decode the pixels
        with Image.open(io.BytesIO(data)) as header:
            width, height = header.size
    except Exception as exc:
        raise BadRequestError("The file is not a valid image") from exc

    if width * height > max_pixels:
        raise BadRequestError(
            f"Image is too large ({width}x{height}). Limit is {max_pixels:,} pixels."
        )

    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise BadRequestError("The image could not be decoded")
    return image


def encode_image(image: np.ndarray, extension: str = ".png") -> bytes:
    """Turn an OpenCV image back into file bytes (.png or .jpg)."""
    if extension == ".jpg":
        ok, buffer = cv2.imencode(extension, image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    else:
        ok, buffer = cv2.imencode(extension, image)
    if not ok:
        logger.error("Image encoding failed for %s", extension)
        raise ServiceUnavailableError("The result image could not be created")
    return buffer.tobytes()