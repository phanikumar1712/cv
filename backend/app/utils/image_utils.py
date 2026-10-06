"""Image validation + preprocessing helpers shared by the classification endpoint."""

import io

from fastapi import HTTPException, status
from PIL import Image, UnidentifiedImageError

# Content types we accept for /api/classify-injury.
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

# Anything above this is treated as a denial-of-service risk, not an image.
MAX_PIXELS = 40_000_000  # ~200 MP guard before PIL decode


def validate_image(file_bytes: bytes, content_type: str | None, max_bytes: int) -> Image.Image:
    """
    Validate an uploaded file and return an open RGB PIL image.

    Raises HTTPException with a safe, client-facing message for every failure
    mode (never leaks internal stack traces to the API caller).
    """
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty."
        )
    if len(file_bytes) > max_bytes:
        limit_mb = max_bytes // (1024 * 1024)
        raise HTTPException(
            status_code=413,  # HTTP_413_CONTENT_TOO_LARGE
            detail=f"File too large. Maximum allowed size is {limit_mb} MB.",
        )
    if content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported file type. Please upload a JPEG, PNG, WEBP or BMP image.",
        )

    try:
        img = Image.open(io.BytesIO(file_bytes))
        # Second guard: refuse absurdly large images before decoding them.
        if hasattr(img, "width") and img.width * img.height > MAX_PIXELS:
            raise HTTPException(
                status_code=413,
                detail="Image dimensions are too large.",
            )
        # Decodes lazily; also catches truncated files here.
        img.load()
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupt image file.",
        )

    return img.convert("RGB")  # normalize grayscale / RGBA / palette images
