from io import BytesIO
from PIL import Image, ImageOps


def prepare_image(image_bytes: bytes, max_dim: int = 1024) -> bytes:
    """Normalizes EXIF rotation, converts to RGB JPEG, and downscales oversized uploads."""
    try:
        with Image.open(BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.thumbnail((max_dim, max_dim))
            out = BytesIO()
            img.save(out, format="JPEG", quality=85)
            return out.getvalue()
    except Exception as exc:
        raise ValueError(f"Corrupt or unsupported image payload: {exc}") from exc
