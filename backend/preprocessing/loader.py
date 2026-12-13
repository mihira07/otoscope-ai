"""Step 1 - read the upload safely: format check, PDF image extraction, EXIF orientation, RGB, size cap."""
import io
import cv2, numpy as np
from PIL import Image, ImageOps
from pypdf import PdfReader

Image.MAX_IMAGE_PIXELS = 60_000_000          # guards against decompression bombs
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
MAX_SIDE = 1600                              # larger images are downscaled to keep analysis fast
MIN_SIDE = 64


def _finish(im, source):
    """PIL image -> (BGR array, info). Fixes orientation, converts to RGB, caps the size."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    original = im.size
    if min(original) < MIN_SIDE:
        raise ValueError(f"Image is too small (minimum {MIN_SIDE} px).")
    resized = False
    if max(original) > MAX_SIDE:
        s = MAX_SIDE / max(original)
        im = im.resize((int(original[0] * s), int(original[1] * s)), Image.LANCZOS); resized = True
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR), {"original_size": list(original), "resized": resized, "source": source}


def _decode_image(data):
    try:
        im = Image.open(io.BytesIO(data))
        if im.format not in ALLOWED_FORMATS:
            raise ValueError(f"Unsupported image format ({im.format}). Use JPG, PNG, WEBP, BMP or PDF.")
    except ValueError:
        raise
    except Exception:
        raise ValueError("The file could not be read as an image.")
    return _finish(im, "image")


def _pdf_images(data, filename):
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported.")
        out = []
        for pno, page in enumerate(reader.pages[:25], 1):
            for k, img in enumerate(page.images, 1):
                try:
                    bgr, info = _finish(img.image, "pdf")
                except Exception:
                    continue
                if min(bgr.shape[:2]) >= 128:
                    info["pdf_page"] = pno
                    out.append((f"{filename} (page {pno}, image {k})", bgr, info))
                if len(out) >= 12:
                    return out
        if not out:
            raise ValueError("No extractable images were found in this PDF.")
        return out
    except ValueError:
        raise
    except Exception:
        raise ValueError("The PDF could not be read.")


def decode_upload(data, filename):
    """Returns [(name, BGR ndarray, info), ...]. A PDF can yield several images."""
    if data[:5] == b"%PDF-":
        return _pdf_images(data, filename)
    bgr, info = _decode_image(data)
    return [(filename, bgr, info)]


def jpeg_bytes(bgr, quality=90, max_side=1024):
    """Re-encode as JPEG (this also strips EXIF/GPS metadata from anything we store)."""
    h, w = bgr.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()
