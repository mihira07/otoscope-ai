"""Orchestrates preprocessing and records every step so the UI and the PDF can show what was done to the image."""
from .quality import assess_quality
from .transforms import SIZE, center_crop_resize


def preprocess(bgr, qref, info=None, model_kind="features", n_features=None):
    """Returns {'model_view': 224x224 BGR (exactly what the model receives), 'quality': {...}, 'steps': [...]}."""
    info = info or {}
    h, w = bgr.shape[:2]
    ow, oh = info.get("original_size", (w, h))
    steps = []
    if info.get("source") == "pdf":
        steps.append(f"Extracted embedded image from PDF page {info.get('pdf_page', '?')}")
    steps.append(f"Decoded and validated image ({ow} x {oh} px), fixed orientation, converted to RGB")
    if info.get("resized"):
        steps.append(f"Downscaled to {w} x {h} px (maximum side 1600 px)")
    q = assess_quality(bgr, qref)
    steps.append(f"Quality check: sharpness, exposure and illuminated field measured (score {q['score']}/100)")
    view = center_crop_resize(bgr)
    steps.append(f"Centre-cropped to a square and resized to {SIZE} x {SIZE} px (model input)")
    steps.append("Normalised with ImageNet mean/std for the deep model" if model_kind == "cnn"
                 else f"Extracted {n_features or ''} colour and texture features from the circular scope field".replace("  ", " "))
    steps.append("Re-encoded as JPEG, which removes EXIF/GPS metadata from stored copies")
    return {"model_view": view, "quality": q, "steps": steps}
