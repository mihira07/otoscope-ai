"""Step 2 - objective image-quality checks (sharpness, exposure, usable field). Plain OpenCV, no model."""
import cv2, numpy as np
from .transforms import SIZE, center_crop_resize, circular_mask


def quality_metrics(bgr):
    img = center_crop_resize(bgr)
    m = circular_mask(SIZE)
    inner = cv2.erode(m.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return {"sharpness": float(lap[inner].var()), "brightness": float(v[m].mean()),
            "overexposed_pct": float((gray[m] > 245).mean() * 100), "dark_pct": float((v[m] < 25).mean() * 100),
            "field_coverage_pct": float((v[m] > 35).mean() * 100)}


def assess_quality(bgr, qref):
    """qref = dataset reference ranges stored with the model. Blocking issues make the image 'unusable'."""
    m = quality_metrics(bgr)
    issues, blocking, score = [], [], 100
    if m["sharpness"] < qref["sharpness_p1"] * 0.75:
        blocking.append("Image is too blurry. Hold the scope steady and refocus."); score -= 55
    elif m["sharpness"] < qref["sharpness_p5"]:
        issues.append("Image is slightly soft; fine detail may be lost."); score -= 15
    if m["brightness"] < max(35.0, qref["brightness_p1"] * 0.6):
        blocking.append("Image is too dark. Increase the otoscope light."); score -= 50
    elif m["brightness"] > qref["brightness_p99"] * 1.15 or m["overexposed_pct"] > 35:
        blocking.append("Image is overexposed. Reduce the light or glare."); score -= 45
    elif m["overexposed_pct"] > 12:
        issues.append("Bright glare covers part of the field."); score -= 10
    if m["field_coverage_pct"] < 25:
        blocking.append("Very little of the image is illuminated; the scope view is not in frame."); score -= 45
    elif m["field_coverage_pct"] < 50:
        issues.append("Only part of the field is illuminated."); score -= 12
    if min(bgr.shape[:2]) < 200:
        issues.append("Low resolution (under 200 px)."); score -= 10
    score = int(max(0, min(100, score)))
    return {"score": score, "status": "good" if score >= 75 else "fair" if score >= 50 else "poor", "usable": not blocking,
            "issues": blocking + issues, "metrics": {k: round(v, 1) for k, v in m.items()}}
