"""Geometric / numeric transforms that turn a cleaned image into MODEL INPUT.

These must match what the models were trained with (centre-crop -> square -> 224 px). Do not add contrast
enhancement or denoising here without retraining: it would shift the input distribution the models learned.
"""
import cv2, numpy as np

SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def circular_mask(n, radius=0.46):
    """Boolean mask of the circular otoscope field of view."""
    yy, xx = np.mgrid[:n, :n]
    c = (n - 1) / 2
    return ((yy - c) ** 2 + (xx - c) ** 2) <= (radius * n) ** 2


def center_crop_resize(bgr, size=SIZE):
    """Centre-crop to a square (the scope view is centred) and resize with area interpolation."""
    h, w = bgr.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(bgr[y0:y0 + s, x0:x0 + s], (size, size), interpolation=cv2.INTER_AREA)


def to_cnn_tensor(bgr):
    """224x224 BGR -> (1,3,224,224) float32 ImageNet-normalised array for the ONNX deep models."""
    x = cv2.cvtColor(center_crop_resize(bgr), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
