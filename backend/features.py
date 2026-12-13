"""Shared feature extraction used by training AND the web backend (must stay identical)."""
import cv2, numpy as np

from preprocessing.transforms import SIZE, circular_mask, center_crop_resize as preprocess   # noqa: E402  (shared with the app)
from preprocessing.quality import quality_metrics                                                  # noqa: E402,F401


def extract(bgr):
    """Hand-crafted descriptor: colour (HSV/Lab stats + hist), texture (LBP-like, gradient), shape of bright/dark/red regions."""
    img = preprocess(bgr)
    m = circular_mask(SIZE)
    mu8 = m.astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = []
    # colour histogram in HSV (masked)
    h = cv2.calcHist([hsv], [0, 1, 2], mu8, [12, 6, 6], [0, 180, 0, 256, 0, 256]).flatten()
    f.append(h / (h.sum() + 1e-9))
    # per-channel stats in Lab and HSV
    for arr in (lab, hsv):
        for c in range(3):
            v = arr[..., c][m].astype(np.float32) / 255.0
            f.append(np.array([v.mean(), v.std(), *np.percentile(v, [5, 25, 50, 75, 95])]))
    # texture: gradient magnitude histogram + Laplacian variance + local binary pattern
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0); gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx ** 2 + gy ** 2)[m]
    f.append(np.histogram(mag, bins=12, range=(0, 400))[0] / m.sum())
    f.append(np.array([cv2.Laplacian(gray, cv2.CV_32F).var() / 1e4, mag.mean() / 100]))
    g = gray.astype(np.int16)
    c0 = g[1:-1, 1:-1]
    lbp = np.zeros_like(c0, dtype=np.uint8)
    for k, (dy, dx) in enumerate([(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]):
        lbp |= ((g[1+dy:g.shape[0]-1+dy, 1+dx:g.shape[1]-1+dx] >= c0).astype(np.uint8) << k)
    lh = np.histogram(lbp[m[1:-1, 1:-1]], bins=32, range=(0, 256))[0].astype(np.float32)
    f.append(lh / lh.sum())
    # region fractions (wax-yellow, red/inflamed, white/opaque, dark lumen, bright specular)
    H, S, V = [hsv[..., i].astype(np.float32) for i in range(3)]
    fr = lambda cond: float(cond[m].mean())
    f.append(np.array([
        fr((H > 12) & (H < 35) & (S > 90) & (V > 90)),
        fr(((H < 8) | (H > 170)) & (S > 110) & (V > 60)),
        fr((S < 40) & (V > 170)),
        fr(V < 50),
        fr(V > 240),
    ]))
    # coarse spatial layout (4x4 grid mean Lab) – rotation-sensitive but informative
    grid = cv2.resize(lab, (4, 4), interpolation=cv2.INTER_AREA).astype(np.float32).flatten() / 255.0
    f.append(grid)
    return np.concatenate([np.asarray(a, dtype=np.float32).ravel() for a in f])

def dup_signature(bgr):
    """Rotation/flip-tolerant signature to group augmented copies of one source photo."""
    img = preprocess(bgr, 64)
    m = circular_mask(64).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], m, [18, 8], [0, 180, 0, 256]).flatten()
    h /= h.sum() + 1e-9
    return np.sqrt(h)  # Hellinger

