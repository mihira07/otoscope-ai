"""Dataset helpers shared by the training scripts."""
import glob, os, re, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.cluster import AgglomerativeClustering
from features import dup_signature

CLASSES = ["Acute Otitis Media", "Cerumen Impaction", "Chronic Otitis Media", "Myringosclerosis", "Normal"]


def _num(p):
    m = re.findall(r"\((\d+)\)", os.path.basename(p))
    return int(m[-1]) if m else 0


def list_dataset(root):
    """Returns (paths, labels). Accepts the folder that contains the 5 class folders, or its parent."""
    if os.path.isdir(os.path.join(root, "Otoscopic_Data")):
        root = os.path.join(root, "Otoscopic_Data")
    paths, labels = [], []
    for i, c in enumerate(CLASSES):
        fs = []
        for ext in ("jpg", "jpeg", "png", "bmp"):
            fs += glob.glob(os.path.join(root, c, f"*.{ext}"))
        fs.sort(key=_num)
        if not fs:
            raise SystemExit(f"No images found in {os.path.join(root, c)}")
        paths += fs
        labels += [i] * len(fs)
    return paths, np.array(labels)


def compute_groups(paths, labels, threshold=0.12):
    """The dataset contains ~6 augmented copies (flip/rotate/colour shift) of every source photo.
    Copies are clustered by a rotation/flip-tolerant colour signature so a train/test split never
    puts copies of the same photo on both sides. Returns an int group id per image."""
    groups = np.zeros(len(paths), dtype=int)
    offset = 0
    for c in sorted(set(labels.tolist())):
        idx = np.where(labels == c)[0]
        sig = np.stack([dup_signature(cv2.imread(paths[i])) for i in idx])
        cl = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold, linkage="average").fit_predict(sig)
        groups[idx] = cl + offset
        offset += cl.max() + 1
    return groups
