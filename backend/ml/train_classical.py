"""Train the classifier that ships with the app (scikit-learn on OpenCV features).

    python ml/train_classical.py --data /path/to/folder_containing_Otoscopic_Data

Evaluation is GROUP-aware: copies of one source photo never straddle train/test.
Writes models/model_classical.joblib and models/metrics.json
"""
import argparse, json, os, sys, time, warnings
import cv2, joblib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CLASSES, list_dataset, compute_groups
from features import extract, quality_metrics
from calibration import GroupCal
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"))
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

paths, y = list_dataset(args.data)
t0 = time.time()
g = compute_groups(paths, y)
print(f"{len(paths)} images, {len(set(g))} source-photo groups ({time.time()-t0:.0f}s)")
X, Q = [], []
for p in paths:
    im = cv2.imread(p)
    X.append(extract(im)); Q.append(quality_metrics(im))
X = np.array(X)
print("features", X.shape, f"{time.time()-t0:.0f}s")

tr, te = next(GroupShuffleSplit(1, test_size=0.25, random_state=7).split(X, y, g))
assert not set(g[tr]) & set(g[te])

models = {
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)),
    "SVM-RBF": make_pipeline(StandardScaler(), SVC(C=5, gamma="scale", probability=True, random_state=0)),
    "RandomForest": RandomForestClassifier(400, n_jobs=1, random_state=0, class_weight="balanced"),
    "HistGB": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0),
}
cv = StratifiedGroupKFold(5, shuffle=True, random_state=1)
folds = list(cv.split(X[tr], y[tr], g[tr]))
res = {}
for n, m in models.items():
    a = [accuracy_score(y[tr][b], clone(m).fit(X[tr][t], y[tr][t]).predict(X[tr][b])) for t, b in folds]
    res[n] = float(np.mean(a)); print(f"{n:13s} group-CV accuracy {np.mean(a):.3f} +/- {np.std(a):.3f}")
best = max(res, key=res.get); print("selected:", best)

a, b = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=7)
leaky = accuracy_score(y[b], clone(models[best]).fit(X[a], y[a]).predict(X[b]))

gc = GroupCal(models[best], len(CLASSES)).fit_temperature(X[tr], y[tr], folds).fit_final(X[tr], y[tr])
P = gc.predict_proba(X[te]); pred = P.argmax(1); conf = P.max(1)
acc, f1 = accuracy_score(y[te], pred), f1_score(y[te], pred, average="macro")
cm = confusion_matrix(y[te], pred)
bins, ece = np.linspace(0, 1, 11), 0.0
for lo, hi in zip(bins[:-1], bins[1:]):
    s = (conf > lo) & (conf <= hi)
    if s.any(): ece += s.mean() * abs((pred[s] == y[te][s]).mean() - conf[s].mean())
print(f"HELD-OUT groups: acc {acc:.3f} macroF1 {f1:.3f} ECE {ece:.3f} | leaky random split {leaky:.3f}")
print(classification_report(y[te], pred, target_names=CLASSES, digits=3)); print(cm)

# Out-of-domain detector: mean distance to 8 nearest neighbours from OTHER source photos.
sc = StandardScaler().fit(X); Z = sc.transform(X).astype(np.float32)
nn = NearestNeighbors(n_neighbors=120).fit(Z); D, I = nn.kneighbors(Z)
dist = np.array([D[i][g[I[i]] != g[i]][:8].mean() for i in range(len(Z))])
ood_thr = float(np.percentile(dist, 99))
print(f"OOD threshold (p99 of unseen-scene distance): {ood_thr:.1f}")

# Quality reference ranges from the dataset (used to flag unusually blurry / dark / bright images).
qa = {k: np.array([q[k] for q in Q]) for k in Q[0]}
quality_ref = {"sharpness_p1": float(np.percentile(qa["sharpness"], 1)), "sharpness_p5": float(np.percentile(qa["sharpness"], 5)),
               "brightness_p1": float(np.percentile(qa["brightness"], 1)), "brightness_p99": float(np.percentile(qa["brightness"], 99))}

all_folds = list(cv.split(X, y, g))
final = GroupCal(models[best], len(CLASSES)).fit_temperature(X, y, all_folds).fit_final(X, y)
joblib.dump({"model": final, "scaler": sc, "nn_ref": Z, "classes": CLASSES, "ood_threshold": ood_thr, "quality_ref": quality_ref},
            os.path.join(args.out, "model_classical.joblib"), compress=3)
json.dump({"selected_model": best, "group_cv_accuracy": res, "heldout_accuracy": acc, "heldout_macro_f1": f1, "ece": ece,
           "leaky_random_split_accuracy": leaky, "temperature": gc.T, "confidence_threshold": 0.80, "confusion_matrix": cm.tolist(), "classes": CLASSES,
           "n_images": int(len(y)), "n_source_groups": int(len(set(g))), "n_train_groups": int(len(set(g[tr]))),
           "n_test_groups": int(len(set(g[te]))), "quality_ref": quality_ref, "ood_threshold": ood_thr},
          open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
print("saved to", args.out)
