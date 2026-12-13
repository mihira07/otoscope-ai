"""Image loading, quality checks, classification, out-of-domain detection, explanation and (optional) multimodal notes."""
import json, os, time, uuid, urllib.request, urllib.error
import cv2, joblib, numpy as np
from sklearn.neighbors import NearestNeighbors

import knowledge as K
from features import extract
from preprocessing import (SIZE, circular_mask, center_crop_resize as preprocess, decode_upload, jpeg_bytes,  # noqa: F401
                           preprocess as run_preprocessing, to_cnn_tensor)

CONF_MIN = 0.80            # below this the app withholds a named result as inconclusive
HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------ model
class Engine:
    def __init__(self, models_dir=os.path.join(HERE, "models")):
        path = os.path.join(models_dir, "model_classical.joblib")
        if not os.path.exists(path):
            raise RuntimeError("models/model_classical.joblib not found. Run: python ml/train_classical.py --data <dataset folder>")
        try:
            b = joblib.load(path)
        except Exception as e:
            raise RuntimeError(f"Could not load the model ({e}). Retrain it on this machine: python ml/train_classical.py --data <dataset folder>")
        self.model, self.scaler, self.classes = b["model"], b["scaler"], b["classes"]
        self.ood_thr, self.qref = b["ood_threshold"], b["quality_ref"]
        self.nn = NearestNeighbors(n_neighbors=8).fit(b["nn_ref"])
        self.n_features = int(b["nn_ref"].shape[1])
        self.onnx = None
        op = os.path.join(models_dir, "model_cnn.onnx")
        if os.path.exists(op):   # optional deep model exported by ml/train_deep.py (class order = ml/common.CLASSES)
            import onnxruntime as ort
            self.onnx = ort.InferenceSession(op, providers=["CPUExecutionProvider"])
        dp = os.path.join(models_dir, "metrics_deep.json")
        self.deep_metrics = json.load(open(dp)) if (self.onnx is not None and os.path.exists(dp)) else {}
        mp = os.path.join(models_dir, "metrics.json")
        self.metrics = json.load(open(mp)) if os.path.exists(mp) else {}

    def model_info(self):
        """Describes the model that produced the prediction + its measured performance on held-out test images."""
        if self.onnx is not None:     # deep model exported by ml/train_deep.py
            d = self.deep_metrics; cm = d.get("confusion_matrix")
            return {"name": d.get("selected_display", "Deep model (ONNX)"), "features": "Raw image pixels (224 x 224, ImageNet-normalised)",
                    "classes": d.get("classes", self.classes),
                    "trained_on": f"{d.get('n_images', '?')} images ({d.get('n_source_groups', '?')} distinct source photos)",
                    "group_cv_accuracy": None, "heldout_accuracy": d.get("heldout_accuracy"), "heldout_macro_f1": d.get("heldout_macro_f1"),
                    "confusion_matrix": cm, "test_images": int(sum(map(sum, cm))) if cm else None,
                    "score_note": "Model score is the network's softmax output on a single research dataset. It is not a validated probability."}
        m = self.metrics
        names = {"RandomForest": "Random Forest (400 decision trees)", "LogReg": "Logistic Regression",
                 "SVM-RBF": "Support Vector Machine (RBF kernel)", "HistGB": "Gradient Boosting"}
        cm = m.get("confusion_matrix")
        name, feats = names.get(m.get("selected_model"), "Classifier"), f"OpenCV colour and texture features ({self.n_features} values)"
        return {"name": name, "features": feats, "classes": m.get("classes", self.classes),
                "trained_on": f"{m.get('n_images', '?')} images ({m.get('n_source_groups', '?')} distinct source photos)",
                "group_cv_accuracy": (m.get("group_cv_accuracy") or {}).get(m.get("selected_model")),
                "heldout_accuracy": m.get("heldout_accuracy"), "heldout_macro_f1": m.get("heldout_macro_f1"),
                "confusion_matrix": cm, "test_images": int(sum(map(sum, cm))) if cm else None,
                "score_note": "Model score is the classifier's vote share on a single research dataset. It is not a validated probability."}

    def _cnn_proba(self, bgr):
        z = self.onnx.run(None, {self.onnx.get_inputs()[0].name: to_cnn_tensor(bgr)})[0][0]
        e = np.exp(z - z.max()); return e / e.sum()

    def predict(self, feat, bgr=None):
        p = self._cnn_proba(bgr) if (self.onnx is not None and bgr is not None) else self.model.predict_proba(feat[None])[0]
        dist = float(self.nn.kneighbors(self.scaler.transform(feat[None]).astype(np.float32))[0].mean())
        return p, dist


_engine = None
def get_engine():
    global _engine
    if _engine is None:
        _engine = Engine()
    return _engine


# ------------------------------------------------------------------ evidence + annotation
def colour_regions(bgr):
    """Measured share of the visible field occupied by simple colour classes (OpenCV)."""
    img = preprocess(bgr); m = circular_mask(SIZE)
    H, S, V = [c.astype(np.float32) for c in cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))]
    pct = lambda cond: float(cond[m].mean() * 100)
    return {"wax_yellow": pct((H > 12) & (H < 35) & (S > 90) & (V > 90)),
            "red": pct(((H < 8) | (H > 170)) & (S > 110) & (V > 60)),
            "white": pct((S < 40) & (V > 170)),
            "dark": pct(V < 50)}


def evidence_for(label, reg, has_boxes):
    ev = []
    if label == "Cerumen Impaction" and reg["wax_yellow"] >= 8:
        ev.append(f"Yellow-brown, wax-coloured material covers about {reg['wax_yellow']:.0f}% of the visible field.")
    if label in ("Acute Otitis Media", "Chronic Otitis Media") and reg["red"] >= 8:
        ev.append(f"Red / inflamed-coloured tissue covers about {reg['red']:.0f}% of the visible field.")
    if label in ("Chronic Otitis Media", "Myringosclerosis") and reg["white"] >= 3:
        ev.append(f"Bright white or opaque areas cover about {reg['white']:.0f}% of the visible field.")
    if label == "Normal" and reg["red"] < 8 and reg["wax_yellow"] < 8:
        ev.append("No dominant red, wax-coloured or chalky-white region was measured.")
    if has_boxes:
        ev.append("Outlined regions R1-R3 mark areas whose colour matches this finding (colour segmentation, not a model attention map).")
    ev.append("Colour-region figures are simple OpenCV measurements and are supporting observations, not diagnoses.")
    return ev


def annotate_regions(bgr, label):
    """Outline the largest image regions whose COLOUR matches the finding (wax-yellow / red / white), via OpenCV segmentation.
    This is measurable visual evidence, not a model-attention map. Returns (image, boxes) or (None, [])."""
    img = preprocess(bgr)
    H, S, V = [c.astype(np.float32) for c in cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))]
    inner = circular_mask(SIZE) & cv2.erode(circular_mask(SIZE).astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
    wax = (H > 12) & (H < 35) & (S > 90) & (V > 90)
    red = ((H < 8) | (H > 170)) & (S > 110) & (V > 60)
    white = (S < 40) & (V > 170) & (V < 252)
    mask = {"Cerumen Impaction": wax, "Acute Otitis Media": red, "Chronic Otitis Media": red | white, "Myringosclerosis": white}.get(label)
    if mask is None:
        return None, []
    mask = (mask & inner).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 0.015 * circular_mask(SIZE).sum()
    cnts = sorted([c for c in cnts if cv2.contourArea(c) >= min_area], key=cv2.contourArea, reverse=True)[:3]
    if not cnts:
        return None, []
    n = 512; s = n / SIZE
    out = cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA)
    fill = out.copy()
    boxes = []
    for i, c in enumerate(cnts, 1):
        hull = (cv2.convexHull(c).astype(np.float32) * s).astype(np.int32)
        cv2.fillPoly(fill, [hull], (40, 170, 255))
    out = cv2.addWeighted(fill, 0.25, out, 0.75, 0)
    for i, c in enumerate(cnts, 1):
        hull = (cv2.convexHull(c).astype(np.float32) * s).astype(np.int32)
        cv2.polylines(out, [hull], True, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.polylines(out, [hull], True, (30, 120, 235), 2, cv2.LINE_AA)
        x, y, w, h = cv2.boundingRect(hull)
        cv2.rectangle(out, (x, max(0, y - 24)), (x + 36, max(24, y)), (30, 120, 235), -1)
        cv2.putText(out, f"R{i}", (x + 4, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        boxes.append({"id": f"R{i}", "box": [round(v / n, 3) for v in (x, y, x + w, y + h)], "area_pct": round(100 * cv2.contourArea(c) / circular_mask(SIZE).sum(), 1)})
    return out, boxes


# ------------------------------------------------------------------ orchestration
def analyze(bgr, name, ear, use_vlm=False, info=None):
    """Returns (result dict, annotated image or None, preprocessed model-input JPEG bytes)."""
    eng = get_engine()
    pre = run_preprocessing(bgr, eng.qref, info, "cnn" if eng.onnx is not None else "features", eng.n_features)
    quality = pre["quality"]
    pre_jpeg = jpeg_bytes(pre["model_view"], 92, 512)
    res = {"id": uuid.uuid4().hex[:16], "filename": name, "ear": ear, "quality": quality,
           "model": eng.model_info(),
           "preprocessing": {"steps": pre["steps"], "model_input_size": [SIZE, SIZE]},
           "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    annotated = None
    pred = {"status": None, "label": None, "display": None, "confidence": None, "probs": {}, "alternatives": []}
    domain = {"in_distribution": True, "distance": None, "threshold": round(eng.ood_thr, 1)}
    res.update({"prediction": pred, "domain": domain, "eardrum_visibility": "undetermined", "findings": [], "boxes": [],
                "anatomical_region": None, "severity": "Not assessed (cannot be supported from a single image)",
                "recommendations": None, "interpretation": None, "not_assessed": K.NOT_ASSESSED, "limitations": K.LIMITATIONS})
    if not quality["usable"]:
        pred["status"] = "poor_quality"
        pred["display"] = "Image quality too low for analysis"
        res["findings"] = quality["issues"] + ["Please retake the image and analyse again."]
        return res, annotated, pre_jpeg

    feat = extract(bgr)
    probs, dist = eng.predict(feat, bgr)
    domain["distance"] = round(dist, 1)
    pred["probs"] = {c: round(float(p), 4) for c, p in zip(eng.classes, probs)}
    order = np.argsort(-probs)
    if dist > eng.ood_thr:
        domain["in_distribution"] = False
        pred["status"] = "out_of_domain"
        pred["display"] = "Image does not resemble otoscope images this model was trained on"
        res["findings"] = ["The image looks unlike the otoscope photographs used to build the model, so a classification would be unreliable and is withheld.",
                           "Use a clear, centred, well-lit otoscope view of the eardrum or ear canal."]
        return res, annotated, pre_jpeg

    top = int(order[0]); label = eng.classes[top]; conf = float(probs[top])
    conf = min(conf, 0.99)
    pred["confidence"] = round(conf, 3)
    pred["alternatives"] = [{"label": eng.classes[int(i)], "probability": round(float(min(probs[i], 0.99)), 3)} for i in order[1:3] if probs[i] >= 0.05]
    reg = colour_regions(bgr)
    if conf < CONF_MIN:
        pred["status"] = "inconclusive"
        pred["label"] = None
        pred["display"] = "Inconclusive - the model is not confident enough to name a finding"
        pred["leading"] = label
        res["findings"] = [f"Strongest signal was {label} at {conf*100:.0f}%, below the {int(CONF_MIN*100)}% reporting threshold.",
                           "Retake the image with the eardrum centred, in focus and evenly lit, or arrange clinical examination."]
        res["recommendations"] = {"steps": ["Retake the image or arrange a clinical ear examination."], "ent": "Clinical examination is advised if symptoms are present.", "ent_level": "soon", "urgent": ""}
        return res, annotated, pre_jpeg

    kb = K.KB[label]
    pred["label"] = label
    pred["status"] = "no_obvious_abnormality" if label == "Normal" else "finding"
    pred["display"] = ("No obvious abnormality detected in this image." if label == "Normal" else kb["display"])
    res["anatomical_region"] = kb["region"]
    res["eardrum_visibility"] = "likely_obstructed" if label == "Cerumen Impaction" else "likely_visible"
    boxes = []
    if label != "Normal":
        annotated, boxes = annotate_regions(bgr, label)
    res["boxes"] = boxes
    res["findings"] = evidence_for(label, reg, bool(boxes))
    res["interpretation"] = {"clinical": kb["clinical"], "plain": kb["plain"], "causes": kb["causes"]}
    res["recommendations"] = {"steps": kb["steps"], "ent": kb["ent"], "ent_level": kb["ent_level"], "urgent": kb["urgent"]}
    if label == "Normal":
        res["findings"].append("This does not rule out ear disease; conditions outside the model's scope are not assessed.")
    if use_vlm:
        res["vlm"] = vlm_notes(jpeg_bytes(bgr, 85, 1024))
    return res, annotated, pre_jpeg


# ------------------------------------------------------------------ optional multimodal model
VLM_PROMPT = ("You are assisting with an educational otoscope screening tool. Describe ONLY what is visibly present in this "
              "otoscope image: image quality, whether the tympanic membrane is visible, colour and translucency of the membrane, "
              "visible landmarks, canal skin appearance, wax, discharge, perforation-like defects, growths. Do not give a "
              "definitive diagnosis; if you mention possible conditions say they are possibilities needing clinical confirmation. "
              "If the image is not an otoscope view, say so. Reply in at most 120 words of plain prose.")

def vlm_notes(jpeg):
    """Optional: preliminary visual observations from a general-purpose multimodal model (Anthropic API).
    Enabled only when ANTHROPIC_API_KEY is set. Output is NOT validated for diagnosis."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return {"enabled": False, "text": None, "note": "Set ANTHROPIC_API_KEY to enable multimodal observations."}
    import base64
    body = {"model": os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"), "max_tokens": 400,
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(jpeg).decode()}},
                {"type": "text", "text": VLM_PROMPT}]}]}
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            data = json.load(r)
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()
        return {"enabled": True, "text": text, "note": "Preliminary visual observations from a general-purpose multimodal model. Not validated for diagnosis."}
    except Exception as e:
        return {"enabled": True, "text": None, "note": f"Multimodal observation failed: {type(e).__name__}"}


# ------------------------------------------------------------------ ear-level summaries & comparison
def ear_primary(results):
    """Best image for an ear: usable, finding with highest confidence, else best quality."""
    usable = [r for r in results if r["prediction"]["status"] in ("finding", "no_obvious_abnormality")]
    if usable:
        return max(usable, key=lambda r: (r["prediction"]["confidence"] or 0))
    return max(results, key=lambda r: r["quality"]["score"])


def compare_ears(results):
    by = {"Right": [], "Left": []}
    for r in results:
        if r["ear"] in by: by[r["ear"]].append(r)
    if not by["Right"] or not by["Left"]:
        return None
    rp, lp = ear_primary(by["Right"]), ear_primary(by["Left"])
    row = lambda r: {"finding": r["prediction"]["display"], "label": r["prediction"]["label"], "status": r["prediction"]["status"],
                     "confidence": r["prediction"]["confidence"], "quality": r["quality"]["score"], "eardrum": r["eardrum_visibility"]}
    R, L = row(rp), row(lp)
    ok = lambda x: x["status"] in ("finding", "no_obvious_abnormality")
    if ok(R) and ok(L):
        note = ("Both ears show the same category of finding." if R["label"] == L["label"]
                else "Findings differ between the two ears; clinical correlation is advised.")
    else:
        note = "At least one ear could not be classified reliably, so no comparison is made."
    return {"right": R, "left": L, "note": note}
