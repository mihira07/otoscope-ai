
"""Image loading, quality checks, classification, out-of-domain detection,
explanation and optional multimodal notes."""

import json
import os
import time
import uuid
import urllib.request
import urllib.error

import cv2
import joblib
import numpy as np
from sklearn.neighbors import NearestNeighbors

import knowledge as K
from features import extract
from preprocessing import (
    SIZE,
    circular_mask,
    center_crop_resize as preprocess,
    decode_upload,
    jpeg_bytes,
    preprocess as run_preprocessing,
    to_cnn_tensor,
)

CONF_MIN = 0.80
HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------
# Model
# ------------------------------------------------------------------

class Engine:

    def __init__(self, models_dir=os.path.join(HERE, "models")):

        path = os.path.join(models_dir, "model_classical.joblib")

        if not os.path.exists(path):
            raise RuntimeError(
                "models/model_classical.joblib not found. "
                "Run: python ml/train_classical.py --data <dataset folder>"
            )

        try:
            b = joblib.load(path)
        except Exception as e:
            raise RuntimeError(
                f"Could not load the model ({e}). "
                "Retrain it on this machine."
            )

        self.model = b["model"]
        self.scaler = b["scaler"]
        self.classes = b["classes"]

        self.ood_thr = b["ood_threshold"]
        self.qref = b["quality_ref"]

        self.nn = NearestNeighbors(n_neighbors=8).fit(b["nn_ref"])
        self.n_features = int(b["nn_ref"].shape[1])

        # Load CNN ONNX model
        self.onnx = None

        op = os.path.join(models_dir, "model_cnn.onnx")

        if os.path.exists(op):
            try:
                import onnxruntime as ort

                self.onnx = ort.InferenceSession(
                    op,
                    providers=["CPUExecutionProvider"]
                )

                print("CNN ONNX model loaded successfully.")

            except Exception as e:
                print(f"Could not load CNN ONNX model: {e}")
                self.onnx = None

        # Load CNN metrics
        self.deep_metrics = {}

        dp = os.path.join(models_dir, "metrics_deep.json")

        if self.onnx is not None and os.path.exists(dp):

            with open(dp, "r", encoding="utf-8") as f:
                raw_metrics = json.load(f)

            if isinstance(raw_metrics, list):
                self.deep_metrics = next(
                    (
                        item for item in raw_metrics
                        if item.get("model") == "cnn"
                    ),
                    {}
                )

            elif isinstance(raw_metrics, dict):
                self.deep_metrics = raw_metrics

            cnn_classes = self.deep_metrics.get("classes")

            if cnn_classes:
                self.classes = cnn_classes

        # Load classical model metrics
        mp = os.path.join(models_dir, "metrics.json")

        self.metrics = {}

        if os.path.exists(mp):
            with open(mp, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)

    # --------------------------------------------------------------
    # Model information
    # --------------------------------------------------------------

    def model_info(self):

        """Describe the model and its held-out test performance."""

        if self.onnx is not None:

            d = self.deep_metrics
            cm = d.get("confusion_matrix")

            return {
                "name": d.get(
                    "selected_display",
                    "Deep model (ONNX)"
                ),

                "features": (
                    "Raw image pixels (224 x 224, ImageNet-normalised)"
                ),

                "classes": d.get("classes", self.classes),

                "trained_on": (
                    f"{d.get('n_images', '?')} images "
                    f"({d.get('n_source_groups', '?')} distinct source photos)"
                ),

                "group_cv_accuracy": None,

                "heldout_accuracy": d.get("heldout_accuracy"),

                "heldout_macro_f1": d.get("heldout_macro_f1"),

                "confusion_matrix": cm,

                "test_images": (
                    int(sum(map(sum, cm))) if cm else None
                ),

                "score_note": (
                    "Model score is the network's softmax output on a "
                    "single research dataset. It is not a validated probability."
                )
            }

        m = self.metrics

        names = {
            "RandomForest": "Random Forest (400 decision trees)",
            "LogReg": "Logistic Regression",
            "SVM-RBF": "Support Vector Machine (RBF kernel)",
            "HistGB": "Gradient Boosting"
        }

        cm = m.get("confusion_matrix")

        name = names.get(
            m.get("selected_model"),
            "Classifier"
        )

        feats = (
            f"OpenCV colour and texture features "
            f"({self.n_features} values)"
        )

        return {
            "name": name,
            "features": feats,
            "classes": m.get("classes", self.classes),

            "trained_on": (
                f"{m.get('n_images', '?')} images "
                f"({m.get('n_source_groups', '?')} distinct source photos)"
            ),

            "group_cv_accuracy": (
                m.get("group_cv_accuracy") or {}
            ).get(m.get("selected_model")),

            "heldout_accuracy": m.get("heldout_accuracy"),

            "heldout_macro_f1": m.get("heldout_macro_f1"),

            "confusion_matrix": cm,

            "test_images": (
                int(sum(map(sum, cm))) if cm else None
            ),

            "score_note": (
                "Model score is the classifier's vote share on a "
                "single research dataset. It is not a validated probability."
            )
        }

    # --------------------------------------------------------------
    # CNN prediction
    # --------------------------------------------------------------

    def _cnn_proba(self, bgr):

        z = self.onnx.run(
            None,
            {
                self.onnx.get_inputs()[0].name:
                to_cnn_tensor(bgr)
            }
        )[0][0]

        e = np.exp(z - z.max())

        return e / e.sum()

    # --------------------------------------------------------------
    # Prediction
    # --------------------------------------------------------------

    def predict(self, feat, bgr=None):

        if self.onnx is not None and bgr is not None:
            p = self._cnn_proba(bgr)

        else:
            p = self.model.predict_proba(feat[None])[0]

        dist = float(
            self.nn.kneighbors(
                self.scaler.transform(feat[None]).astype(np.float32)
            )[0].mean()
        )

        return p, dist


# ------------------------------------------------------------------
# Engine instance
# ------------------------------------------------------------------

_engine = None


def get_engine():

    global _engine

    if _engine is None:
        _engine = Engine()

    return _engine


# ------------------------------------------------------------------
# Evidence and annotation
# ------------------------------------------------------------------

def colour_regions(bgr):

    """Measure simple colour regions in the visible field."""

    img = preprocess(bgr)

    m = circular_mask(SIZE)

    H, S, V = [
        c.astype(np.float32)
        for c in cv2.split(
            cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        )
    ]

    pct = lambda cond: float(cond[m].mean() * 100)

    return {
        "wax_yellow": pct(
            (H > 12) & (H < 35) & (S > 90) & (V > 90)
        ),

        "red": pct(
            ((H < 8) | (H > 170)) & (S > 110) & (V > 60)
        ),

        "white": pct(
            (S < 40) & (V > 170)
        ),

        "dark": pct(V < 50)
    }


def evidence_for(label, reg, has_boxes):

    ev = []

    if label == "Cerumen Impaction" and reg["wax_yellow"] >= 8:
        ev.append(
            f"Yellow-brown, wax-coloured material covers about "
            f"{reg['wax_yellow']:.0f}% of the visible field."
        )

    if label in ("Acute Otitis Media", "Chronic Otitis Media") and reg["red"] >= 8:
        ev.append(
            f"Red / inflamed-coloured tissue covers about "
            f"{reg['red']:.0f}% of the visible field."
        )

    if label in ("Chronic Otitis Media", "Myringosclerosis") and reg["white"] >= 3:
        ev.append(
            f"Bright white or opaque areas cover about "
            f"{reg['white']:.0f}% of the visible field."
        )

    if label == "Normal" and reg["red"] < 8 and reg["wax_yellow"] < 8:
        ev.append(
            "No dominant red, wax-coloured or chalky-white region was measured."
        )

    if has_boxes:
        ev.append(
            "Outlined regions R1-R3 mark areas whose colour matches "
            "this finding (colour segmentation, not a model attention map)."
        )

    ev.append(
        "Colour-region figures are simple OpenCV measurements "
        "and are supporting observations, not diagnoses."
    )

    return ev


def annotate_regions(bgr, label):

    """Outline large colour-matched image regions."""

    img = preprocess(bgr)

    H, S, V = [
        c.astype(np.float32)
        for c in cv2.split(
            cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        )
    ]

    circle = circular_mask(SIZE)

    inner = (
        circle
        & cv2.erode(
            circle.astype(np.uint8),
            np.ones((21, 21), np.uint8)
        ).astype(bool)
    )

    wax = (H > 12) & (H < 35) & (S > 90) & (V > 90)

    red = (
        ((H < 8) | (H > 170))
        & (S > 110)
        & (V > 60)
    )

    white = (
        (S < 40)
        & (V > 170)
        & (V < 252)
    )

    mask = {
        "Cerumen Impaction": wax,
        "Acute Otitis Media": red,
        "Chronic Otitis Media": red | white,
        "Myringosclerosis": white
    }.get(label)

    if mask is None:
        return None, []

    mask = (mask & inner).astype(np.uint8) * 255

    k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    mask = cv2.morphologyEx(
        cv2.morphologyEx(mask, cv2.MORPH_OPEN, k),
        cv2.MORPH_CLOSE,
        k
    )

    cnts, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    min_area = 0.015 * circular_mask(SIZE).sum()

    cnts = sorted(
        [
            c for c in cnts
            if cv2.contourArea(c) >= min_area
        ],
        key=cv2.contourArea,
        reverse=True
    )[:3]

    if not cnts:
        return None, []

    n = 512
    scale = n / SIZE

    out = cv2.resize(
        img,
        (n, n),
        interpolation=cv2.INTER_AREA
    )

    fill = out.copy()
    boxes = []

    for i, c in enumerate(cnts, 1):

        hull = (
            cv2.convexHull(c).astype(np.float32) * scale
        ).astype(np.int32)

        cv2.fillPoly(
            fill,
            [hull],
            (40, 170, 255)
        )

    out = cv2.addWeighted(
        fill,
        0.25,
        out,
        0.75,
        0
    )

    for i, c in enumerate(cnts, 1):

        hull = (
            cv2.convexHull(c).astype(np.float32) * scale
        ).astype(np.int32)

        cv2.polylines(
            out,
            [hull],
            True,
            (255, 255, 255),
            4,
            cv2.LINE_AA
        )

        cv2.polylines(
            out,
            [hull],
            True,
            (30, 120, 235),
            2,
            cv2.LINE_AA
        )

        x, y, w, h = cv2.boundingRect(hull)

        cv2.rectangle(
            out,
            (x, max(0, y - 24)),
            (x + 36, max(24, y)),
            (30, 120, 235),
            -1
        )

        cv2.putText(
            out,
            f"R{i}",
            (x + 4, max(18, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        boxes.append({
            "id": f"R{i}",
            "box": [
                round(v / n, 3)
                for v in (x, y, x + w, y + h)
            ],
            "area_pct": round(
                100 * cv2.contourArea(c)
                / circular_mask(SIZE).sum(),
                1
            )
        })

    return out, boxes


# ------------------------------------------------------------------
# Main analysis pipeline
# ------------------------------------------------------------------

def analyze(bgr, name, ear, use_vlm=False, info=None):

    """Return result dictionary, annotated image and model-input JPEG."""

    eng = get_engine()

    pre = run_preprocessing(
        bgr,
        eng.qref,
        info,
        "cnn" if eng.onnx is not None else "features",
        eng.n_features
    )

    quality = pre["quality"]

    pre_jpeg = jpeg_bytes(
        pre["model_view"],
        92,
        512
    )

    res = {
        "id": uuid.uuid4().hex[:16],
        "filename": name,
        "ear": ear,
        "quality": quality,
        "model": eng.model_info(),

        "preprocessing": {
            "steps": pre["steps"],
            "model_input_size": [SIZE, SIZE]
        },

        "created": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    annotated = None

    pred = {
        "status": None,
        "label": None,
        "display": None,
        "confidence": None,
        "probs": {},
        "alternatives": []
    }

    domain = {
        "in_distribution": True,
        "distance": None,
        "threshold": round(eng.ood_thr, 1)
    }

    res.update({
        "prediction": pred,
        "domain": domain,
        "eardrum_visibility": "undetermined",
        "findings": [],
        "boxes": [],
        "anatomical_region": None,
        "severity": "Not assessed (cannot be supported from a single image)",
        "recommendations": None,
        "interpretation": None,
        "not_assessed": K.NOT_ASSESSED,
        "limitations": K.LIMITATIONS
    })

    if not quality["usable"]:

        pred["status"] = "poor_quality"

        pred["display"] = "Image quality too low for analysis"

        res["findings"] = (
            quality["issues"]
            + ["Please retake the image and analyse again."]
        )

        return res, annotated, pre_jpeg

    feat = extract(bgr)

    probs, dist = eng.predict(feat, bgr)

    domain["distance"] = round(dist, 1)

    pred["probs"] = {
        c: round(float(p), 4)
        for c, p in zip(eng.classes, probs)
    }

    order = np.argsort(-probs)

    if dist > eng.ood_thr:

        domain["in_distribution"] = False

        pred["status"] = "out_of_domain"

        pred["display"] = (
            "Image does not resemble otoscope images "
            "this model was trained on"
        )

        res["findings"] = [
            "The image looks unlike the otoscope photographs "
            "used to build the model, so a classification "
            "would be unreliable and is withheld.",

            "Use a clear, centred, well-lit otoscope view "
            "of the eardrum or ear canal."
        ]

        return res, annotated, pre_jpeg

    top = int(order[0])

    label = eng.classes[top]

    conf = float(probs[top])

    conf = min(conf, 0.99)

    pred["confidence"] = round(conf, 3)

    pred["alternatives"] = [
        {
            "label": eng.classes[int(i)],
            "probability": round(
                float(min(probs[i], 0.99)),
                3
            )
        }
        for i in order[1:3]
        if probs[i] >= 0.05
    ]

    reg = colour_regions(bgr)

    if conf < CONF_MIN:

        pred["status"] = "inconclusive"

        pred["label"] = None

        pred["display"] = (
            "Inconclusive - the model is not confident "
            "enough to name a finding"
        )

        pred["leading"] = label

        res["findings"] = [
            f"Strongest signal was {label} at "
            f"{conf * 100:.0f}%, below the "
            f"{int(CONF_MIN * 100)}% reporting threshold.",

            "Retake the image with the eardrum centred, "
            "in focus and evenly lit, or arrange clinical examination."
        ]

        res["recommendations"] = {
            "steps": [
                "Retake the image or arrange a clinical ear examination."
            ],
            "ent": (
                "Clinical examination is advised if symptoms are present."
            ),
            "ent_level": "soon",
            "urgent": ""
        }

        return res, annotated, pre_jpeg

    kb = K.KB[label]

    pred["label"] = label

    pred["status"] = (
        "no_obvious_abnormality"
        if label == "Normal"
        else "finding"
    )

    pred["display"] = (
        "No obvious abnormality detected in this image."
        if label == "Normal"
        else kb["display"]
    )

    res["anatomical_region"] = kb["region"]

    res["eardrum_visibility"] = (
        "likely_obstructed"
        if label == "Cerumen Impaction"
        else "likely_visible"
    )

    boxes = []

    if label != "Normal":
        annotated, boxes = annotate_regions(bgr, label)

    res["boxes"] = boxes

    res["findings"] = evidence_for(
        label,
        reg,
        bool(boxes)
    )

    res["interpretation"] = {
        "clinical": kb["clinical"],
        "plain": kb["plain"],
        "causes": kb["causes"]
    }

    res["recommendations"] = {
        "steps": kb["steps"],
        "ent": kb["ent"],
        "ent_level": kb["ent_level"],
        "urgent": kb["urgent"]
    }

    if label == "Normal":

        res["findings"].append(
            "This does not rule out ear disease; "
            "conditions outside the model's scope are not assessed."
        )

    if use_vlm:

        res["vlm"] = vlm_notes(
            jpeg_bytes(bgr, 85, 1024)
        )

    return res, annotated, pre_jpeg


# ------------------------------------------------------------------
# Optional multimodal model
# ------------------------------------------------------------------

VLM_PROMPT = (
    "You are assisting with an educational otoscope screening tool. "
    "Describe ONLY what is visibly present in this otoscope image: "
    "image quality, whether the tympanic membrane is visible, "
    "colour and translucency of the membrane, visible landmarks, "
    "canal skin appearance, wax, discharge, perforation-like defects, "
    "growths. Do not give a definitive diagnosis; if you mention "
    "possible conditions say they are possibilities needing clinical "
    "confirmation. If the image is not an otoscope view, say so. "
    "Reply in at most 120 words of plain prose."
)


def vlm_notes(jpeg):

    """Optional preliminary visual observations from Anthropic API."""

    key = os.environ.get("ANTHROPIC_API_KEY")

    if not key:

        return {
            "enabled": False,
            "text": None,
            "note": (
                "Set ANTHROPIC_API_KEY to enable multimodal observations."
            )
        }

    import base64

    body = {
        "model": os.environ.get(
            "ANTHROPIC_MODEL",
            "claude-sonnet-5-5"
        ),

        "max_tokens": 400,

        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": base64.b64encode(jpeg).decode()
                        }
                    },

                    {
                        "type": "text",
                        "text": VLM_PROMPT
                    }
                ]
            }
        ]
    }

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(body).encode(),

        headers={
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01"
        }
    )

    try:

        with urllib.request.urlopen(req, timeout=45) as r:
            data = json.load(r)

        result_text = "".join(
            b.get("text", "")
            for b in data.get("content", [])
            if b.get("type") == "text"
        ).strip()

        return {
            "enabled": True,
            "text": result_text,
            "note": (
                "Preliminary visual observations from a general-purpose "
                "multimodal model. Not validated for diagnosis."
            )
        }

    except Exception as e:

        return {
            "enabled": True,
            "text": None,
            "note": (
                f"Multimodal observation failed: {type(e).__name__}"
            )
        }


# ------------------------------------------------------------------
# Ear-level summaries and comparison
# ------------------------------------------------------------------

def ear_primary(results):

    """Best image for an ear: usable finding with highest confidence,
    otherwise the image with the best quality."""

    usable = [
        r for r in results
        if r["prediction"]["status"] in (
            "finding",
            "no_obvious_abnormality"
        )
    ]

    if usable:

        return max(
            usable,
            key=lambda r: (
                r["prediction"]["confidence"] or 0
            )
        )

    return max(
        results,
        key=lambda r: r["quality"]["score"]
    )


def compare_ears(results):

    by = {
        "Right": [],
        "Left": []
    }

    for r in results:

        if r["ear"] in by:
            by[r["ear"]].append(r)

    if not by["Right"] or not by["Left"]:
        return None

    rp = ear_primary(by["Right"])
    lp = ear_primary(by["Left"])

    def row(r):

        return {
            "finding": r["prediction"]["display"],
            "label": r["prediction"]["label"],
            "status": r["prediction"]["status"],
            "confidence": r["prediction"]["confidence"],
            "quality": r["quality"]["score"],
            "eardrum": r["eardrum_visibility"]
        }

    R = row(rp)
    L = row(lp)

    def ok(x):

        return x["status"] in (
            "finding",
            "no_obvious_abnormality"
        )

    if ok(R) and ok(L):

        note = (
            "Both ears show the same category of finding."
            if R["label"] == L["label"]
            else (
                "Findings differ between the two ears; "
                "clinical correlation is advised."
            )
        )

    else:

        note = (
            "At least one ear could not be classified reliably, "
            "so no comparison is made."
        )

    return {
        "right": R,
        "left": L,
        "note": note
    }
