"""AI Otoscope - Flask backend. Run:  python app.py   (then open http://localhost:8000)"""
import os, re, sys, time, uuid
from flask import Flask, Response, jsonify, request, send_from_directory

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import knowledge as K, pipeline as P, report as R, store as S

FRONTEND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend")
app = Flask(__name__, static_folder=FRONTEND, static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024
EARS = {"Right", "Left", "Unspecified"}
MAX_FILES = 12


@app.after_request
def headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp

def err(msg, code=400): return jsonify({"error": msg}), code

@app.errorhandler(413)
def too_big(_): return err("Upload is too large (limit 60 MB).", 413)

@app.errorhandler(Exception)
def boom(e):
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException): return err(e.description, e.code)
    app.logger.exception("unhandled")
    return err("Unexpected server error.", 500)


def clean_patient(d):
    d = d or {}
    t = lambda k, n=80: re.sub(r"[\x00-\x1f]", " ", str(d.get(k, "") or "")).strip()[:n]
    age = t("age", 3)
    if age and not (age.isdigit() and 0 <= int(age) <= 130): age = ""
    g = t("gender", 20)
    return {"id": t("id", 40), "name": t("name"), "age": age, "gender": g if g in ("Male", "Female", "Other", "") else ""}

def urls(r, base):
    r = dict(r); r["image_url"] = f"{base}?kind=original"
    r["annotated_url"] = f"{base}?kind=annotated" if r.get("has_annotation") else None
    r["preprocessed_url"] = f"{base}?kind=preprocessed"
    return r

def summary_text(results):
    out = []
    for ear in ("Right", "Left", "Unspecified"):
        rs = [r for r in results if r["ear"] == ear]
        if rs: out.append(f"{ear}: {P.ear_primary(rs)['prediction']['display']}")
    return " | ".join(out)


# ------------------------------------------------------------------ pages
@app.route("/")
def index(): return send_from_directory(FRONTEND, "index.html")

@app.route("/api/model-info")
def model_info():
    e = P.get_engine(); m = e.metrics
    return jsonify({"model_info": e.model_info(), "model": m.get("selected_model"), "classes": e.classes, "n_images": m.get("n_images"), "n_source_groups": m.get("n_source_groups"),
                    "group_cv_accuracy": m.get("group_cv_accuracy", {}).get(m.get("selected_model")), "heldout_accuracy": m.get("heldout_accuracy"),
                    "leaky_split_accuracy": m.get("leaky_random_split_accuracy"), "ece": m.get("ece"), "confidence_threshold": 0.80,
                    "scope": list(K.MODEL_SCOPE.values()), "not_assessed": K.NOT_ASSESSED, "limitations": K.LIMITATIONS,
                    "multimodal_enabled": bool(os.environ.get("ANTHROPIC_API_KEY")), "disclaimer": K.DISCLAIMER})


# ------------------------------------------------------------------ analysis
@app.route("/api/analyze", methods=["POST"])
def analyze():
    S.purge()
    files = request.files.getlist("files")
    if not files: return err("No image was uploaded.")
    if len(files) > MAX_FILES: return err(f"Please upload at most {MAX_FILES} files at once.")
    ears = request.form.getlist("ears")
    default_ear = request.form.get("ear", "Unspecified")
    use_vlm = request.form.get("multimodal") == "1"
    results, errors = [], []
    for i, f in enumerate(files):
        ear = ears[i] if i < len(ears) else default_ear
        ear = ear if ear in EARS else "Unspecified"
        try:
            imgs = P.decode_upload(f.read(), os.path.basename(f.filename or "image"))
        except ValueError as e:
            errors.append({"filename": f.filename, "error": str(e)}); continue
        for name, bgr, info in imgs:
            res, ann, pre = P.analyze(bgr, name, ear, use_vlm, info)
            res["has_annotation"] = ann is not None
            S.put(res, P.jpeg_bytes(bgr), P.jpeg_bytes(ann, 88, 512) if ann is not None else None, pre)
            results.append(urls(res, f"/api/analysis/{res['id']}/image"))
    if not results: return err(errors[0]["error"] if errors else "No analysable image found.")
    return jsonify({"results": results, "errors": errors, "comparison": P.compare_ears(results)})

@app.route("/api/analysis/<aid>/image")
def analysis_image(aid):
    got = S.get(aid)
    if not got: return err("Analysis expired or not found.", 404)
    kind = request.args.get("kind")
    data = (got[2] if kind == "annotated" and got[2] else (S.get_pre(aid) if kind == "preprocessed" else None)) or got[1]
    return Response(data, mimetype="image/jpeg")

@app.route("/api/analysis/<aid>", methods=["DELETE"])
def analysis_delete(aid): S.delete(aid); return jsonify({"ok": True})

def _load(ids):
    results, images = [], {}
    for i in ids[:MAX_FILES]:
        got = S.get(i)
        if not got: return None, None, i
        results.append(got[0]); images[i] = (got[1], got[2])
    return results, images, None

@app.route("/api/report", methods=["POST"])
def make_report():
    body = request.get_json(silent=True) or {}
    ids = body.get("analysis_ids") or []
    if not ids: return err("No analyses selected.")
    results, images, missing = _load(ids)
    if results is None: return err("One of the analyses has expired. Please analyse the image again.", 410)
    pdf = R.build_report(results, images, clean_patient(body.get("patient")), "AO-" + uuid.uuid4().hex[:8].upper())
    return Response(pdf, mimetype="application/pdf", headers={"Content-Disposition": 'inline; filename="ear-screening-report.pdf"'})


# ------------------------------------------------------------------ history (explicit consent only)
@app.route("/api/history", methods=["GET", "POST"])
def history():
    if request.method == "GET": return jsonify(S.list_exams())
    body = request.get_json(silent=True) or {}
    if body.get("consent") is not True: return err("Saving to history needs explicit consent to store the image and patient details.")
    results, _, _m = _load(body.get("analysis_ids") or [])
    if not results: return err("Nothing to save (analysis missing or expired).", 410)
    eid = S.save_exam(clean_patient(body.get("patient")), results, summary_text(results))
    return jsonify({"id": eid})

@app.route("/api/history/<int:eid>", methods=["GET", "DELETE"])
def history_item(eid):
    if request.method == "DELETE": S.delete_exam(eid); return jsonify({"ok": True})
    e = S.get_exam(eid)
    if not e: return err("Not found.", 404)
    for r in e["results"]: r["image_url"] = f"/api/history/{eid}/image/{r['id']}?kind=original"; r["annotated_url"] = f"/api/history/{eid}/image/{r['id']}?kind=annotated" if r.get("has_annotation") else None; r["preprocessed_url"] = f"/api/history/{eid}/image/{r['id']}?kind=preprocessed"
    e["comparison"] = P.compare_ears(e["results"])
    return jsonify(e)

@app.route("/api/history/<int:eid>/image/<aid>")
def history_image(eid, aid):
    if not S.ID_RE.match(aid): return err("Bad id.", 400)
    d = S.get_image(eid, aid, request.args.get("kind", "original"))
    return Response(d, mimetype="image/jpeg") if d else err("Not found.", 404)

@app.route("/api/history/<int:eid>/report")
def history_report(eid):
    e = S.get_exam(eid)
    if not e: return err("Not found.", 404)
    images = {r["id"]: (S.get_image(eid, r["id"], "original"), S.get_image(eid, r["id"], "annotated")) for r in e["results"]}
    pt = {"id": e["patient_id"], "name": e["patient_name"], "age": e["age"], "gender": e["gender"]}
    pdf = R.build_report(e["results"], images, pt, f"AO-H{eid:05d}")
    return Response(pdf, mimetype="application/pdf", headers={"Content-Disposition": f'inline; filename="ear-screening-report-{eid}.pdf"'})

@app.route("/api/history/<int:eid>/compare-previous")
def compare_previous(eid):
    cur, prev = S.get_exam(eid), S.previous_exam(eid)
    if not cur: return err("Not found.", 404)
    if not prev: return jsonify({"previous": None, "message": "No earlier examination with the same Patient ID was found."})
    rows = []
    for ear in ("Right", "Left"):
        a = [r for r in cur["results"] if r["ear"] == ear]; b = [r for r in prev["results"] if r["ear"] == ear]
        if not a or not b: continue
        a, b = P.ear_primary(a), P.ear_primary(b)
        pa, pb = a["prediction"], b["prediction"]
        same = pa["label"] == pb["label"] and pa["status"] == pb["status"]
        rows.append({"ear": ear, "previous": pb["display"], "current": pa["display"], "previous_confidence": pb.get("confidence"), "current_confidence": pa.get("confidence"),
                     "change": "No change in category" if same else "Category changed - clinical review advised"})
    return jsonify({"previous": {"id": prev["id"], "created": prev["created"]}, "current": {"id": cur["id"], "created": cur["created"]}, "rows": rows})


if __name__ == "__main__":
    P.get_engine()
    port = int(os.environ.get("PORT", 8000))
    print(f"AI Otoscope running on http://localhost:{port}")
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port, debug=False, threaded=True)
