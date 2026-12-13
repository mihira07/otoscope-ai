"""Hospital-style PDF report (ReportLab)."""
import io, os, time
from xml.sax.saxutils import escape
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (HRFlowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

import knowledge as K
import pipeline as P

TEAL, INK, MUTED, LINE = colors.HexColor("#0E6B6B"), colors.HexColor("#16222A"), colors.HexColor("#5B6770"), colors.HexColor("#D5DAD6")
AMBER, GREEN, ROSE, PAPER = colors.HexColor("#C77F0A"), colors.HexColor("#2E7D4F"), colors.HexColor("#B5465B"), colors.HexColor("#F3F5F2")

FONT, FONT_B = "Helvetica", "Helvetica-Bold"
for reg, bold in [("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]:
    if os.path.exists(reg) and os.path.exists(bold):
        pdfmetrics.registerFont(TTFont("DV", reg)); pdfmetrics.registerFont(TTFont("DV-B", bold))
        pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV", boldItalic="DV-B")
        FONT, FONT_B = "DV", "DV-B"

def S(name, **kw):
    base = dict(fontName=FONT, fontSize=9, leading=13, textColor=INK, alignment=TA_LEFT)
    base.update(kw); return ParagraphStyle(name, **base)

ST = {"body": S("body"), "small": S("small", fontSize=7.5, leading=10.5, textColor=MUTED),
      "h1": S("h1", fontName=FONT_B, fontSize=12, leading=16, textColor=TEAL, spaceBefore=10, spaceAfter=3),
      "h2": S("h2", fontName=FONT_B, fontSize=9.5, leading=13, spaceBefore=6, spaceAfter=1),
      "title": S("title", fontName=FONT_B, fontSize=17, leading=21, spaceAfter=2),
      "lab": S("lab", fontName=FONT_B, fontSize=8.5, textColor=MUTED), "cap": S("cap", fontSize=7.5, leading=10, textColor=MUTED, alignment=1),
      "bul": S("bul", leftIndent=10, bulletIndent=0, spaceAfter=1)}

def p(t, st="body"): return Paragraph(escape(str(t)).replace("\n", "<br/>"), ST[st])
def bullets(items): return [Paragraph(escape(i), ST["bul"], bulletText="\u2022") for i in items]
def esc(t): return escape(str(t if t is not None else "-"))

VIS = {"likely_visible": "Likely visible (inferred from the model's finding)", "likely_obstructed": "Likely obstructed by earwax (inferred from the model's finding)",
       "undetermined": "Cannot be determined from this image"}
ENT = {"soon": "ENT / clinical evaluation recommended", "routine": "Routine clinical review", "none": "No referral indicated by this image alone"}

def _img(data, maxw, maxh):
    w, h = PILImage.open(io.BytesIO(data)).size
    s = min(maxw / w, maxh / h)
    return Image(io.BytesIO(data), width=w * s, height=h * s)

def _kv(rows, w1=45 * mm, w2=125 * mm):
    t = Table([[Paragraph(esc(a), ST["lab"]), b if not isinstance(b, str) else Paragraph(b, ST["body"])] for a, b in rows], colWidths=[w1, w2])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, LINE), ("BACKGROUND", (0, 0), (0, -1), PAPER), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t

def _box(flow, color, bg=PAPER):
    t = Table([[flow]], colWidths=[170 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LINEBEFORE", (0, 0), (0, -1), 3, color),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t

def H(title):
    """Section heading with a rule; keepWithNext prevents orphaned headings at page bottoms."""
    t = Table([[Paragraph(title, ST["h1"])]], colWidths=[170 * mm])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.6, LINE), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    t.keepWithNext = True
    return t

def _status_color(st): return {"finding": AMBER, "no_obvious_abnormality": GREEN}.get(st, ROSE)

def _decorate(report_id, stamp):
    def f(c, doc):
        w, h = A4; c.saveState()
        c.setFillColor(TEAL); c.rect(0, h - 24 * mm, w, 24 * mm, stroke=0, fill=1)
        c.setFillColor(colors.white); c.setFont(FONT_B, 15); c.drawString(20 * mm, h - 12 * mm, "AI Otoscope")
        c.setFont(FONT, 8.5); c.drawString(20 * mm, h - 18 * mm, "Ear Disease Detection System  |  Screening report")
        c.setFont(FONT, 8); c.drawRightString(w - 20 * mm, h - 12 * mm, f"Report ID: {report_id}"); c.drawRightString(w - 20 * mm, h - 18 * mm, stamp)
        c.setStrokeColor(LINE); c.line(20 * mm, 15 * mm, w - 20 * mm, 15 * mm)
        c.setFillColor(MUTED); c.setFont(FONT, 6.8)
        c.drawString(20 * mm, 10.5 * mm, "AI-generated screening report. Not a confirmed diagnosis. Professional medical evaluation is required.")
        c.drawRightString(w - 20 * mm, 10.5 * mm, f"Page {doc.page}"); c.restoreState()
    return f

def _cm_table(mi):
    cl, cm = mi["classes"], mi["confusion_matrix"]
    ab = lambda c: {"Acute Otitis Media": "AOM", "Cerumen Impaction": "CI", "Chronic Otitis Media": "COM", "Myringosclerosis": "MYS"}.get(c, c)
    rows = [[Paragraph("True \\ Predicted", ST["lab"])] + [Paragraph(f"<b>{ab(c)}</b>", ST["cap"]) for c in cl]]
    for i, c in enumerate(cl):
        tot = max(1, sum(cm[i]))
        rows.append([Paragraph(esc(c), ST["small"])] + [Paragraph(str(v), ST["cap"]) for v in cm[i]])
    t = Table(rows, colWidths=[48 * mm] + [20 * mm] * len(cl))
    st = [("GRID", (0, 0), (-1, -1), 0.4, LINE), ("BACKGROUND", (0, 0), (-1, 0), PAPER), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    for i in range(len(cl)):
        tot = max(1, sum(cm[i]))
        for j in range(len(cl)):
            a = cm[i][j] / tot
            if a > 0:
                base, k = (TEAL, 0.55 * a) if i == j else (ROSE, min(1.0, a * 4) * 0.6)
                mix = lambda ch: 1 - k * (1 - ch)
                st.append(("BACKGROUND", (j + 1, i + 1), (j + 1, i + 1), colors.Color(mix(base.red), mix(base.green), mix(base.blue))))
    t.setStyle(TableStyle(st))
    return KeepTogether([t, p("AOM = Acute Otitis Media, CI = Cerumen Impaction, COM = Chronic Otitis Media, MYS = Myringosclerosis.", "small")])

def _image_section(r, images, idx):
    orig, ann = images.get(r["id"], (None, None))
    pr, q = r["prediction"], r["quality"]
    out = [H(f"B. Uploaded ear image - {r['ear']} ear" if r["ear"] != "Unspecified" else "B. Uploaded ear image")]
    cells, caps = [], []
    if orig:
        cells.append(_img(orig, 72 * mm, 72 * mm)); caps.append(Paragraph(f"Original uploaded image ({esc(r['ear'])} ear)<br/>{esc(r['filename'])}", ST["cap"]))
    if ann:
        cells.append(_img(ann, 72 * mm, 72 * mm)); caps.append(Paragraph("Annotated: areas whose colour matches the finding (R1-R3). OpenCV colour segmentation on the centre-cropped view; not a model attention map.", ST["cap"]))
    if cells:
        t = Table([cells, caps], colWidths=[85 * mm] * len(cells)); t.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, 0), "MIDDLE")]))
        out.append(t)
    if not ann and pr["status"] in ("finding", "no_obvious_abnormality"):
        out.append(p("No annotation is shown because " + ("no abnormal region was identified." if pr["status"] == "no_obvious_abnormality" else "the model could not localise a reliable region."), "small"))

    out += [H("C. Analysis results")]
    headline = f"<b>{esc(pr['display'])}</b>"
    out.append(_box(Paragraph(headline, S("hl", fontSize=11, leading=15)), _status_color(pr["status"])))
    out.append(Spacer(1, 4))
    conf = (f"{pr['confidence']*100:.0f}% model score (classifier vote share on one research dataset; not a validated probability)" if pr.get("confidence") is not None and pr["status"] in ("finding", "no_obvious_abnormality")
            else "Not reported")
    alts = ", ".join(f"{a['label']} ({a['probability']*100:.0f}%)" for a in pr.get("alternatives", [])) or "None above 5%"
    if pr["status"] not in ("finding", "no_obvious_abnormality"): alts = "Not applicable"
    qtxt = f"<b>{q['status'].capitalize()}</b> ({q['score']}/100)" + ("<br/>" + "<br/>".join(esc(i) for i in q["issues"]) if q["issues"] else "")
    suspected = esc(pr["label"]) if pr["status"] == "finding" else ("None identified among the categories assessed" if pr["status"] == "no_obvious_abnormality" else "Not determined")
    rows = [("Overall findings", esc(pr["display"])), ("Suspected condition", suspected), ("Model score", esc(conf)), ("Model used", esc(r["model"]["name"]) + "<br/><font size=8 color='#5B6770'>" + esc(r["model"]["features"]) + "</font>"),
            ("Alternative possibilities", esc(alts)), ("Affected anatomical structure", esc(r["anatomical_region"] or "Not determined")),
            ("Eardrum visibility", esc(VIS[r["eardrum_visibility"]])), ("Image quality", qtxt),
            ("Severity", esc(r["severity"])), ("Image preprocessing", "<br/>".join(f"{i+1}. " + esc(t) for i, t in enumerate(r.get("preprocessing", {}).get("steps", []))) or "-"), ("Visual evidence", "<br/>".join("\u2022 " + esc(f) for f in r["findings"]) or "-")]
    out.append(_kv(rows))

    out += [H("D. Clinical interpretation")]
    it, rec = r.get("interpretation"), r.get("recommendations")
    if it:
        out += [Paragraph("Clinical terminology", ST["h2"]), p(it["clinical"]), Paragraph("In simple language", ST["h2"]), p(it["plain"]),
                Paragraph("Possible causes", ST["h2"]), p(it["causes"])]
    if rec:
        out += [Paragraph("Recommended next steps", ST["h2"])] + bullets(rec["steps"])
        out += [Paragraph("ENT specialist examination", ST["h2"]), p(f"{ENT.get(rec['ent_level'], '')}. {rec['ent']}")]
        if rec.get("urgent"): out += [Paragraph("When to seek urgent care", ST["h2"]), p(rec["urgent"])]
    if not it and not rec: out.append(p("No interpretation is given because the image could not be analysed reliably. See the image-quality notes above."))
    v = r.get("vlm")
    if v and v.get("text"):
        out += [Paragraph("Preliminary visual observations (multimodal AI)", ST["h2"]), p(v["text"]), p(v["note"], "small")]
    return out

def build_report(results, images, patient, report_id):
    buf = io.BytesIO()
    stamp = time.strftime("%Y-%m-%d %H:%M ") + time.strftime("%Z")
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=31 * mm, bottomMargin=20 * mm,
                            title="AI Otoscope Report", author="AI Otoscope", subject="Ear screening report")
    order = {"Right": 0, "Left": 1}
    results = sorted(results, key=lambda r: order.get(r["ear"], 2))
    s = [Paragraph("Otoscopic Screening Report", ST["title"]), p("AI-assisted preliminary analysis of otoscope images", "small"),
         H("A. Patient information")]
    pt = lambda k: patient.get(k) or "Not provided"
    t = Table([[Paragraph("Patient ID", ST["lab"]), Paragraph(esc(pt("id")), ST["body"]), Paragraph("Patient name", ST["lab"]), Paragraph(esc(pt("name")), ST["body"])],
               [Paragraph("Age", ST["lab"]), Paragraph(esc(pt("age")), ST["body"]), Paragraph("Gender", ST["lab"]), Paragraph(esc(pt("gender")), ST["body"])],
               [Paragraph("Date and time of examination", ST["lab"]), Paragraph(esc(stamp), ST["body"]), Paragraph("Images analysed", ST["lab"]), Paragraph(str(len(results)), ST["body"])]],
              colWidths=[38 * mm, 47 * mm, 33 * mm, 52 * mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, LINE), ("BACKGROUND", (0, 0), (0, -1), PAPER), ("BACKGROUND", (2, 0), (2, -1), PAPER),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    s.append(t)

    s += [H("Summary of findings")]
    for r in results:
        pr = r["prediction"]; conf = f" ({pr['confidence']*100:.0f}%)" if pr.get("confidence") is not None and pr["status"] in ("finding", "no_obvious_abnormality") else ""
        s += [_box(Paragraph(f"<b>{esc(r['ear'])} ear</b> - {esc(pr['display'])}{esc(conf)}<br/><font size=8 color='#5B6770'>{esc(r['filename'])} | image quality {esc(r['quality']['status'])} ({r['quality']['score']}/100)</font>", ST["body"]), _status_color(pr["status"])), Spacer(1, 3)]

    cmp = P.compare_ears(results)
    if cmp:
        s += [H("Right and left ear comparison")]
        c = lambda d: (f"{d['confidence']*100:.0f}%" if d["confidence"] is not None and d["status"] in ("finding", "no_obvious_abnormality") else "-")
        rows = [[Paragraph("", ST["lab"]), Paragraph("Right ear", ST["lab"]), Paragraph("Left ear", ST["lab"])],
                [Paragraph("Finding", ST["lab"]), p(cmp["right"]["finding"]), p(cmp["left"]["finding"])],
                [Paragraph("Model score", ST["lab"]), p(c(cmp["right"])), p(c(cmp["left"]))],
                [Paragraph("Image quality", ST["lab"]), p(f"{cmp['right']['quality']}/100"), p(f"{cmp['left']['quality']}/100")],
                [Paragraph("Eardrum visibility", ST["lab"]), p(VIS[cmp["right"]["eardrum"]]), p(VIS[cmp["left"]["eardrum"]])]]
        ct = Table(rows, colWidths=[40 * mm, 65 * mm, 65 * mm]); ct.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, LINE), ("BACKGROUND", (0, 0), (-1, 0), PAPER), ("BACKGROUND", (0, 0), (0, -1), PAPER), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        s += [ct, Spacer(1, 3), p(cmp["note"])]

    for i, r in enumerate(results):
        s.append(PageBreak()); s += _image_section(r, images, i)

    s.append(PageBreak())
    s += [H("E. Report conclusion"), Paragraph("Summary of findings", ST["h2"])]
    s += bullets([f"{r['ear']} ear ({r['filename']}): {r['prediction']['display']}" for r in results])
    mi = results[0]["model"] if results else None
    if mi and mi.get("confusion_matrix"):
        s += [Paragraph("Model used and its measured performance", ST["h2"]),
              p(f"{mi['name']}; trained on {mi['trained_on']}. Accuracy on unseen photos: " + (f"{mi['group_cv_accuracy']*100:.0f}% (cross-validation), " if mi.get("group_cv_accuracy") is not None else "") +
                f"{mi['heldout_accuracy']*100:.0f}% on a held-out test of {mi['test_images']} images. Named findings are withheld below an 80% model-score threshold; this score is not a validated probability. The table shows how the model performed on those test images "
                "(rows = true class, columns = predicted class). It describes the model, not this patient.", "small"), Spacer(1, 3), _cm_table(mi)]
    s += [Paragraph("Diagnostic limitations", ST["h2"])] + bullets(K.LIMITATIONS)
    s += [Paragraph("Conditions not assessed by this system", ST["h2"]), p(", ".join(K.NOT_ASSESSED) + ".", "small")]
    s += [Paragraph("Recommendation", ST["h2"]), p("Please have the ears examined by a qualified clinician or ENT specialist. A normal or reassuring result from this tool does not exclude ear disease, "
                                                    "and any ear pain, discharge, hearing loss, dizziness or swelling behind the ear should be assessed in person.")]
    s += [Spacer(1, 8), _box(Paragraph("<b>Disclaimer.</b> " + esc(K.DISCLAIMER), ST["body"]), ROSE, colors.HexColor("#FBF3F5"))]
    doc.build(s, onFirstPage=_decorate(report_id, stamp), onLaterPages=_decorate(report_id, stamp))
    return buf.getvalue()
