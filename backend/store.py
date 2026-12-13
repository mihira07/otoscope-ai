"""Temporary analysis cache (files in a private temp dir, auto-purged) + SQLite history (only with explicit consent)."""
import json, os, re, sqlite3, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.environ.get("OTOSCOPE_CACHE", os.path.join(tempfile.gettempdir(), "otoscope_ai_cache"))
CACHE_TTL = int(os.environ.get("OTOSCOPE_CACHE_TTL", 3600))
DB_PATH = os.environ.get("OTOSCOPE_DB", os.path.join(HERE, "data", "otoscope.db"))
ID_RE = re.compile(r"^[0-9a-f]{16}$")


# ---------------------------------------------------------------- temp cache (no consent -> nothing permanent)
def _dir():
    os.makedirs(CACHE_DIR, mode=0o700, exist_ok=True)
    return CACHE_DIR

def purge():
    now = time.time()
    for f in os.listdir(_dir()):
        p = os.path.join(CACHE_DIR, f)
        try:
            if now - os.path.getmtime(p) > CACHE_TTL: os.remove(p)
        except OSError: pass

def put(result, orig, ann, pre=None):
    d = _dir(); i = result["id"]
    with open(os.path.join(d, i + ".json"), "w") as f: json.dump(result, f)
    with open(os.path.join(d, i + "_orig.jpg"), "wb") as f: f.write(orig)
    if ann:
        with open(os.path.join(d, i + "_ann.jpg"), "wb") as f: f.write(ann)
    if pre:
        with open(os.path.join(d, i + "_pre.jpg"), "wb") as f: f.write(pre)

def get_pre(i):
    if not ID_RE.match(i or ""): return None
    p = os.path.join(_dir(), i + "_pre.jpg")
    return open(p, "rb").read() if os.path.exists(p) else None

def get(i):
    """-> (result, orig, ann) or None"""
    if not ID_RE.match(i or ""): return None
    p = os.path.join(_dir(), i)
    if not os.path.exists(p + ".json"): return None
    rd = lambda s: open(p + s, "rb").read() if os.path.exists(p + s) else None
    return json.load(open(p + ".json")), rd("_orig.jpg"), rd("_ann.jpg")

def delete(i):
    if not ID_RE.match(i or ""): return
    for s in (".json", "_orig.jpg", "_ann.jpg", "_pre.jpg"):
        try: os.remove(os.path.join(_dir(), i + s))
        except OSError: pass


# ---------------------------------------------------------------- history DB
def _db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = sqlite3.connect(DB_PATH); c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    c.executescript("""
      CREATE TABLE IF NOT EXISTS exams(id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, patient_id TEXT, patient_name TEXT,
          age TEXT, gender TEXT, summary TEXT, results_json TEXT);
      CREATE TABLE IF NOT EXISTS images(analysis_id TEXT PRIMARY KEY, exam_id INTEGER REFERENCES exams(id) ON DELETE CASCADE, orig BLOB, ann BLOB);""")
    try: c.execute("ALTER TABLE images ADD COLUMN pre BLOB")      # older databases
    except sqlite3.OperationalError: pass
    return c

def save_exam(patient, results, summary):
    c = _db()
    cur = c.execute("INSERT INTO exams(created,patient_id,patient_name,age,gender,summary,results_json) VALUES(?,?,?,?,?,?,?)",
                    (time.strftime("%Y-%m-%d %H:%M:%S"), patient.get("id", ""), patient.get("name", ""), patient.get("age", ""),
                     patient.get("gender", ""), summary, json.dumps(results)))
    eid = cur.lastrowid
    for r in results:
        got = get(r["id"])
        if got: c.execute("INSERT OR REPLACE INTO images(analysis_id,exam_id,orig,ann,pre) VALUES(?,?,?,?,?)", (r["id"], eid, got[1], got[2], get_pre(r["id"])))
    c.commit(); c.close()
    return eid

def list_exams():
    c = _db(); rows = [dict(r) for r in c.execute("SELECT id,created,patient_id,patient_name,age,gender,summary FROM exams ORDER BY id DESC")]; c.close()
    return rows

def get_exam(eid):
    c = _db(); r = c.execute("SELECT * FROM exams WHERE id=?", (eid,)).fetchone(); c.close()
    if not r: return None
    d = dict(r); d["results"] = json.loads(d.pop("results_json")); return d

def get_image(eid, aid, kind):
    c = _db(); r = c.execute("SELECT orig, ann, pre FROM images WHERE exam_id=? AND analysis_id=?", (eid, aid)).fetchone(); c.close()
    if not r: return None
    return {"annotated": r["ann"], "preprocessed": r["pre"]}.get(kind) or r["orig"]

def delete_exam(eid):
    c = _db(); c.execute("DELETE FROM exams WHERE id=?", (eid,)); c.commit(); c.close()

def previous_exam(eid):
    e = get_exam(eid)
    if not e or not e["patient_id"]: return None
    c = _db()
    r = c.execute("SELECT id FROM exams WHERE patient_id=? AND id<? ORDER BY id DESC LIMIT 1", (e["patient_id"], eid)).fetchone(); c.close()
    return get_exam(r["id"]) if r else None
