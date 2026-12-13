const { useState, useEffect, useRef, useCallback } = React;

const ACCEPT = "image/jpeg,image/png,image/webp,image/bmp,application/pdf,.jpg,.jpeg,.png,.webp,.bmp,.pdf";
const OK_EXT = /\.(jpe?g|png|webp|bmp|pdf)$/i;
const MAX_MB = 25;
const DISCLAIMER = "This report is generated using AI-based image analysis and is intended for screening and educational assistance only. It is not a confirmed medical diagnosis and must not replace examination by a qualified ENT specialist.";
const VIS = { likely_visible: "Likely visible", likely_obstructed: "Likely blocked by earwax", undetermined: "Cannot be determined" };
const ENT_LABEL = { soon: "Clinical or ENT evaluation recommended", routine: "Routine review", none: "No referral indicated by this image alone" };

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = "Request failed";
    try { msg = (await r.json()).error || msg; } catch (e) {}
    throw new Error(msg);
  }
  return r;
}
const pct = (v) => Math.round(v * 100) + "%";
let keySeed = 0;

/* ------------------------------------------------------------------ scope viewfinder */
function Scope({ src, children, label }) {
  return (
    <div className="scope">
      <span className="scope-tag">{label}</span>
      <div className="lens">
        {src ? <img src={src} alt="Ear image preview" /> : children}
        <div className="reticle" />
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ camera */
function CameraPanel({ onUse }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const [state, setState] = useState("idle"); // idle | live | captured
  const [devices, setDevices] = useState([]);
  const [deviceId, setDeviceId] = useState("");
  const [shot, setShot] = useState(null);
  const [error, setError] = useState("");
  const [tick, setTick] = useState(0);
  const [ready, setReady] = useState(false);

  const stop = useCallback(() => {
    if (streamRef.current) { streamRef.current.getTracks().forEach((t) => t.stop()); streamRef.current = null; }
  }, []);
  useEffect(() => stop, [stop]);
  // attach the stream once the <video> element exists (it is only rendered while live)
  useEffect(() => {
    if (state === "live" && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
      videoRef.current.play().catch(() => {});
    }
  }, [state, tick]);

  async function start(id) {
    setError(""); setReady(false); stop();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setError("This browser cannot open the camera. Camera access needs a secure page (https:// or localhost).");
      return;
    }
    try {
      const constraints = { video: id ? { deviceId: { exact: id } } : { facingMode: { ideal: "environment" }, width: { ideal: 1280 } }, audio: false };
      const s = await navigator.mediaDevices.getUserMedia(constraints);
      streamRef.current = s;
      setState("live"); setTick((t) => t + 1);
      const list = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
      setDevices(list);
      const active = s.getVideoTracks()[0].getSettings().deviceId;
      setDeviceId(id || active || "");
    } catch (e) {
      setState("idle");
      setError(e.name === "NotAllowedError" ? "Camera permission was denied. Allow camera access in your browser settings and try again."
        : e.name === "NotFoundError" ? "No camera was found on this device." : "Could not start the camera: " + e.message);
    }
  }
  function capture() {
    const v = videoRef.current;
    if (!v || !v.videoWidth) return;
    const c = document.createElement("canvas");
    c.width = v.videoWidth; c.height = v.videoHeight;
    c.getContext("2d").drawImage(v, 0, 0);
    c.toBlob((b) => { setShot({ blob: b, url: URL.createObjectURL(b) }); setState("captured"); stop(); }, "image/jpeg", 0.93);
  }
  function retake() { if (shot) URL.revokeObjectURL(shot.url); setShot(null); setState("idle"); start(deviceId); }
  function use() {
    const file = new File([shot.blob], "camera-" + Date.now() + ".jpg", { type: "image/jpeg" });
    onUse(file); URL.revokeObjectURL(shot.url); setShot(null); setState("idle");
  }

  return (
    <div>
      <Scope label="Camera" src={state === "captured" && shot ? shot.url : null}>
        {state === "live" ? <video ref={videoRef} playsInline muted onLoadedData={() => setReady(true)} /> : <div className="empty">Open the camera to preview the otoscope view live.</div>}
      </Scope>
      <div className="row" style={{ marginTop: 12 }}>
        {state === "idle" && <button className="btn primary" onClick={() => start()}>Open camera</button>}
        {state === "live" && <>
          <button className="btn primary" disabled={!ready} onClick={capture}>Capture image</button>
          <button className="btn" onClick={() => { stop(); setState("idle"); }}>Close camera</button>
          {devices.length > 1 && (
            <select aria-label="Choose camera" value={deviceId} onChange={(e) => { setDeviceId(e.target.value); start(e.target.value); }}>
              {devices.map((d, i) => <option key={d.deviceId} value={d.deviceId}>{d.label || "Camera " + (i + 1)}</option>)}
            </select>)}
        </>}
        {state === "captured" && <>
          <button className="btn primary" onClick={use}>Use image</button>
          <button className="btn" onClick={retake}>Retake</button>
        </>}
      </div>
      {error && <div className="err" role="alert">{error}</div>}
      <p className="note">A USB or Wi-Fi otoscope that appears as a camera can be chosen from the list once the camera is open.</p>
    </div>
  );
}

/* ------------------------------------------------------------------ upload */
function UploadPanel({ onFiles }) {
  const [over, setOver] = useState(false);
  const inp = useRef(null);
  return (
    <div>
      <div className={"drop" + (over ? " over" : "")} role="button" tabIndex={0}
        onClick={() => inp.current.click()} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inp.current.click()}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); onFiles(e.dataTransfer.files); }}>
        <strong>Drop ear images here</strong> or click to browse<br />
        <span className="note">JPG, PNG, WEBP, BMP or PDF · up to {MAX_MB} MB each · several files allowed</span>
        <input ref={inp} type="file" accept={ACCEPT} multiple className="sr-only" aria-label="Upload ear images"
          onChange={(e) => { onFiles(e.target.files); e.target.value = ""; }} />
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ model + confusion matrix */
const ABBR = { "Acute Otitis Media": "AOM", "Cerumen Impaction": "CI", "Chronic Otitis Media": "COM", Myringosclerosis: "MYS", Normal: "Normal" };
const abbr = (c) => ABBR[c] || c;
function ConfusionMatrix({ m, predicted }) {
  if (!m || !m.confusion_matrix) return <p className="note">Confusion matrix not available for this model.</p>;
  const cl = m.classes, cm = m.confusion_matrix;
  return (
    <div>
      <div className="cm-wrap">
        <table className="cm" aria-label="Confusion matrix on held-out test images">
          <thead><tr><th className="corner">True ↓ / Predicted →</th>
            {cl.map((c) => <th key={c} className={c === predicted ? "hl" : ""} title={c}>{abbr(c)}</th>)}</tr></thead>
          <tbody>{cl.map((t, i) => {
            const tot = Math.max(1, cm[i].reduce((a, b) => a + b, 0));
            return (<tr key={t}><th className={t === predicted ? "hl" : ""} title={t}>{t}</th>
              {cm[i].map((v, j) => {
                const a = v / tot, diag = i === j;
                const bg = v === 0 ? "transparent" : diag ? "rgba(14,107,107," + (0.12 + 0.55 * a) + ")" : "rgba(181,70,91," + Math.min(0.6, 0.15 + a * 3) + ")";
                return <td key={j} style={{ background: bg }}>{v}</td>;
              })}</tr>);
          })}</tbody>
        </table>
      </div>
      <p className="note">Rows are the true class and columns the predicted class, measured on {m.test_images} held-out test images. It describes how the model performed, not a result for this image{predicted ? "; your predicted class is highlighted" : ""}. AOM = Acute Otitis Media, CI = Cerumen Impaction, COM = Chronic Otitis Media, MYS = Myringosclerosis.</p>
    </div>
  );
}

function ModelUsed({ m, predicted }) {
  if (!m) return null;
  return (
    <>
      <h3>Model used</h3>
      <div className="kv">
        <div>Model</div><div><strong>{m.name}</strong></div>
        <div>Input</div><div>{m.features}</div>
        <div>Trained on</div><div>{m.trained_on}</div>
        <div>Accuracy, unseen photos</div><div>{m.group_cv_accuracy != null ? pct(m.group_cv_accuracy) + " cross-validation" : "n/a"}{m.heldout_accuracy != null ? " · " + pct(m.heldout_accuracy) + " held-out test" : ""}</div>
      </div>
      <h3>Confusion matrix</h3>
      <ConfusionMatrix m={m} predicted={predicted} />
    </>
  );
}

/* ------------------------------------------------------------------ result card */
function Bars({ probs, top }) {
  const rows = Object.entries(probs).sort((a, b) => b[1] - a[1]);
  return (
    <div className="bars" aria-label="Model scores by category">
      {rows.map(([k, v]) => (
        <div className="bar-row" key={k}>
          <span>{k}</span>
          <div className="track"><div className={"fill" + (k === top ? " top" : "")} style={{ width: Math.min(100, v * 100) + "%" }} /></div>
          <span>{pct(Math.min(v, 0.99))}</span>
        </div>))}
    </div>
  );
}

function ResultCard({ r }) {
  const [view, setView] = useState("original");
  const [lang, setLang] = useState("plain");
  const p = r.prediction, q = r.quality;
  const decided = p.status === "finding" || p.status === "no_obvious_abnormality";
  const cls = p.status === "finding" || p.status === "no_obvious_abnormality" ? p.status : "bad";
  const shown = view === "annotated" && r.annotated_url ? r.annotated_url : view === "preprocessed" && r.preprocessed_url ? r.preprocessed_url : r.image_url;
  return (
    <div className="panel">
      <div className="row sp">
        <h2 style={{ margin: 0 }}>{r.ear === "Unspecified" ? "Ear" : r.ear + " ear"}</h2>
        <span className="note">{r.filename}</span>
      </div>

      {!q.usable && <div className="warn" role="alert" style={{ margin: "12px 0" }}>
        <strong>Image quality warning.</strong>
        <ul className="tight">{q.issues.map((i, k) => <li key={k}>{i}</li>)}</ul>
        <div>Please capture or upload another image.</div></div>}
      {p.status === "out_of_domain" && <div className="warn" role="alert" style={{ margin: "12px 0" }}>
        <strong>This does not look like an otoscope image the model knows.</strong> The result was withheld. Use a clear, centred, well-lit view of the eardrum or ear canal.</div>}

      <div style={{ margin: "12px 0" }}>
        <div className="tabs">
          <div className="seg" role="group" aria-label="Image view">
            <button aria-pressed={view === "original"} onClick={() => setView("original")}>Original</button>
            {r.annotated_url && <button aria-pressed={view === "annotated"} onClick={() => setView("annotated")}>Annotated</button>}
            {r.preprocessed_url && <button aria-pressed={view === "preprocessed"} onClick={() => setView("preprocessed")}>Preprocessed</button>}
          </div>
        </div>
        <div style={{ maxWidth: 360 }}><img src={shown} alt={view === "annotated" ? "Annotated ear image" : view === "preprocessed" ? "Preprocessed model input" : "Uploaded ear image"} style={{ width: "100%", borderRadius: 10, background: "#000" }} /></div>
        {view === "preprocessed" && <p className="note">Model input: centre-cropped to a square and resized to {r.preprocessing ? r.preprocessing.model_input_size.join(" × ") : "224 × 224"} px. This is exactly what the model receives; no contrast enhancement is applied.</p>}
        {view === "annotated" && <p className="note">Outlined areas (R1–R3) are regions whose colour matches the finding. This is colour segmentation, not a model attention map.</p>}
      </div>

      <div className={"verdict " + cls}>
        <p className="t">{p.display}</p>
        {decided && p.confidence != null && <p className="s"><strong>Predicted class: {p.label}</strong> · Model score {pct(p.confidence)} · Model: {r.model ? r.model.name : "n/a"}<br />This score comes from one research dataset and is not a validated probability.</p>}
        {p.status === "inconclusive" && <p className="s">{r.findings[0]}</p>}
      </div>

      <h3>Details</h3>
      <div className="kv">
        <div>Image quality</div><div>{q.status} ({q.score}/100){q.issues.length > 0 && q.usable ? " – " + q.issues.join(" ") : ""}</div>
        <div>Eardrum</div><div>{VIS[r.eardrum_visibility]}{r.eardrum_visibility !== "undetermined" && <span className="note"> (inferred from the finding)</span>}</div>
        <div>Region affected</div><div>{r.anatomical_region || "Not determined"}</div>
        <div>Severity</div><div>{r.severity}</div>
        <div>Alternatives</div><div>{decided ? (p.alternatives.length ? p.alternatives.map((a) => a.label + " (" + pct(a.probability) + ")").join(", ") : "None above 5%") : "Not applicable"}</div>
      </div>

      {r.preprocessing && <><h3>Image preprocessing</h3><ol className="tight">{r.preprocessing.steps.map((s, i) => <li key={i}>{s}</li>)}</ol></>}

      {decided && <><h3>Model scores</h3><Bars probs={p.probs} top={p.label} /></>}
      {p.status !== "poor_quality" && p.status !== "out_of_domain" && <ModelUsed m={r.model} predicted={decided ? p.label : null} />}

      {r.findings.length > 0 && p.status !== "inconclusive" && <><h3>Visual evidence</h3><ul className="tight">{r.findings.map((f, i) => <li key={i}>{f}</li>)}</ul></>}
      {p.status === "inconclusive" && <ul className="tight">{r.findings.slice(1).map((f, i) => <li key={i}>{f}</li>)}</ul>}

      {r.interpretation && <>
        <div className="row sp" style={{ marginTop: 16 }}>
          <h3 style={{ margin: 0 }}>Interpretation</h3>
          <div className="seg" role="group" aria-label="Explanation style">
            <button aria-pressed={lang === "plain"} onClick={() => setLang("plain")}>Simple language</button>
            <button aria-pressed={lang === "clinical"} onClick={() => setLang("clinical")}>Clinical terms</button>
          </div>
        </div>
        <p>{lang === "plain" ? r.interpretation.plain : r.interpretation.clinical}</p>
        {r.interpretation.causes !== "Not applicable." && <p className="note"><strong>Possible causes:</strong> {r.interpretation.causes}</p>}
      </>}

      {r.recommendations && <>
        <h3>Recommended next steps</h3>
        <ul className="tight">{r.recommendations.steps.map((s, i) => <li key={i}>{s}</li>)}</ul>
        <p><strong>{ENT_LABEL[r.recommendations.ent_level]}.</strong> {r.recommendations.ent}</p>
        {r.recommendations.urgent && <div className="warn">{r.recommendations.urgent}</div>}
      </>}

      {r.vlm && r.vlm.text && <><h3>Preliminary visual observations (multimodal AI)</h3><p>{r.vlm.text}</p><p className="note">{r.vlm.note}</p></>}
      {r.vlm && !r.vlm.text && <p className="note">{r.vlm.note}</p>}
    </div>
  );
}

function Comparison({ c }) {
  if (!c) return null;
  const sc = (d) => (d.confidence != null && (d.status === "finding" || d.status === "no_obvious_abnormality") ? pct(d.confidence) : "–");
  return (
    <div className="panel">
      <h2>Right and left ear</h2>
      <div className="kv" style={{ gridTemplateColumns: "130px 1fr 1fr" }}>
        <div></div><div><strong>Right</strong></div><div><strong>Left</strong></div>
        <div>Finding</div><div>{c.right.finding}</div><div>{c.left.finding}</div>
        <div>Model score</div><div>{sc(c.right)}</div><div>{sc(c.left)}</div>
        <div>Image quality</div><div>{c.right.quality}/100</div><div>{c.left.quality}/100</div>
      </div>
      <p>{c.note}</p>
    </div>
  );
}

/* ------------------------------------------------------------------ examine */
function Examine({ info }) {
  const [mode, setMode] = useState("upload");
  const [ear, setEar] = useState("Right");
  const [items, setItems] = useState([]);
  const [sel, setSel] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [data, setData] = useState(null);
  const [patient, setPatient] = useState({ id: "", name: "", age: "", gender: "" });
  const [consent, setConsent] = useState(false);
  const [mm, setMm] = useState(false);
  const [working, setWorking] = useState("");

  const addFiles = useCallback((fl) => {
    const bad = [], add = [];
    Array.from(fl).forEach((f) => {
      if (!OK_EXT.test(f.name)) bad.push(f.name + ": unsupported type");
      else if (f.size > MAX_MB * 1024 * 1024) bad.push(f.name + ": larger than " + MAX_MB + " MB");
      else add.push({ key: ++keySeed, file: f, ear, pdf: /\.pdf$/i.test(f.name), url: /\.pdf$/i.test(f.name) ? null : URL.createObjectURL(f) });
    });
    setError(bad.join(". "));
    if (add.length) { setItems((p) => { const n = [...p, ...add].slice(0, 12); return n; }); setSel(items.length); }
  }, [ear, items.length]);

  function removeItem(key) {
    setItems((p) => { const it = p.find((x) => x.key === key); if (it && it.url) URL.revokeObjectURL(it.url); return p.filter((x) => x.key !== key); });
    setSel(0);
  }
  const toggleEar = (key) => setItems((p) => p.map((x) => (x.key === key ? { ...x, ear: x.ear === "Right" ? "Left" : "Right" } : x)));

  async function clearServer() {
    if (data) await Promise.all(data.results.map((r) => fetch("/api/analysis/" + r.id, { method: "DELETE" }).catch(() => {})));
  }
  async function analyze() {
    setBusy(true); setError(""); setNotice("");
    try {
      await clearServer();
      const fd = new FormData();
      items.forEach((it) => { fd.append("files", it.file); fd.append("ears", it.ear); });
      if (mm) fd.append("multimodal", "1");
      const j = await (await api("/api/analyze", { method: "POST", body: fd })).json();
      setData(j);
      if (j.errors.length) setError(j.errors.map((e) => e.filename + ": " + e.error).join(". "));
    } catch (e) { setError(e.message); }
    setBusy(false);
  }
  async function reportBlob() {
    const r = await api("/api/report", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ analysis_ids: data.results.map((x) => x.id), patient }) });
    return URL.createObjectURL(await r.blob());
  }
  async function report(action) {
    setWorking(action); setError("");
    try {
      const url = await reportBlob();
      if (action === "download") { const a = document.createElement("a"); a.href = url; a.download = "ear-screening-report.pdf"; document.body.appendChild(a); a.click(); a.remove(); }
      else if (action === "view") { window.open(url, "_blank"); }
      else {
        const f = document.createElement("iframe"); f.style.cssText = "position:fixed;right:0;bottom:0;width:0;height:0;border:0"; f.src = url;
        f.onload = () => { try { f.contentWindow.focus(); f.contentWindow.print(); } catch (e) { window.open(url, "_blank"); } };
        document.body.appendChild(f); setTimeout(() => f.remove(), 120000);
      }
    } catch (e) { setError(e.message); }
    setWorking("");
  }
  async function save() {
    setWorking("save"); setError(""); setNotice("");
    try {
      await api("/api/history", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ analysis_ids: data.results.map((x) => x.id), patient, consent }) });
      setNotice("Saved to history on this server.");
    } catch (e) { setError(e.message); }
    setWorking("");
  }
  async function reset() {
    await clearServer();
    items.forEach((i) => i.url && URL.revokeObjectURL(i.url));
    setItems([]); setData(null); setError(""); setNotice(""); setSel(0); setConsent(false);
  }

  const cur = items[sel] || items[0];
  return (
    <div className="grid2">
      <section aria-label="Ear image input">
        <div className="panel">
          <div className="row sp">
            <h2 style={{ margin: 0 }}>Ear image</h2>
            <div className="seg" role="tablist" aria-label="Image source">
              <button role="tab" aria-selected={mode === "upload"} onClick={() => setMode("upload")}>Upload from device</button>
              <button role="tab" aria-selected={mode === "camera"} onClick={() => setMode("camera")}>Use camera</button>
            </div>
          </div>
          <p className="sub">Use an otoscope photo of the eardrum or ear canal.</p>

          <div className="row" style={{ marginBottom: 12 }}>
            <span className="note">New images are labelled as</span>
            <div className="seg" role="group" aria-label="Ear side">
              {["Right", "Left"].map((e) => <button key={e} aria-pressed={ear === e} onClick={() => setEar(e)}>{e} ear</button>)}
            </div>
          </div>

          {mode === "camera" ? <CameraPanel onUse={(f) => addFiles([f])} /> : (
            <>
              <Scope label="Preview" src={cur && cur.url}>
                <div className="empty">{cur && cur.pdf ? "PDF selected: images are extracted when you analyse." : "Your image appears here before analysis."}</div>
              </Scope>
              <UploadPanel onFiles={addFiles} />
            </>
          )}

          {items.length > 0 && (
            <div className="thumbs" aria-label="Selected images">
              {items.map((it, i) => (
                <div className="thumb" key={it.key} style={i === sel ? { outline: "2px solid var(--teal)" } : null}>
                  <button className="x" aria-label={"Remove " + it.file.name} onClick={() => removeItem(it.key)}>×</button>
                  <div className="im" onClick={() => setSel(i)} style={{ cursor: "pointer" }}>{it.url ? <img src={it.url} alt={it.file.name} /> : "PDF"}</div>
                  <div className="meta">
                    <button className={"chip " + it.ear[0]} onClick={() => toggleEar(it.key)} aria-label={"Ear for " + it.file.name + ": " + it.ear + ". Click to switch."}>{it.ear}</button>
                  </div>
                </div>))}
            </div>)}

          {info && info.multimodal_enabled && <label className="check"><input type="checkbox" checked={mm} onChange={(e) => setMm(e.target.checked)} /> Add preliminary observations from a general-purpose multimodal AI (image is sent to an external service)</label>}

          <div className="row" style={{ marginTop: 14 }}>
            <button className="btn primary" disabled={!items.length || busy} onClick={analyze}>{busy ? <><span className="spin" /> Analysing…</> : "Analyse ear image" + (items.length > 1 ? "s" : "")}</button>
            {items.length > 0 && <button className="btn" onClick={reset}>Remove all and start over</button>}
          </div>
          {error && <div className="err" role="alert">{error}</div>}
        </div>
      </section>

      <section aria-label="Analysis results" aria-live="polite">
        {!data && <div className="panel"><h2>Results</h2><p className="sub">Results appear here after you analyse an image. The tool checks image quality first and reports only what the image supports.</p>
          <p className="note">Recognised categories: {info ? info.scope.join(", ") : "…"}. All other ear conditions are not assessed.</p></div>}
        {data && <>
          <Comparison c={data.comparison} />
          {data.results.map((r) => <div key={r.id} style={{ marginTop: 16 }}><ResultCard r={r} /></div>)}
          <div className="panel">
            <h2>Medical report</h2>
            <p className="sub">Patient details are optional and only used in the report.</p>
            <div className="fields">
              <label className="f">Patient ID<input value={patient.id} maxLength={40} onChange={(e) => setPatient({ ...patient, id: e.target.value })} /></label>
              <label className="f">Patient name<input value={patient.name} maxLength={80} onChange={(e) => setPatient({ ...patient, name: e.target.value })} /></label>
              <label className="f">Age<input inputMode="numeric" value={patient.age} maxLength={3} onChange={(e) => setPatient({ ...patient, age: e.target.value.replace(/\D/g, "") })} /></label>
              <label className="f">Gender<select value={patient.gender} onChange={(e) => setPatient({ ...patient, gender: e.target.value })}><option value="">Not provided</option><option>Female</option><option>Male</option><option>Other</option></select></label>
            </div>
            <div className="row" style={{ marginTop: 14 }}>
              <button className="btn primary" disabled={!!working} onClick={() => report("view")}>{working === "view" ? "Preparing…" : "View report"}</button>
              <button className="btn" disabled={!!working} onClick={() => report("download")}>Download PDF report</button>
              <button className="btn" disabled={!!working} onClick={() => report("print")}>Print report</button>
            </div>
            <label className="check"><input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
              I consent to storing this image and the patient details in this server's history. Without consent nothing is kept beyond one hour.</label>
            <div className="row" style={{ marginTop: 10 }}>
              <button className="btn" disabled={!consent || !!working} onClick={save}>Save to history</button>
              <button className="btn" onClick={reset}>Upload another ear image</button>
            </div>
            {notice && <div className="ok" role="status">{notice}</div>}
            <p className="note" style={{ marginTop: 14 }}>{DISCLAIMER}</p>
          </div>
        </>}
      </section>
    </div>
  );
}

/* ------------------------------------------------------------------ history */
function History() {
  const [rows, setRows] = useState(null);
  const [open, setOpen] = useState(null);
  const [cmp, setCmp] = useState(null);
  const [error, setError] = useState("");
  const load = useCallback(() => api("/api/history").then((r) => r.json()).then(setRows).catch((e) => setError(e.message)), []);
  useEffect(() => { load(); }, [load]);

  async function show(id) { setCmp(null); try { setOpen(await (await api("/api/history/" + id)).json()); } catch (e) { setError(e.message); } }
  async function del(id) {
    if (!window.confirm("Delete this examination and its stored images?")) return;
    await api("/api/history/" + id, { method: "DELETE" }); setOpen(null); load();
  }
  async function compare(id) { setCmp(await (await api("/api/history/" + id + "/compare-previous")).json()); }

  if (open) return (
    <div>
      <div className="row" style={{ marginBottom: 12 }}>
        <button className="btn" onClick={() => { setOpen(null); setCmp(null); }}>Back to history</button>
        <a className="btn" href={"/api/history/" + open.id + "/report"} target="_blank" rel="noreferrer">View report</a>
        <button className="btn" onClick={() => compare(open.id)}>Compare with previous exam</button>
        <button className="btn danger" onClick={() => del(open.id)}>Delete</button>
      </div>
      <div className="panel"><h2>{open.patient_name || "Unnamed patient"} {open.patient_id && <span className="note">· ID {open.patient_id}</span>}</h2><p className="sub">{open.created}</p>
        {cmp && (cmp.previous ? <div className="ok" style={{ background: "var(--bone)", color: "var(--ink)", border: "1px solid var(--line)" }}>
          <strong>Compared with exam from {cmp.previous.created}</strong>
          <ul className="tight">{cmp.rows.length ? cmp.rows.map((r, i) => <li key={i}>{r.ear} ear: {r.previous} → {r.current}. {r.change}.</li>) : <li>No matching ear sides to compare.</li>}</ul></div>
          : <div className="note">{cmp.message}</div>)}
      </div>
      <Comparison c={open.comparison} />
      <div className="grid2" style={{ marginTop: 16 }}>{open.results.map((r) => <ResultCard key={r.id} r={r} />)}</div>
    </div>);

  return (
    <div>
      <h2>Previous analyses</h2>
      <p className="sub">Only examinations you chose to save appear here. Use the same Patient ID to compare examinations over time.</p>
      {error && <div className="err">{error}</div>}
      {rows && rows.length === 0 && <div className="panel"><p>No saved examinations yet. After an analysis, tick the consent box and choose “Save to history”.</p></div>}
      <div className="hist">
        {(rows || []).map((r) => (
          <div className="hist-item" key={r.id}>
            <div><strong>{r.patient_name || "Unnamed patient"}</strong>{r.patient_id && <span className="note"> · ID {r.patient_id}</span>}<br />
              <span className="note">{r.created}</span><br /><span>{r.summary}</span></div>
            <div className="row"><button className="btn" onClick={() => show(r.id)}>Open</button><button className="btn danger" onClick={() => del(r.id)}>Delete</button></div>
          </div>))}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ about */
function About({ info }) {
  if (!info) return <p>Loading…</p>;
  return (
    <div className="panel" style={{ maxWidth: 760 }}>
      <h2>About the model</h2>
      <p>The analysis runs a classifier trained on {info.n_images} otoscope photographs ({info.n_source_groups} distinct source photos, because the dataset contains augmented copies). The model in use is shown below.</p>
      <h3>How well does it work?</h3>
      <div className="kv" style={{ gridTemplateColumns: "260px 1fr" }}>
        <div>Model in use</div><div><strong>{info.model_info.name}</strong></div>
        {info.model_info.group_cv_accuracy != null && <><div>Cross-validation, unseen photos</div><div>{pct(info.model_info.group_cv_accuracy)} (use this figure)</div></>}
        <div>Held-out test, unseen photos</div><div>{pct(info.model_info.heldout_accuracy)} (can be optimistic)</div>
        {info.leaky_split_accuracy != null && <><div>Random split (leaky)</div><div>{pct(info.leaky_split_accuracy)} (inflated by near-duplicate copies)</div></>}
      </div>
      <h3>Confusion matrix</h3><ConfusionMatrix m={info.model_info} predicted={null} />
      <p className="note">These figures describe performance on one research dataset. The model has not been clinically validated and may perform worse on other devices, lighting or patients.</p>
      <h3>What it recognises</h3><p>{info.scope.join(", ")}.</p>
      <h3>What it does not assess</h3><p>{info.not_assessed.join(", ")}.</p>
      <h3>Limitations</h3><ul className="tight">{info.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul>
      <p className="note" style={{ marginTop: 14 }}>{info.disclaimer}</p>
    </div>
  );
}

/* ------------------------------------------------------------------ shell */
function App() {
  const [tab, setTab] = useState("examine");
  const [info, setInfo] = useState(null);
  useEffect(() => { api("/api/model-info").then((r) => r.json()).then(setInfo).catch(() => {}); }, []);
  return (
    <>
      <header className="bar"><div className="bar-in">
        <h1 className="brand">AI Otoscope<small>Ear Disease Detection System</small></h1>
        <nav className="nav" aria-label="Main">
          {[["examine", "Examine"], ["history", "History"], ["about", "About the model"]].map(([k, l]) =>
            <button key={k} aria-current={tab === k ? "page" : undefined} onClick={() => setTab(k)}>{l}</button>)}
        </nav>
      </div></header>
      <div className="banner"><div>Screening and educational aid only. Results are not a diagnosis and do not replace an examination by a qualified ENT specialist.</div></div>
      <main>
        {tab === "examine" && <Examine info={info} />}
        {tab === "history" && <History />}
        {tab === "about" && <About info={info} />}
      </main>
    </>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
