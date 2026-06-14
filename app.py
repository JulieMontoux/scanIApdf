#!/usr/bin/env python3
"""
Web interface for AI PDF scanner.
Usage: python app.py  →  http://localhost:5000
"""

import json
import queue
import statistics
import tempfile
import threading
import uuid
from pathlib import Path

from flask import Flask, Response, redirect, request, send_file, stream_with_context

import scanner as _scanner
from scanner import (
    CHUNK_WORDS, MAX_CHUNKS, PARALLEL_CHUNKS, HUMANIZE_THRESHOLD,
    chunk_text, extract_text, generate_report,
    humanize_all_flagged, score_color, statistical_analysis, verdict,
    detect_models,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

JOBS: dict[str, dict] = {}

# Detect best models once at startup
_scanner.MODELS = detect_models()


# ---------------------------------------------------------------------------
# Background scan  (parallel chunks via scanner.analyze_chunks_parallel)
# ---------------------------------------------------------------------------

def run_scan(job_id: str, pdf_path: Path, max_chunks: int) -> None:
    q = JOBS[job_id]["queue"]

    def push(event: str, **data):
        q.put(json.dumps({"event": event, **data}))

    try:
        push("log", msg="Extraction du texte PDF…")
        text = extract_text(pdf_path)
        if not text.strip():
            push("error", msg="Impossible d'extraire du texte (PDF image ?)"); return

        word_count = len(text.split())
        push("log", msg=f"Extrait : {word_count:,} mots")

        push("log", msg="Analyse statistique…")
        stats = statistical_analysis(text)
        stats["_word_count"] = word_count

        chunks = chunk_text(text, CHUNK_WORDS)
        n = min(len(chunks), max_chunks)
        push("log", msg=f"{len(chunks)} sections — {n} analysées · {PARALLEL_CHUNKS} en parallèle")
        push("total", n=n)

        # Progress callback (called from worker threads — queue is thread-safe)
        def on_chunk(idx: int, score, pct: int):
            push("chunk", idx=idx, score=score, pct=pct,
                 flagged=bool(score is not None and score >= HUMANIZE_THRESHOLD))
            if score is not None:
                push("log", msg=f"Section {idx+1} → {score}%")

        chunks_results = _scanner.analyze_chunks_parallel(chunks[:n], progress_cb=on_chunk)

        # Humanize all flagged sections
        n_flagged = sum(1 for r in chunks_results
                        if (r.get("final_score") or 0) >= HUMANIZE_THRESHOLD)
        full_humanized = ""
        if n_flagged:
            push("log", msg=f"Humanisation de {n_flagged} section(s) suspecte(s)…")
            push("humanizing", n=n_flagged)

            def on_humanize(idx, total, done):
                if idx >= 0:
                    push("log", msg=f"Humanisation section {done+1}/{total}…")

            full_humanized = humanize_all_flagged(chunks_results, progress_cb=on_humanize)

        push("log", msg="Génération du rapport HTML…")
        output_path = pdf_path.with_suffix(".rapport.html")
        generate_report(pdf_path, chunks_results, stats, output_path,
                        full_humanized=full_humanized)

        final_scores = [r["final_score"] for r in chunks_results if r["final_score"] is not None]
        if final_scores:
            stat_sig = (stats.get("burstiness_score", 50) + stats.get("phrase_score", 50)) / 2
            overall  = round(statistics.mean(final_scores) * 0.80 + stat_sig * 0.20)
        else:
            overall = None

        JOBS[job_id]["report_path"] = str(output_path)
        JOBS[job_id]["overall"]     = overall
        push("done", overall=overall, verdict=verdict(overall), color=score_color(overall))

    except Exception as exc:
        push("error", msg=str(exc))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    m   = _scanner.MODELS
    ens = " + ".join(_scanner.ENSEMBLE_MODELS) if _scanner.ENSEMBLE_MODELS else m.get('detect','?')
    models_line = f"détection: [{ens}] · humanisation: {m.get('humanize','?')}"
    return INDEX_HTML.replace("__MODELS__", models_line)


@app.route("/scan", methods=["POST"])
def scan():
    f = request.files.get("pdf")
    if not f or not f.filename.lower().endswith((".pdf", ".docx")):
        return "Fichier PDF ou DOCX requis", 400

    max_chunks = max(1, min(int(request.form.get("chunks", 15)), 50))

    tmp_dir  = Path(tempfile.mkdtemp())
    pdf_path = tmp_dir / f.filename
    f.save(str(pdf_path))

    job_id = str(uuid.uuid4())[:8]
    JOBS[job_id] = {
        "queue":       queue.Queue(),
        "report_path": None,
        "overall":     None,
    }

    threading.Thread(target=run_scan, args=(job_id, pdf_path, max_chunks), daemon=True).start()
    return redirect(f"/progress/{job_id}")


@app.route("/progress/<job_id>")
def progress_page(job_id: str):
    if job_id not in JOBS:
        return "Job introuvable", 404
    return PROGRESS_HTML.replace("__JOB_ID__", job_id)


@app.route("/stream/<job_id>")
def stream(job_id: str):
    if job_id not in JOBS:
        return "Job introuvable", 404

    @stream_with_context
    def gen():
        q = JOBS[job_id]["queue"]
        while True:
            try:
                msg = q.get(timeout=60)
                yield f"data: {msg}\n\n"
                if json.loads(msg).get("event") in ("done", "error"):
                    break
            except queue.Empty:
                yield 'data: {"event":"ping"}\n\n'

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/report/<job_id>")
def report(job_id: str):
    job = JOBS.get(job_id)
    if not job or not job["report_path"]:
        return "Rapport non disponible", 404
    return send_file(job["report_path"], mimetype="text/html")


# ---------------------------------------------------------------------------
# Embedded HTML
# ---------------------------------------------------------------------------

INDEX_HTML = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scanner IA — PDF Académiques</title>
<style>
  :root{--bg:#0d0d0d;--surf:#181818;--surf2:#202020;--border:#2a2a2a;
        --text:#e2e2e2;--muted:#666;--red:#ef4444;--yellow:#f59e0b;--green:#22c55e;--blue:#3b82f6}
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:ui-monospace,'Cascadia Code',monospace;background:var(--bg);color:var(--text);
       min-height:100vh;display:flex;align-items:center;justify-content:center;padding:2rem}
  .card{background:var(--surf);border:1px solid var(--border);border-radius:14px;
        padding:2.5rem;width:100%;max-width:520px}
  h1{font-size:1.25rem;font-weight:700;letter-spacing:.06em;margin-bottom:.3rem}
  .subtitle{color:var(--muted);font-size:.8rem;margin-bottom:.4rem}
  .models-line{color:#444;font-size:.7rem;margin-bottom:1.6rem}
  .drop-zone{border:2px dashed var(--border);border-radius:10px;padding:2.5rem 1.5rem;
             text-align:center;cursor:pointer;transition:.2s;margin-bottom:1.5rem;position:relative}
  .drop-zone:hover,.drop-zone.over{border-color:var(--blue);background:#0d1521}
  .drop-zone input[type=file]{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%}
  .drop-icon{font-size:2.5rem;margin-bottom:.6rem}
  .drop-label{color:var(--muted);font-size:.85rem}
  .drop-label strong{color:var(--text)}
  .file-name{margin-top:.5rem;color:var(--blue);font-size:.8rem;min-height:1.2em}
  label.field-label{display:block;font-size:.75rem;color:var(--muted);margin-bottom:.4rem}
  .range-row{display:flex;align-items:center;gap:.8rem;margin-bottom:1.5rem}
  input[type=range]{flex:1;accent-color:var(--blue)}
  .range-val{font-size:1rem;font-weight:700;min-width:2ch;text-align:right}
  .perf-hint{font-size:.7rem;color:#444;margin-bottom:1.2rem;margin-top:-.8rem}
  button[type=submit]{width:100%;background:var(--blue);color:#fff;border:none;border-radius:8px;
                      padding:.85rem;font-family:inherit;font-size:.95rem;font-weight:600;
                      cursor:pointer;letter-spacing:.05em;transition:.15s}
  button[type=submit]:hover{background:#2563eb}
  button[type=submit]:disabled{background:#333;color:#666;cursor:not-allowed}
  .warning{margin-top:1.5rem;border-top:1px solid var(--border);padding-top:1rem;
            color:var(--muted);font-size:.72rem;line-height:1.6}
  .warning strong{color:var(--yellow)}
</style>
</head>
<body>
<div class="card">
  <h1>SCANNER IA</h1>
  <p class="subtitle">Détection de contenu généré par IA dans les PDF académiques</p>
  <p class="models-line">Modèles actifs : __MODELS__</p>

  <form method="POST" action="/scan" enctype="multipart/form-data" id="frm">
    <div class="drop-zone" id="dz">
      <input type="file" name="pdf" accept=".pdf,.docx" id="file-input" required>
      <div class="drop-icon">📄</div>
      <div class="drop-label"><strong>Déposez un PDF ou DOCX</strong> ou cliquez pour parcourir</div>
      <div class="file-name" id="fname"></div>
    </div>

    <label class="field-label">Sections analysées</label>
    <div class="range-row">
      <input type="range" name="chunks" min="2" max="50" value="15" id="slider"
             oninput="document.getElementById('sval').textContent=this.value">
      <span class="range-val" id="sval">15</span>
    </div>
    <p class="perf-hint">2 sections en parallèle · ~30s/section · 15 sections ≈ 4 min</p>

    <button type="submit" id="btn">ANALYSER</button>
  </form>

  <div class="warning">
    <strong>⚠ Outil indicatif</strong> — Précision ~70-80%. Ne pas utiliser comme preuve unique.
    Ollama doit tourner sur localhost:11434.
    Humanisation disponible section par section dans le rapport.
  </div>
</div>
<script>
const fi=document.getElementById('file-input');
const dz=document.getElementById('dz');
fi.addEventListener('change',()=>document.getElementById('fname').textContent=fi.files[0]?.name||'');
['dragover','dragenter'].forEach(e=>dz.addEventListener(e,ev=>{ev.preventDefault();dz.classList.add('over')}));
['dragleave','drop'].forEach(e=>dz.addEventListener(e,()=>dz.classList.remove('over')));
document.getElementById('frm').addEventListener('submit',()=>{
  const btn=document.getElementById('btn');btn.disabled=true;btn.textContent='Envoi…';
});
</script>
</body>
</html>"""

# ---------------------------------------------------------------------------

PROGRESS_HTML = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Analyse en cours…</title>
<style>
  :root{--bg:#0d0d0d;--surf:#181818;--surf2:#202020;--border:#2a2a2a;
        --text:#e2e2e2;--muted:#666;--red:#ef4444;--yellow:#f59e0b;--green:#22c55e;--blue:#3b82f6}
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:ui-monospace,'Cascadia Code',monospace;background:var(--bg);color:var(--text);
       min-height:100vh;display:flex;align-items:center;justify-content:center;padding:2rem}
  .card{background:var(--surf);border:1px solid var(--border);border-radius:14px;
        padding:2.5rem;width:100%;max-width:620px}
  h1{font-size:1.1rem;font-weight:700;letter-spacing:.06em;margin-bottom:1.5rem}
  .bar-wrap{background:var(--surf2);border-radius:999px;height:8px;overflow:hidden;margin-bottom:.4rem}
  .bar-fill{height:100%;background:var(--blue);border-radius:999px;transition:width .5s;width:0}
  .pct{font-size:.75rem;color:var(--muted);text-align:right;margin-bottom:1.2rem}
  .chunks-grid{display:grid;gap:.35rem;margin-bottom:1.2rem;max-height:260px;overflow-y:auto}
  .chunk-row{display:flex;align-items:center;gap:.8rem;font-size:.8rem;
             background:var(--surf2);border-radius:6px;padding:.45rem .8rem;
             border-left:3px solid transparent;transition:border-color .3s}
  .chunk-row.pending{color:var(--muted)}
  .chunk-row.running{border-left-color:#3b82f6}
  .chunk-row.done{border-left-color:var(--green)}
  .chunk-idx{min-width:72px;color:var(--muted);font-size:.75rem}
  .chunk-score{font-weight:700;min-width:52px}
  .flag{font-size:.7rem;color:#4ade80}
  .log-box{background:var(--surf2);border:1px solid var(--border);border-radius:8px;
            padding:.8rem 1rem;height:120px;overflow-y:auto;font-size:.72rem;
            color:var(--muted);line-height:1.6}
  .result{text-align:center;padding:1.5rem 0;display:none}
  .result-score{font-size:4rem;font-weight:700;line-height:1}
  .result-verdict{font-size:1rem;font-weight:600;margin:.5rem 0 1.2rem}
  .btn-report{display:inline-block;background:var(--blue);color:#fff;border-radius:8px;
              padding:.7rem 1.5rem;text-decoration:none;font-size:.9rem;font-weight:600}
  .btn-back{display:inline-block;margin-left:.8rem;color:var(--muted);text-decoration:none;font-size:.85rem}
  .spinner{display:inline-block;width:10px;height:10px;border:2px solid var(--border);
           border-top-color:var(--blue);border-radius:50%;animation:spin .7s linear infinite;
           margin-right:.5rem;vertical-align:middle}
  @keyframes spin{to{transform:rotate(360deg)}}
</style>
</head>
<body>
<div class="card">
  <h1><span class="spinner"></span>Analyse en cours</h1>
  <div class="bar-wrap"><div class="bar-fill" id="bar"></div></div>
  <div class="pct" id="pct">0%</div>
  <div class="chunks-grid" id="grid"></div>
  <div class="log-box" id="log"></div>
  <div class="result" id="result">
    <div class="result-score" id="res-score"></div>
    <div style="font-size:.8rem;color:var(--muted)">probabilité IA</div>
    <div class="result-verdict" id="res-verdict"></div>
    <a id="btn-report" class="btn-report" href="#">Voir le rapport complet</a>
    <a href="/" class="btn-back">← Nouveau scan</a>
  </div>
</div>

<script>
const JOB='__JOB_ID__';
const bar=document.getElementById('bar');
const pct=document.getElementById('pct');
const grid=document.getElementById('grid');
const log=document.getElementById('log');
const rows={};
let total=0;

function addLog(msg){
  const d=document.createElement('div');d.textContent='› '+msg;
  log.appendChild(d);log.scrollTop=log.scrollHeight;
}
function colorFor(s){
  if(s==null)return'#888';
  return s>=65?'#ef4444':s>=35?'#f59e0b':'#22c55e';
}

const es=new EventSource('/stream/'+JOB);
es.onmessage=e=>{
  const d=JSON.parse(e.data);
  if(d.event==='ping')return;

  if(d.event==='log') addLog(d.msg);

  if(d.event==='total'){
    total=d.n;
    for(let i=0;i<total;i++){
      const r=document.createElement('div');
      r.className='chunk-row pending';r.id='row-'+i;
      r.innerHTML=`<span class="chunk-idx">Section ${i+1}</span><span class="chunk-score" style="color:#555">—</span>`;
      grid.appendChild(r);rows[i]=r;
    }
  }

  if(d.event==='chunk'){
    const r=rows[d.idx];
    const c=colorFor(d.score);
    const lbl=d.score!=null?d.score+'% IA':'?';
    const flag=d.flagged?`<span class="flag">✦ humanisable</span>`:'';
    r.className='chunk-row done';r.style.borderLeftColor=c;
    r.innerHTML=`<span class="chunk-idx">Section ${d.idx+1}</span><span class="chunk-score" style="color:${c}">${lbl}</span>${flag}`;
    bar.style.width=d.pct+'%';pct.textContent=d.pct+'%';
  }

  if(d.event==='humanizing'){
    bar.style.width='100%';pct.textContent='100% — humanisation en cours…';
    document.querySelector('h1').textContent='Humanisation en cours…';
  }

  if(d.event==='done'){
    bar.style.width='100%';pct.textContent='100%';
    es.close();
    document.querySelector('.spinner').style.display='none';
    document.querySelector('h1').textContent='Analyse terminée';
    const res=document.getElementById('result');
    const c=colorFor(d.overall);
    document.getElementById('res-score').textContent=(d.overall??'?')+'%';
    document.getElementById('res-score').style.color=c;
    document.getElementById('res-verdict').textContent=d.verdict;
    document.getElementById('res-verdict').style.color=c;
    document.getElementById('btn-report').href='/report/'+JOB;
    res.style.display='block';
  }

  if(d.event==='error'){addLog('ERREUR: '+d.msg);es.close();}
};
es.onerror=()=>addLog('Connexion interrompue.');
</script>
</body>
</html>"""

# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ens = " + ".join(_scanner.ENSEMBLE_MODELS) if _scanner.ENSEMBLE_MODELS else _scanner.MODELS.get('detect','?')
    print(f"\nScanner IA — Interface web")
    print(f"Détection : ensemble [{ens}]")
    print(f"Humanise  : {_scanner.MODELS.get('humanize')}")
    print(f"Parallèle : {PARALLEL_CHUNKS} chunks × {len(_scanner.ENSEMBLE_MODELS)} modèles")
    print(f"\nOuvre : http://localhost:5001\n")
    app.run(debug=False, host="0.0.0.0", port=5001, threaded=True)
