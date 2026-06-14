#!/usr/bin/env python3
"""
AI Content Scanner for Academic PDFs
Usage: python scanner.py document.pdf [--output report.html] [--chunks 15]

Single merged LLM pass per chunk (3× faster than v1).
Parallel chunk processing via ThreadPoolExecutor.
Humanization on-demand (not automatic).
"""

import sys
import json
import re
import argparse
import statistics
import threading
import requests
import pdfplumber
import docx as python_docx
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OLLAMA_URL     = "http://localhost:11434/api/generate"
CHUNK_WORDS    = 500
MAX_CHUNKS     = 50
PROMPT_CHARS   = 2800
LLM_TIMEOUT    = 240
PARALLEL_CHUNKS = 2          # outer parallelism; each chunk calls all ensemble models
HUMANIZE_THRESHOLD = 60      # score >= this gets a humanize button

# Detection: ALL installed models from this list are used (scores averaged = ensemble)
DETECT_ENSEMBLE = ["qwen2.5:14b", "phi4", "gemma3:12b", "qwen2.5:7b",
                   "llama3.3:70b", "qwen2.5:32b", "mistral-large", "deepseek-r1:32b"]

# Humanization: single best available model
HUMANIZE_PRIORITY = ["qwen2.5:14b", "gemma3:12b", "phi4", "qwen2.5:7b",
                     "llama3.3:70b", "qwen2.5:32b", "mistral-large"]

MODELS: dict[str, str] = {}
ENSEMBLE_MODELS: list[str] = []  # populated at runtime with installed detect models


def detect_models() -> dict[str, str]:
    global ENSEMBLE_MODELS
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=5)
        models_data = resp.json().get("models", [])
        installed_full = {m["name"] for m in models_data}
        installed_bare = {m["name"].split(":")[0]: m["name"] for m in models_data}
    except Exception:
        installed_full, installed_bare = set(), {}

    def resolve_one(priority: list[str]) -> str:
        for candidate in priority:
            if candidate in installed_full:
                return candidate
            bare = candidate.split(":")[0]
            tag  = candidate.split(":")[1] if ":" in candidate else None
            if bare in installed_bare and tag is None:
                return installed_bare[bare]
        return priority[-1]

    # Build ensemble: every installed detect model (deduplicated, priority order)
    ensemble: list[str] = []
    for candidate in DETECT_ENSEMBLE:
        if candidate in installed_full:
            if candidate not in ensemble:
                ensemble.append(candidate)
        else:
            bare = candidate.split(":")[0]
            tag  = candidate.split(":")[1] if ":" in candidate else None
            if bare in installed_bare and tag is None:
                full = installed_bare[bare]
                if full not in ensemble:
                    ensemble.append(full)
    ENSEMBLE_MODELS = ensemble or [resolve_one(DETECT_ENSEMBLE)]

    return {
        "detect":   ENSEMBLE_MODELS[0],           # best model (for display)
        "humanize": resolve_one(HUMANIZE_PRIORITY),
    }


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
DETECT_PROMPT = """\
Tu es expert en détection de textes générés par IA dans le contexte académique.

Analyse cet extrait selon ces 3 dimensions simultanément :

STYLE — structure trop uniforme, transitions génériques ("De plus", "Par ailleurs", "Il convient de noter"), équilibre artificiel des arguments pro/contra, absence de voix personnelle ou d'opinions tranchées

LEXICAL — densité lexicale constante (faible burstiness), vocabulaire formel sans variation ni irrégularité, flux d'information trop prévisible, structures syntaxiques répétitives

ACADÉMIQUE — trop poli et structuré vs tâtonnements naturels humains, absence d'originalité dans le raisonnement, intégration trop linéaire des références

Texte :
{text}

Réponds UNIQUEMENT avec ce JSON exact (aucun autre texte) :
{{"style_score": <0-100>, "lexical_score": <0-100>, "academic_score": <0-100>, "global_score": <0-100>, "confidence": "<faible|moyenne|haute>", "indicators": ["<indicateur>", "<indicateur>", "<indicateur>"], "reasoning": "<2-3 phrases explicatives>"}}"""

HUMANIZE_PROMPT = """\
Tu es expert en réécriture de textes académiques. Réécris le texte suivant pour qu'il sonne authentiquement humain tout en conservant exactement le même sens, les mêmes arguments et le même niveau académique.

Techniques à appliquer :
- Varier la longueur des phrases (courtes et longues mélangées)
- Remplacer les transitions génériques par des formulations directes et variées
- Ajouter une légère voix personnelle ou opinion là où c'est naturel
- Briser l'équilibre parfait des arguments — un humain insiste sur ce qui l'intéresse
- Utiliser parfois des reformulations moins formelles ou une phrase elliptique

NE PAS : changer le sens, les faits, les chiffres, les références, ni inventer d'informations.

Texte :
{text}

Réponds UNIQUEMENT avec le texte réécrit. Aucun commentaire ni explication."""


# ---------------------------------------------------------------------------
# Text extraction (PDF + DOCX)
# ---------------------------------------------------------------------------
def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        doc   = python_docx.Document(str(path))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(parts).strip()
    # default: PDF
    parts = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                parts.append(t)
    return "\n\n".join(parts).strip()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def chunk_text(text: str, chunk_words: int = CHUNK_WORDS) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current, current_words = [], [], 0
    for para in paragraphs:
        wc = len(para.split())
        if current_words + wc > chunk_words and current:
            chunks.append("\n\n".join(current))
            current, current_words = [para], wc
        else:
            current.append(para)
            current_words += wc
    if current:
        chunks.append("\n\n".join(current))
    return chunks


# ---------------------------------------------------------------------------
# Statistical analysis
# ---------------------------------------------------------------------------
AI_PHRASES = [
    "il est important de noter", "il convient de souligner", "il faut noter que",
    "en conclusion", "en résumé", "pour conclure", "en définitive",
    "de plus", "par ailleurs", "en outre", "en effet", "ainsi",
    "néanmoins", "toutefois", "cependant", "d'une part", "d'autre part",
    "dans un premier temps", "dans un second temps", "premièrement", "deuxièmement",
    "it is important to note", "it should be noted", "furthermore", "moreover",
    "in conclusion", "to summarize", "on the other hand", "in addition",
    "however", "therefore", "as a result", "in summary",
]

def statistical_analysis(text: str) -> dict:
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip()) > 10]
    if len(sentences) < 5:
        return {"error": "not enough sentences"}
    lengths   = [len(s.split()) for s in sentences]
    mean_len  = statistics.mean(lengths)
    stdev     = statistics.stdev(lengths) if len(lengths) > 1 else 0.0
    cv        = stdev / mean_len if mean_len > 0 else 0.0
    if cv <= 0.20:
        burstiness_score = 85
    elif cv >= 0.60:
        burstiness_score = 15
    else:
        burstiness_score = int(85 - ((cv - 0.20) / 0.40) * 70)
    text_lower   = text.lower()
    phrase_count = sum(1 for ph in AI_PHRASES if ph in text_lower)
    phrase_score = min(100, phrase_count * 10)
    return {
        "burstiness_score":  burstiness_score,
        "phrase_score":      phrase_score,
        "cv":                round(cv, 3),
        "mean_sentence_len": round(mean_len, 1),
        "sentence_count":    len(sentences),
        "ai_phrase_hits":    phrase_count,
    }


# ---------------------------------------------------------------------------
# LLM calls
# ---------------------------------------------------------------------------
def _extract_json(raw: str) -> dict | None:
    start = raw.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(raw[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(raw[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _detect_one(text: str, model: str) -> dict | None:
    """Single LLM detection call for one model."""
    prompt = DETECT_PROMPT.format(text=text[:PROMPT_CHARS])
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": model, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.05, "num_predict": 300}},
            timeout=LLM_TIMEOUT,
        )
        resp.raise_for_status()
        return _extract_json(resp.json().get("response", ""))
    except Exception as e:
        print(f"    [!] detect/{model}: {e}", file=sys.stderr)
    return None


def detect_chunk(text: str) -> dict | None:
    """Ensemble detection: average scores across all installed detect models."""
    models  = ENSEMBLE_MODELS or [MODELS.get("detect", "phi4:latest")]
    results = [r for m in models if (r := _detect_one(text, m)) is not None]
    if not results:
        return None

    keys = ("style_score", "lexical_score", "academic_score", "global_score")
    out  = {}
    for k in keys:
        vals   = [r[k] for r in results if isinstance(r.get(k), (int, float))]
        out[k] = round(statistics.mean(vals)) if vals else None

    seen, all_ind = set(), []
    for r in results:
        for ind in r.get("indicators", []):
            if ind not in seen:
                seen.add(ind); all_ind.append(ind)
    out["indicators"] = all_ind[:10]
    out["reasoning"]  = " | ".join(r["reasoning"] for r in results if r.get("reasoning"))[:400]
    out["confidence"] = results[0].get("confidence", "moyenne")
    return out


def humanize_text(text: str) -> str | None:
    model  = MODELS.get("humanize", "phi4:latest")
    prompt = HUMANIZE_PROMPT.format(text=text[:3500])
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": model, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.75, "num_predict": 1200}},
            timeout=LLM_TIMEOUT,
        )
        resp.raise_for_status()
        result = resp.json().get("response", "").strip()
        return result or None
    except Exception as e:
        print(f"    [!] humanize/{model}: {e}", file=sys.stderr)
    return None


def humanize_all_flagged(
    chunks_results: list[dict],
    progress_cb=None,   # callable(idx, n_flagged, done) or None
) -> str:
    """Humanize all flagged chunks sequentially, return one concatenated text."""
    flagged = [(i, cr) for i, cr in enumerate(chunks_results)
               if (cr.get("final_score") or 0) >= HUMANIZE_THRESHOLD]
    if not flagged:
        return ""

    parts = []
    for done, (i, cr) in enumerate(flagged):
        if progress_cb:
            progress_cb(i, len(flagged), done)
        hw = humanize_text(cr["text"])
        parts.append(hw if hw else cr["text"])  # fallback to original on error

    if progress_cb:
        progress_cb(-1, len(flagged), len(flagged))
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Parallel chunk analysis
# ---------------------------------------------------------------------------
def analyze_chunks_parallel(
    chunks: list[str],
    progress_cb=None,    # callable(idx, score, pct) or None
) -> list[dict]:
    """Analyse chunks in parallel (PARALLEL_CHUNKS workers)."""
    n = len(chunks)
    results_map: dict[int, dict] = {}
    completed   = 0
    lock        = threading.Lock()

    def process(i: int, chunk: str) -> tuple[int, dict]:
        nonlocal completed
        d = detect_chunk(chunk)
        scores = [d[k] for k in ("style_score","lexical_score","academic_score","global_score")
                  if d and k in d and d[k] is not None]
        final = round(statistics.mean(scores)) if scores else None
        with lock:
            completed += 1
            pct = round(completed / n * 100)
        if progress_cb:
            progress_cb(i, final, pct)
        return i, {
            "preview":     chunk[:280].replace("<","&lt;").replace(">","&gt;") + "…",
            "detect":      d or {},
            "final_score": final,
            "indicators":  (d or {}).get("indicators", []),
            "text":        chunk,
        }

    with ThreadPoolExecutor(max_workers=PARALLEL_CHUNKS) as ex:
        futs = {ex.submit(process, i, c): i for i, c in enumerate(chunks)}
        for f in as_completed(futs):
            i, r = f.result()
            results_map[i] = r

    return [results_map[i] for i in range(n)]


# ---------------------------------------------------------------------------
# Score utilities
# ---------------------------------------------------------------------------
def score_color(score) -> str:
    if score is None: return "#888"
    score = int(score)
    if score >= 65:   return "#ef4444"
    if score >= 35:   return "#f59e0b"
    return "#22c55e"

def verdict(score) -> str:
    if score is None: return "INDÉTERMINÉ"
    score = int(score)
    if score >= 65:   return "PROBABLEMENT GÉNÉRÉ PAR IA"
    if score >= 35:   return "RÉSULTAT INCERTAIN"
    return "PROBABLEMENT RÉDIGÉ PAR UN HUMAIN"

def confidence_badge(score) -> str:
    if score is None: return ""
    score = int(score)
    if score >= 65 or score <= 35:
        return "<span class='badge high-conf'>Signal clair</span>"
    return "<span class='badge low-conf'>Zone grise</span>"


# ---------------------------------------------------------------------------
# HTML report templates
# ---------------------------------------------------------------------------
CHUNK_CARD_TPL = """\
<details class="chunk-card">
  <summary>
    <span class="chunk-label">Section {idx}</span>
    <span class="chunk-score" style="color:{color}">{score_txt}%</span>
    <span class="chunk-preview">{preview}</span>
  </summary>
  <div class="chunk-body">
    <div class="sub-scores">
{sub_rows}
    </div>
    <div class="reasoning">{reasoning}</div>
{indicators_html}
  </div>
</details>
"""

SUB_ROW_TPL = """\
      <div class="sub-row">
        <span class="sub-lbl">{label}</span>
        <div class="sub-bar"><div class="bar-fill" style="width:{score}%;background:{color}"></div></div>
        <span class="sub-val" style="color:{color}">{score}%</span>
      </div>"""

HTML_TPL = """\
<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rapport IA — {filename}</title>
<style>
  :root{{--bg:#0d0d0d;--surf:#181818;--surf2:#202020;--border:#2a2a2a;
        --text:#e2e2e2;--muted:#777;--red:#ef4444;--yellow:#f59e0b;--green:#22c55e}}
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:ui-monospace,'Cascadia Code',monospace;background:var(--bg);
        color:var(--text);max-width:960px;margin:0 auto;padding:2rem 1.5rem}}
  h1{{font-size:1.4rem;font-weight:600;letter-spacing:.05em}}
  h2{{font-size:1rem;color:var(--muted);font-weight:400;margin-bottom:1rem}}
  .meta{{color:var(--muted);font-size:.8rem;margin:.4rem 0 0}}
  .hero{{text-align:center;padding:2.5rem 1rem 2rem;
         border-bottom:1px solid var(--border);margin-bottom:2rem}}
  .hero-score{{font-size:5.5rem;font-weight:700;line-height:1}}
  .hero-label{{font-size:.8rem;color:var(--muted);margin-top:.3rem}}
  .verdict{{font-size:1.2rem;font-weight:600;margin-top:.8rem}}
  .badge{{display:inline-block;font-size:.7rem;padding:2px 8px;border-radius:999px;
          margin-left:.5rem;vertical-align:middle}}
  .high-conf{{background:#1a3a1a;color:var(--green);border:1px solid var(--green)}}
  .low-conf{{background:#3a3000;color:var(--yellow);border:1px solid var(--yellow)}}
  .section{{background:var(--surf);border:1px solid var(--border);
            border-radius:10px;padding:1.5rem;margin:1.2rem 0}}
  .stats-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
               gap:1rem;margin-top:.8rem}}
  .stat-box{{background:var(--surf2);border-radius:8px;padding:1rem;text-align:center}}
  .stat-val{{font-size:1.6rem;font-weight:700}}
  .stat-lbl{{font-size:.7rem;color:var(--muted);margin-top:.2rem}}
  .stat-bar{{height:6px;background:var(--border);border-radius:3px;margin-top:.4rem}}
  .stat-bar-fill{{height:100%;border-radius:3px}}
  .chunk-card{{background:var(--surf2);border:1px solid var(--border);
               border-radius:8px;margin:.5rem 0;overflow:hidden}}
  .chunk-card>summary{{display:flex;align-items:center;gap:.8rem;padding:.8rem 1rem;
                        cursor:pointer;user-select:none;list-style:none}}
  .chunk-card>summary:hover{{background:#1f1f1f}}
  .chunk-label{{font-size:.75rem;color:var(--muted);min-width:65px}}
  .chunk-score{{font-size:1.1rem;font-weight:700;min-width:44px;text-align:right}}
  .chunk-preview{{flex:1;font-size:.75rem;color:var(--muted);
                  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
  .chunk-body{{padding:1rem;border-top:1px solid var(--border)}}
  .sub-scores{{display:flex;flex-direction:column;gap:.4rem;margin-bottom:.8rem}}
  .sub-row{{display:grid;grid-template-columns:90px 1fr 44px;gap:.6rem;align-items:center;font-size:.8rem}}
  .sub-lbl{{color:var(--muted)}}
  .sub-bar{{height:5px;background:var(--border);border-radius:3px;overflow:hidden}}
  .bar-fill{{height:100%;border-radius:3px}}
  .sub-val{{text-align:right;font-weight:700}}
  .reasoning{{font-size:.8rem;color:#aaa;line-height:1.6;margin-bottom:.6rem}}
  .indicators{{margin-top:.5rem}}
  .ind-tag{{display:inline-block;background:#1a1a1a;border:1px solid var(--border);
            border-radius:4px;padding:2px 8px;margin:2px;font-size:.72rem;color:#bbb}}
  /* Humanized full block */
  .humanized-section{{background:#0a140a;border:1px solid #1a4a1a;
                      border-radius:10px;padding:1.5rem;margin:1.2rem 0}}
  .humanized-section h2{{color:#4ade80}}
  .humanized-meta{{font-size:.75rem;color:#2a7a2a;margin-bottom:1rem}}
  .humanized-scroll{{max-height:520px;overflow-y:auto;background:#0d1a0d;
                     border:1px solid #1a3a1a;border-radius:8px;padding:1.2rem;
                     font-size:.84rem;line-height:1.8;color:#d4f7d4;white-space:pre-wrap;
                     margin-bottom:.8rem}}
  .copy-all-btn{{background:#1a3a1a;border:1px solid #2d6b2d;color:#4ade80;
                 padding:.5rem 1.2rem;border-radius:6px;font-size:.82rem;
                 cursor:pointer;font-family:inherit;transition:.15s}}
  .copy-all-btn:hover{{background:#22522a}}
  .disclaimer{{background:#1a1500;border:1px solid #4a3800;border-radius:8px;
               padding:1rem 1.2rem;margin-top:2rem;color:#bbb;font-size:.8rem;line-height:1.6}}
  .disclaimer strong{{color:var(--yellow)}}
</style>
</head>
<body>
<div class="hero">
  <h1>Rapport de détection IA</h1>
  <p class="meta">{filename} · {date} · {word_count} mots · {n_chunks} sections analysées</p>
  <div class="hero-score" style="color:{overall_color}">{overall_score}%</div>
  <div class="hero-label">probabilité de génération par IA</div>
  <div class="verdict" style="color:{overall_color}">{overall_verdict}{confidence_badge}</div>
</div>

<div class="section">
  <h2>Analyse statistique (sans IA)</h2>
  <div class="stats-grid">
    <div class="stat-box">
      <div class="stat-val" style="color:{burst_color}">{burstiness_score}%</div>
      <div class="stat-lbl">Uniformité des phrases</div>
      <div class="stat-bar"><div class="stat-bar-fill" style="width:{burstiness_score}%;background:{burst_color}"></div></div>
    </div>
    <div class="stat-box">
      <div class="stat-val" style="color:{phrase_color}">{phrase_score}%</div>
      <div class="stat-lbl">Formules IA détectées</div>
      <div class="stat-bar"><div class="stat-bar-fill" style="width:{phrase_score}%;background:{phrase_color}"></div></div>
    </div>
    <div class="stat-box"><div class="stat-val">{cv}</div><div class="stat-lbl">Variation phrases<br>(humain: 0.45–0.70)</div></div>
    <div class="stat-box"><div class="stat-val">{mean_len}</div><div class="stat-lbl">Mots/phrase (moy.)</div></div>
    <div class="stat-box"><div class="stat-val">{phrase_hits}</div><div class="stat-lbl">Occurrences formules IA</div></div>
    <div class="stat-box"><div class="stat-val">{sentence_count}</div><div class="stat-lbl">Phrases analysées</div></div>
  </div>
</div>

{humanized_section}

<div class="section">
  <h2>Analyse par section — passe unique (style · lexical · académique) · modèle: {detect_model}</h2>
  {chunk_cards}
</div>

<div class="disclaimer">
  <strong>⚠ Avertissement</strong> — Outil indicatif. Faux positifs/négatifs possibles.
  Score élevé = suspicion, pas certitude. Croiser avec entretien oral, brouillons, etc.<br>
  Modèles : {detect_model} (détection) · {humanize_model} (humanisation) · analyse statistique Python.
</div>

<script>
function copyAll() {{
  const el = document.getElementById('hw-full');
  navigator.clipboard.writeText(el.textContent).then(() => {{
    const btn = document.getElementById('copy-all-btn');
    btn.textContent = '✓ Copié !';
    setTimeout(() => btn.textContent = 'Copier tout', 2000);
  }});
}}
</script>
</body>
</html>
"""


def build_chunk_cards(chunks_results: list[dict]) -> str:
    cards = []
    for i, cr in enumerate(chunks_results):
        score     = cr["final_score"]
        color     = score_color(score)
        score_txt = str(score) if score is not None else "?"
        d         = cr.get("detect") or {}

        sub_rows = []
        for label, key in [("Style", "style_score"), ("Lexical", "lexical_score"), ("Académique", "academic_score")]:
            s = d.get(key) or 0
            sub_rows.append(SUB_ROW_TPL.format(label=label, score=s, color=score_color(s)))

        reasoning      = (d.get("reasoning") or "—")[:300]
        reasoning_html = reasoning.replace("<","&lt;").replace(">","&gt;")

        indicators_html = ""
        if cr.get("indicators"):
            tags = "".join(f"<span class='ind-tag'>{ind}</span>"
                           for ind in cr["indicators"][:10])
            indicators_html = f"<div class='indicators'>{tags}</div>"

        cards.append(CHUNK_CARD_TPL.format(
            idx=i + 1,
            color=color,
            score_txt=score_txt,
            preview=cr["preview"],
            sub_rows="\n".join(sub_rows),
            reasoning=reasoning_html,
            indicators_html=indicators_html,
        ))
    return "\n".join(cards)


def build_humanized_section(full_humanized: str, n_flagged: int,
                             n_total: int, model: str) -> str:
    if not full_humanized:
        return ""
    safe = (full_humanized
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;"))
    return f"""<div class="humanized-section">
  <h2>✦ Version humanisée complète</h2>
  <p class="humanized-meta">{n_flagged} section(s) suspecte(s) réécrites sur {n_total} analysées · modèle: {model}</p>
  <div class="humanized-scroll" id="hw-full">{safe}</div>
  <button class="copy-all-btn" id="copy-all-btn" onclick="copyAll()">Copier tout</button>
</div>"""


def generate_report(pdf_path: Path, chunks_results: list[dict],
                    stats: dict, output_path: Path,
                    full_humanized: str = "") -> None:
    scores = [r["final_score"] for r in chunks_results if r["final_score"] is not None]
    overall = round(statistics.mean(scores)) if scores else None
    if overall is not None and "burstiness_score" in stats:
        stat_sig = (stats["burstiness_score"] + stats["phrase_score"]) / 2
        overall  = round(overall * 0.80 + stat_sig * 0.20)

    n_flagged = sum(1 for r in chunks_results
                    if (r.get("final_score") or 0) >= HUMANIZE_THRESHOLD)
    hmodel    = MODELS.get("humanize", "phi4:latest")

    html = HTML_TPL.format(
        filename=pdf_path.name,
        date=datetime.now().strftime("%d/%m/%Y %H:%M"),
        word_count=stats.get("_word_count", "?"),
        n_chunks=len(chunks_results),
        overall_score=overall if overall is not None else "?",
        overall_color=score_color(overall),
        overall_verdict=verdict(overall),
        confidence_badge=confidence_badge(overall),
        burstiness_score=stats.get("burstiness_score", "?"),
        burst_color=score_color(stats.get("burstiness_score")),
        phrase_score=stats.get("phrase_score", "?"),
        phrase_color=score_color(stats.get("phrase_score")),
        cv=stats.get("cv", "?"),
        mean_len=stats.get("mean_sentence_len", "?"),
        sentence_count=stats.get("sentence_count", "?"),
        phrase_hits=stats.get("ai_phrase_hits", "?"),
        humanized_section=build_humanized_section(
            full_humanized, n_flagged, len(chunks_results), hmodel),
        chunk_cards=build_chunk_cards(chunks_results),
        detect_model=" + ".join(ENSEMBLE_MODELS) if ENSEMBLE_MODELS else MODELS.get("detect", "phi4:latest"),
        humanize_model=hmodel,
        job_id="",
    )
    output_path.write_text(html, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main (CLI)
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Scanner de détection IA pour PDF académiques")
    parser.add_argument("pdf")
    parser.add_argument("--output", "-o", default=None)
    parser.add_argument("--chunks", type=int, default=15,
                        help=f"Sections max (défaut: 15, max: {MAX_CHUNKS})")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        sys.exit(f"Fichier introuvable: {pdf_path}")

    output_path = Path(args.output) if args.output else pdf_path.with_suffix(".rapport.html")

    try:
        requests.get("http://localhost:11434/api/tags", timeout=5).raise_for_status()
    except Exception:
        sys.exit("Ollama non accessible. Lance `ollama serve` d'abord.")

    global MODELS
    MODELS = detect_models()
    ens_str = " + ".join(ENSEMBLE_MODELS) if ENSEMBLE_MODELS else MODELS['detect']
    print(f"\nDétection : ensemble [{ens_str}]")
    print(f"Humanise  : {MODELS['humanize']}")
    print(f"Parallèle : {PARALLEL_CHUNKS} chunks × {len(ENSEMBLE_MODELS)} modèles\n")
    print(f"Fichier  : {pdf_path.name}")

    text = extract_text(pdf_path)
    if not text.strip():
        sys.exit("Impossible d'extraire du texte (PDF image ?)")
    word_count = len(text.split())
    print(f"Extrait  : {word_count:,} mots")

    stats = statistical_analysis(text)
    stats["_word_count"] = word_count

    chunks = chunk_text(text)
    n = min(len(chunks), min(args.chunks, MAX_CHUNKS))
    print(f"Sections : {len(chunks)} créées, {n} analysées")
    print(f"Durée ~  : {n * 30 // PARALLEL_CHUNKS // 60}–{n * 50 // PARALLEL_CHUNKS // 60} min\n")
    print("-" * 50)

    def cli_progress(idx, score, pct):
        s = f"{score}%" if score is not None else "?"
        print(f"  [{pct:3d}%] Section {idx+1:2d} → {s}")

    chunks_results = analyze_chunks_parallel(chunks[:n], progress_cb=cli_progress)

    print("-" * 50)
    print("\nGénération du rapport…")
    generate_report(pdf_path, chunks_results, stats, output_path)

    final_scores = [r["final_score"] for r in chunks_results if r["final_score"] is not None]
    if final_scores:
        stat_sig = (stats.get("burstiness_score", 50) + stats.get("phrase_score", 50)) / 2
        overall  = round(statistics.mean(final_scores) * 0.80 + stat_sig * 0.20)
        print(f"\nScore final : {overall}%  →  {verdict(overall)}")
    print(f"Rapport     : {output_path}\n")


if __name__ == "__main__":
    main()
