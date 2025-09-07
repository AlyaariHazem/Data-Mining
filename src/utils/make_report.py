# -*- coding: utf-8 -*-
"""
Builds a single HTML report from artifacts in /reports
- Reads: naive_bayes.txt, decision_tree.txt, kmeans.txt (if present)
- Reads: apriori_rules.csv (shows top 15 by lift then confidence)
- Embeds EDA and model images found in /reports
Outputs: reports/summary.html
"""
import os, re, glob, html
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # repo root
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

def read_text(fp: Path):
    if fp.exists():
        return fp.read_text(encoding="utf-8", errors="ignore").strip()
    return "(not found)"

def metric_snippet(txt: str):
    # try to extract key numbers; fallback to raw
    acc = re.search(r"Accuracy[:=]\s*([0-9.]+)", txt)
    sil = re.search(r"Silhouette[:=]\s*([0-9.\-]+)", txt)
    parts = []
    if acc: parts.append(f"Accuracy: {acc.group(1)}")
    if sil: parts.append(f"Silhouette: {sil.group(1)}")
    if parts:
        return " • ".join(parts)
    return txt.splitlines()[0][:160] if txt else ""

def to_html_table(df: pd.DataFrame, max_rows=15):
    if df.empty:
        return "<p>(no rules)</p>"
    show = df.copy()
    # keep useful columns if present
    preferred = ["antecedents","consequents","support","confidence","lift"]
    cols = [c for c in preferred if c in show.columns] + [c for c in show.columns if c not in preferred]
    show = show[cols]
    # convert frozenset(...) to readable strings
    def fs2s(x):
        if isinstance(x, str): return x
        try:
            return ", ".join(sorted(list(x)))
        except Exception:
            return str(x)
    for c in ["antecedents","consequents"]:
        if c in show.columns:
            show[c] = show[c].map(fs2s)
    # sort & trim
    if "lift" in show.columns:
        show = show.sort_values(by=["lift","confidence","support"][:len([c for c in ["lift","confidence","support"] if c in show.columns])], ascending=False)
    show = show.head(max_rows).reset_index(drop=True)
    # format
    fmt = {"support":"{:.3f}".format, "confidence":"{:.3f}".format, "lift":"{:.3f}".format}
    for c,f in fmt.items():
        if c in show.columns:
            show[c] = show[c].map(lambda v: f(v) if pd.notna(v) else v)
    return show.to_html(index=False, escape=False)

def build():
    # 1) Read metrics
    nb_txt  = read_text(REPORTS / "naive_bayes.txt")
    dt_txt  = read_text(REPORTS / "decision_tree.txt")
    km_txt  = read_text(REPORTS / "kmeans.txt")

    # 2) Read rules
    rules_path = REPORTS / "apriori_rules.csv"
    rules_df = pd.read_csv(rules_path) if rules_path.exists() else pd.DataFrame()

    # 3) Collect images
    img_patterns = [
        "eda*.png",              # eda_age.png, eda_income.png, ...
        "*decision_tree*.png",   # decision_tree_tree.png
        "kmeans*.png",           # any kmeans plots
        "*.png",                 # fallback (dedup later)
    ]
    imgs = []
    seen = set()
    for pat in img_patterns:
        for p in sorted(REPORTS.glob(pat)):
            if p.name not in seen:
                imgs.append(p)
                seen.add(p.name)

    # 4) HTML
    html_parts = []
    html_parts.append("""
<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"/>
<title>Data Mining Starter — Summary Report</title>
<style>
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif; margin:24px; line-height:1.45;}
h1{margin:0 0 8px}
h2{margin:24px 0 12px}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:16px;margin:12px 0;box-shadow:0 1px 4px rgba(0,0,0,.04)}
pre{background:#0b1020;color:#e6edf3;padding:12px;border-radius:8px;overflow:auto}
.small{color:#666;font-size:12px}
.grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(280px,1fr))}
img{max-width:100%;height:auto;border-radius:10px;border:1px solid #eee}
table{border-collapse:collapse;width:100%}
th,td{border:1px solid #e5e7eb;padding:8px;text-align:left}
th{background:#f8fafc}
</style>
</head><body>
<h1>📊 Data Mining — Summary Report</h1>
<div class="small">Built from files in <code>reports/</code></div>
""")

    html_parts.append('<div class="card"><h2>Model Metrics (quick view)</h2><ul>')
    if dt_txt: html_parts.append(f"<li>Decision Tree — {html.escape(metric_snippet(dt_txt))}</li>")
    if nb_txt: html_parts.append(f"<li>Naive Bayes — {html.escape(metric_snippet(nb_txt))}</li>")
    if km_txt: html_parts.append(f"<li>KMeans — {html.escape(metric_snippet(km_txt))}</li>")
    html_parts.append("</ul></div>")

    if not rules_df.empty:
        html_parts.append('<div class="card"><h2>Top Association Rules</h2>')
        html_parts.append(to_html_table(rules_df, max_rows=15))
        html_parts.append("</div>")

    if imgs:
        html_parts.append('<div class="card"><h2>Visuals</h2><div class="grid">')
        for p in imgs:
            html_parts.append(f'<div><div class="small">{html.escape(p.name)}</div><img src="{html.escape(str(p.name))}" alt="{html.escape(p.name)}"/></div>')
        html_parts.append("</div></div>")

    # raw text blocks (optional)
    html_parts.append('<div class="card"><h2>Raw Metrics Files</h2>')
    for name, txt in [("decision_tree.txt", dt_txt), ("naive_bayes.txt", nb_txt), ("kmeans.txt", km_txt)]:
        if txt and txt != "(not found)":
            html_parts.append(f"<h3>{html.escape(name)}</h3><pre>{html.escape(txt)}</pre>")
    html_parts.append("</div>")

    html_parts.append("</body></html>")
    out = REPORTS / "summary.html"
    out.write_text("".join(html_parts), encoding="utf-8")
    print(f"✅ Wrote {out.relative_to(ROOT)}")

if __name__ == "__main__":
    build()
