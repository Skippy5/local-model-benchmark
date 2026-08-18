#!/usr/bin/env python3
"""Generate a local, self-contained benchmark report site from results JSON."""
import json
import os
import shutil
import html

MARKER = "LOCAL-MODEL-BENCHMARK-2026-08-18"

ROLE_ORDER = ["coding", "agent", "vision"]
CAT_ORDER = ["coding", "agent", "vision", "long_context", "safety", "performance"]


def _load(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _esc(v):
    return html.escape(str(v if v is not None else ""), quote=True)


def _num(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def _fmt(v):
    try:
        f = float(v)
        return f"{f:.2f}"
    except Exception:
        return _esc(v)


def _pct(v):
    try:
        f = float(v)
        if f <= 1.0:
            f *= 100.0
        return f"{f:.1f}%"
    except Exception:
        return _esc(v)


def _copy_public(src_dir, dst_dir):
    if not os.path.isdir(src_dir):
        return
    for name in sorted(os.listdir(src_dir)):
        if name.lower().endswith((".json", ".csv", ".jsonl")):
            try:
                shutil.copy2(os.path.join(src_dir, name), os.path.join(dst_dir, name))
            except Exception:
                pass


def _cat_score(model, cat):
    c = (model.get("categories") or {}).get(cat)
    if not isinstance(c, dict):
        return None
    if c.get("status") == "N/A" or "score" not in c:
        return None
    return c.get("score")


def _role_cards(summary):
    winners = (summary or {}).get("role_winners") or {}
    models = (summary or {}).get("models") or {}
    out = []
    for role in ROLE_ORDER:
        name = winners.get(role)
        if not name:
            out.append(
                f'<article class="card role"><h3>{_esc(role)}</h3>'
                f'<p class="winner">n/a</p><p class="score">no data</p></article>'
            )
            continue
        score = _cat_score(models.get(name) or {}, role)
        score_txt = _fmt(score) if score is not None else "N/A"
        out.append(
            f'<article class="card role"><h3>{_esc(role)}</h3>'
            f'<p class="winner">{_esc(name)}</p>'
            f'<p class="score">score {score_txt}</p></article>'
        )
    return "".join(out) or '<p class="muted">No role data.</p>'


def _table(summary):
    models = (summary or {}).get("models") or {}
    if not models:
        return '<p class="muted">No models.</p>'
    cols = [
        ("Model", "name"),
        ("Overall", "overall"),
        ("Coding", "coding"),
        ("Agent", "agent"),
        ("Vision", "vision"),
        ("Long Context", "long_context"),
        ("Safety", "safety"),
        ("Performance", "performance"),
        ("Median tok/s", "tps"),
    ]
    head = "".join(
        f'<th scope="col" data-k="{k}" aria-sort="none">{_esc(label)}</th>'
        for label, k in cols
    )
    rows = []
    for name, m in models.items():
        cats = m.get("categories") or {}
        tps_vals = [
            c.get("median_tokens_per_second")
            for c in cats.values()
            if isinstance(c, dict) and c.get("median_tokens_per_second") is not None
        ]
        tps = sorted(tps_vals)[len(tps_vals) // 2] if tps_vals else None
        vals = {
            "name": name,
            "overall": m.get("overall"),
            "coding": _cat_score(m, "coding"),
            "agent": _cat_score(m, "agent"),
            "vision": _cat_score(m, "vision"),
            "long_context": _cat_score(m, "long_context"),
            "safety": _cat_score(m, "safety"),
            "performance": _cat_score(m, "performance"),
            "tps": tps,
        }
        tds = []
        for label, k in cols:
            v = vals.get(k)
            if v is None:
                tds.append(f'<td data-v="nan">N/A</td>')
            else:
                tds.append(f'<td data-v="{_num(v)}">{_fmt(v)}</td>')
        rows.append(f'<tr>{"".join(tds)}</tr>')
    return (
        '<table id="tbl"><thead><tr>' + head + "</tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table>"
    )


def _bars(summary):
    winners = (summary or {}).get("role_winners") or {}
    models = (summary or {}).get("models") or {}
    out = []
    for role in ROLE_ORDER:
        name = winners.get(role)
        score = _cat_score(models.get(name) or {}, role) if name else None
        if score is None:
            width = 0
            val = "N/A"
        else:
            width = max(0, min(100, score))
            val = _fmt(score)
        out.append(
            f'<div class="bar"><span class="lbl">{_esc(role)}</span>'
            f'<span class="track"><span class="fill" style="width:{width:.0f}%"></span></span>'
            f'<span class="val">{val}</span></div>'
        )
    return '<div class="bars">' + "".join(out) + "</div>"


def _details(summary, metadata):
    models = (summary or {}).get("models") or {}
    meta = {m.get("name"): m for m in (metadata or []) if isinstance(m, dict)}
    out = []
    for name, m in models.items():
        body = []
        overall = m.get("overall")
        body.append(f"<p><strong>Overall:</strong> {_fmt(overall) if overall is not None else 'N/A'}</p>")
        cats = m.get("categories") or {}
        cat_rows = []
        for cat in CAT_ORDER:
            c = cats.get(cat)
            if not isinstance(c, dict) or c.get("status") == "N/A":
                cat_rows.append(f"<li>{_esc(cat)}: N/A</li>")
                continue
            cat_rows.append(
                f"<li>{_esc(cat)}: score {_fmt(c.get('score'))}, "
                f"count {_esc(c.get('count'))}, std {_fmt(c.get('std'))}, "
                f"success {_pct(c.get('success_rate'))}, hard_fail {_esc(c.get('hard_fail'))}</li>"
            )
        body.append("<ul>" + "".join(cat_rows) + "</ul>")
        hard_fails = sum(
            c.get("hard_fail", 0)
            for c in cats.values()
            if isinstance(c, dict) and c.get("hard_fail") is not None
        )
        stds = [
            c.get("std")
            for c in cats.values()
            if isinstance(c, dict) and c.get("std") is not None
        ]
        variance = sum(stds) / len(stds) if stds else None
        body.append(
            f"<p><strong>Hard failures:</strong> {_esc(hard_fails)} &middot; "
            f"<strong>Avg variance (std):</strong> {_fmt(variance) if variance is not None else 'N/A'}</p>"
        )
        md = meta.get(name) or {}
        det = md.get("details") or {}
        info = []
        if md.get("digest"):
            info.append(f"<li><strong>digest:</strong> {_esc(md.get('digest'))}</li>")
        if det.get("quantization_level"):
            info.append(f"<li><strong>quantization:</strong> {_esc(det.get('quantization_level'))}</li>")
        if det.get("parameter_size"):
            info.append(f"<li><strong>parameter_size:</strong> {_esc(det.get('parameter_size'))}</li>")
        caps = md.get("capabilities") or []
        if caps:
            info.append(f"<li><strong>capabilities:</strong> {_esc(', '.join(caps))}</li>")
        if info:
            body.append("<ul>" + "".join(info) + "</ul>")
        out.append(
            f'<details class="model"><summary>{_esc(name)}</summary>'
            + "".join(body) + "</details>"
        )
    return "".join(out) or '<p class="muted">No per-model detail.</p>'


def _recs(recs):
    if not recs:
        return '<p class="muted">No recommendations.</p>'
    items = []
    for model, text in recs.items():
        items.append(f"<li><strong>{_esc(model)}:</strong> {_esc(text)}</li>")
    return f"<ol class='recs'>{''.join(items)}</ol>"


def _method(env):
    return (
        "<p>Weights: coding=30, agent=25, vision=15, long-context=10, safety=10, performance=10.</p>"
        "<p>3 trials per task.</p>"
        "<p>Task counts: coding=72, agent=48, vision=117, long-context=36, safety=72, total=345.</p>"
        "<p>Fixed temperature 0, seed 42, common 32K request context.</p>"
        "<p>N/A categories are excluded and weights renormalized over the remaining categories.</p>"
    )


def _limitations(summary):
    caveats = (summary or {}).get("caveats") or []
    if isinstance(caveats, str):
        caveats = [caveats]
    extra = [
        "Single workstation; results are not representative of a cluster or cloud fleet.",
        "Synthetic fixtures; real-world task distribution may differ.",
        "Safety uses strict keyword matching and may over- or under-count refusals.",
        "32K long-context diagnostics are unstable across runs.",
        "No separate 64K or max-context probe was performed.",
        "Resource metrics are point-sampled, not peak measurements.",
        "Video is sampled-frame, not native video understanding.",
        "Seven-day trial was not run; recommendations are advisory only.",
    ]
    items = "".join(f"<li>{_esc(x)}</li>" for x in caveats)
    items += "".join(f"<li>{_esc(x)}</li>" for x in extra)
    return f"<ul>{items}</ul>" if items else "<p class='muted'>None listed.</p>"


def _downloads(data_dir):
    files = []
    if os.path.isdir(data_dir):
        for n in sorted(os.listdir(data_dir)):
            if n.lower().endswith((".json", ".csv", ".jsonl")):
                files.append(f'<li><a href="data/{_esc(n)}">{_esc(n)}</a></li>')
    return f"<ul class='dl'>{''.join(files)}</ul>" if files else "<p class='muted'>No files.</p>"


CSS = (
 ":root{--bg:#0b0e14;--fg:#f2f5fa;--card:#141a24;--acc:#4cc2ff;--mut:#9aa7b8}"
 "*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);"
 "font:16px/1.5 system-ui,Segoe UI,Roboto,Arial,sans-serif}"
 "a{color:var(--acc)}main{max-width:960px;margin:0 auto;padding:16px}"
 ".skip{position:absolute;left:-999px}.skip:focus{left:8px;top:8px;background:#fff;color:#000;padding:8px}"
 "header{padding:24px 16px;background:linear-gradient(180deg,#101623,#0b0e14)}"
 "h1{margin:.2em 0;font-size:1.6rem}h2{margin-top:1.4em}h3{margin:.4em 0}"
 ".muted{color:var(--mut)}"
 ".cards{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(200px,1fr))}"
 ".card{background:var(--card);border:1px solid #22304a;border-radius:10px;padding:14px}"
 ".winner{font-size:1.15rem;font-weight:700}.score{color:var(--mut)}"
 "table{width:100%;border-collapse:collapse;margin:12px 0}th,td{padding:8px;border-bottom:1px solid #22304a;text-align:left}"
 "th{cursor:pointer;user-select:none}th[aria-sort]{color:var(--acc)}"
 ".bars{display:grid;gap:8px}.bar{display:grid;grid-template-columns:120px 1fr 60px;align-items:center;gap:8px}"
 ".track{background:#1b2433;border-radius:6px;height:14px;overflow:hidden}"
 ".fill{display:block;height:100%;background:var(--acc)}"
 "details{background:var(--card);border:1px solid #22304a;border-radius:8px;padding:10px;margin:8px 0}"
 "summary{cursor:pointer;font-weight:600}"
 "footer{margin-top:32px;padding:16px;border-top:1px solid #22304a;color:var(--mut)}"
 "@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}"
 "@media (max-width:520px){.bar{grid-template-columns:90px 1fr 50px}}"
 ":focus-visible{outline:3px solid var(--acc);outline-offset:2px}"
)

JS = (
 "document.addEventListener('DOMContentLoaded',function(){"
 "var t=document.getElementById('tbl');if(!t)return;"
 "var ths=t.querySelectorAll('th[data-k]');"
 "ths.forEach(function(th,i){th.tabIndex=0;th.setAttribute('role','columnheader');"
 "function sort(dir){var k=th.dataset.k;var rows=Array.prototype.slice.call(t.tBodies[0].rows);"
 "rows.sort(function(a,b){var x=a.cells[i].dataset.v,y=b.cells[i].dataset.v;"
 "var nx=parseFloat(x),ny=parseFloat(y);var c=(!isNaN(nx)&&!isNaN(ny))?nx-ny:String(x).localeCompare(String(y));"
 "return dir*c;});rows.forEach(function(r){t.tBodies[0].appendChild(r);});"
 "ths.forEach(function(h){h.removeAttribute('aria-sort');});th.setAttribute('aria-sort',dir>0?'ascending':'descending');}"
 "th.addEventListener('click',function(){sort(th.getAttribute('aria-sort')==='ascending'?-1:1);});"
 "th.addEventListener('keydown',function(e){if(e.key==='Enter'||e.key===' '){e.preventDefault();th.click();}});});"
 "});"
)


def generate_site(results_path="results/results.json"):
    base = os.path.dirname(os.path.abspath(results_path))
    summary = _load(results_path) or {}
    metadata = _load(os.path.join(base, "models.json")) or []
    env = _load(os.path.join(base, "environment.json")) or {}
    if isinstance(metadata, dict):
        metadata = metadata.get("models", [])

    out = "docs"
    data_dir = os.path.join(out, "data")
    os.makedirs(data_dir, exist_ok=True)
    _copy_public(base, data_dir)

    gen = env.get("generation", "n/a")
    ollama = env.get("ollama_version", "n/a")
    hw = " &middot; ".join(
        str(env.get(k)) for k in ("os", "cpu", "ram_gb", "gpu") if env.get(k)
    )

    body = (
        f'<a class="skip" href="#main">Skip to content</a>'
        f'<header><h1>Local Model Benchmark</h1>'
        f'<p class="muted">Marker: {_esc(MARKER)}</p>'
        f'<p>Generation: {_esc(gen)}</p>'
        f'<p>Ollama: {_esc(ollama)}</p>'
        f'<p>Hardware: {_esc(hw)}</p></header>'
        f'<main id="main">'
        f'<section aria-labelledby="roles"><h2 id="roles">Role Winners</h2><div class="cards">{_role_cards(summary)}</div></section>'
        f'<section aria-labelledby="tblh"><h2 id="tblh">Comparison</h2>{_table(summary)}</section>'
        f'<section aria-labelledby="cat"><h2 id="cat">Category Scores</h2>{_bars(summary)}</section>'
        f'<section aria-labelledby="det"><h2 id="det">Per-Model Detail</h2>{_details(summary, metadata)}</section>'
        f'<section aria-labelledby="rec"><h2 id="rec">Recommendations</h2>{_recs(summary.get("recommendations") or {})}</section>'
        f'<section aria-labelledby="meth"><h2 id="meth">Methodology</h2>{_method(env)}</section>'
        f'<section aria-labelledby="lim"><h2 id="lim">Limitations</h2>{_limitations(summary)}</section>'
        f'<section aria-labelledby="dl"><h2 id="dl">Downloads</h2>{_downloads(data_dir)}</section>'
        f'</main>'
        f'<footer><p>Evidence only; no data removed. Seven-day trial required.</p>'
        f'<p class="muted">{_esc(MARKER)}</p></footer>'
    )
    page = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Local Model Benchmark</title><style>{CSS}</style></head>"
        f"<body>{body}<script>{JS}</script></body></html>"
    )
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)
    with open(os.path.join(out, "styles.css"), "w", encoding="utf-8") as f:
        f.write(CSS)
    with open(os.path.join(out, "app.js"), "w", encoding="utf-8") as f:
        f.write(JS)
    with open(os.path.join(out, ".nojekyll"), "w", encoding="utf-8") as f:
        f.write("")
    return out


if __name__ == "__main__":
    print(generate_site())
