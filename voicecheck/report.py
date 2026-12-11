"""Run summaries (JSON), a readable HTML report, and baseline-vs-candidate comparison."""
from __future__ import annotations

import html
import json
import statistics
from pathlib import Path

from .models import ScenarioResult


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return round(values[lo] + (values[hi] - values[lo]) * (k - lo), 1)


def summarize(results: list[ScenarioResult], meta: dict) -> dict:
    ttft = [t.ttft_ms for r in results for t in r.turns if t.ttft_ms is not None]
    stops = [t.stop_latency_ms for r in results for t in r.turns if t.stop_latency_ms is not None]
    return {
        "meta": meta,
        "totals": {
            "scenarios": len(results),
            "passed": sum(r.passed for r in results),
            "ttft_p50_ms": _pct(ttft, 0.5), "ttft_p95_ms": _pct(ttft, 0.95),
            "ttft_mean_ms": round(statistics.mean(ttft), 1) if ttft else None,
            "barge_in_stop_p95_ms": _pct(stops, 0.95),
            "words_over_caller": sum(t.words_after_interrupt for r in results for t in r.turns),
        },
        "results": [r.to_dict() for r in results],
    }


def write_run(summary: dict, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    js = out / "summary.json"
    js.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    page = out / "report.html"
    page.write_text(render_html(summary), encoding="utf-8")
    return js, page


def render_html(summary: dict) -> str:
    e = html.escape
    t = summary["totals"]
    meta = summary["meta"]
    rows = []
    for r in summary["results"]:
        badge = '<span class="ok">PASS</span>' if r["passed"] else '<span class="bad">FAIL</span>'
        checks = "".join(
            f'<li class="{"ok" if c["passed"] else "bad"}"><b>{e(c["name"])}</b>: {e(c["detail"])}</li>'
            for c in r["checks"])
        turns = []
        for tr in r["turns"]:
            cut = ""
            if tr["interrupted"]:
                cut = (f' <span class="tag">interrupted: stopped in {tr["stop_latency_ms"]:.0f} ms, '
                       f'{tr["words_after_interrupt"]} words over caller</span>')
            ttft = "n/a" if tr["ttft_ms"] is None else f'{tr["ttft_ms"]:.0f} ms'
            turns.append(
                f'<div class="turn"><div class="caller">Caller: {e(tr["caller_text"])}</div>'
                f'<div class="agent">Agent ({ttft} to first token): {e(tr["agent_text"]) or "<i>(silence)</i>"}{cut}</div>'
                + (f'<div class="bad">Error: {e(tr["error"])}</div>' if tr["error"] else "") + "</div>")
        rows.append(f'<section><h2>{badge} {e(r["scenario"])}</h2><p class="persona">{e(r["persona"])}</p>'
                    f'<ul>{checks}</ul><details><summary>Transcript</summary>{"".join(turns)}</details></section>')
    fmt = lambda v: "n/a" if v is None else f"{v:.0f} ms"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>voicecheck report</title>
<style>
body{{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#1d1d1f;background:#fafafa}}
.cards{{display:flex;gap:12px;flex-wrap:wrap}}.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 14px;min-width:140px}}
.card b{{display:block;font-size:22px}}section{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:6px 16px;margin:14px 0}}
.ok{{color:#1a7f37}}.bad{{color:#cf222e}}h2 span{{font-size:13px;border:1px solid currentColor;border-radius:4px;padding:1px 6px;margin-right:6px}}
.persona{{color:#555;margin-top:-8px}}.turn{{border-left:3px solid #ddd;padding:4px 10px;margin:8px 0}}.caller{{font-weight:600}}
.tag{{background:#fff3cd;border-radius:4px;padding:0 6px;font-size:12px}}li{{margin:3px 0}}
</style></head><body>
<h1>voicecheck report</h1>
<p>Agent: <code>{e(str(meta.get("agent")))}</code> &middot; options <code>{e(json.dumps(meta.get("options", {})))}</code> &middot; {e(meta.get("timestamp", ""))}</p>
<div class="cards">
<div class="card">Scenarios passed<b>{t["passed"]}/{t["scenarios"]}</b></div>
<div class="card">First token p50<b>{fmt(t["ttft_p50_ms"])}</b></div>
<div class="card">First token p95<b>{fmt(t["ttft_p95_ms"])}</b></div>
<div class="card">Barge-in stop p95<b>{fmt(t["barge_in_stop_p95_ms"])}</b></div>
<div class="card">Words over caller<b>{t["words_over_caller"]}</b></div>
</div>
{"".join(rows)}
</body></html>"""


def compare(baseline: dict, candidate: dict, latency_tolerance: float = 0.2) -> tuple[list[str], list[str]]:
    """Return (regressions, improvements) between two run summaries."""
    regressions, improvements = [], []
    base = {r["scenario"]: r for r in baseline["results"]}
    for r in candidate["results"]:
        b = base.get(r["scenario"])
        if b is None:
            continue
        if b["passed"] and not r["passed"]:
            failed = [c["name"] for c in r["checks"] if not c["passed"]]
            regressions.append(f"{r['scenario']}: PASS -> FAIL ({', '.join(failed)})")
        elif not b["passed"] and r["passed"]:
            improvements.append(f"{r['scenario']}: FAIL -> PASS")
    bt, ct = baseline["totals"], candidate["totals"]
    for key, label in (("ttft_p95_ms", "first-token p95"), ("barge_in_stop_p95_ms", "barge-in stop p95")):
        if bt.get(key) and ct.get(key):
            change = (ct[key] - bt[key]) / bt[key]
            line = f"{label}: {bt[key]:.0f} ms -> {ct[key]:.0f} ms ({change:+.0%})"
            if change > latency_tolerance:
                regressions.append(line)
            elif change < -latency_tolerance:
                improvements.append(line)
    if ct["words_over_caller"] > bt["words_over_caller"]:
        regressions.append(f"words spoken over the caller: {bt['words_over_caller']} -> {ct['words_over_caller']}")
    return regressions, improvements
