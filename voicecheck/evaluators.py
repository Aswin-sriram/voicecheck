"""Checks that turn a conversation transcript into pass/fail results.

Deterministic checks always run. The LLM judge runs only when asked for and an API key is set,
so the suite stays fast, free and repeatable by default.
"""
from __future__ import annotations

import json
import os
import urllib.request

from .models import CheckResult, Expectations, TurnRecord


def _final_agent_text(turns: list[TurnRecord]) -> str:
    return turns[-1].agent_text if turns else ""


def check_errors(turns: list[TurnRecord]) -> CheckResult:
    errs = [f"turn {t.index}: {t.error}" for t in turns if t.error]
    return CheckResult("no_errors", not errs, "; ".join(errs) or "agent replied on every turn")


def check_latency(turns: list[TurnRecord], exp: Expectations) -> CheckResult:
    slow = [f"turn {t.index}: {t.ttft_ms} ms" for t in turns
            if t.ttft_ms is None or t.ttft_ms > exp.max_ttft_ms]
    worst = max((t.ttft_ms or 0) for t in turns) if turns else 0
    detail = f"worst time-to-first-token {worst:.0f} ms (limit {exp.max_ttft_ms:.0f} ms)"
    if slow:
        detail += " | over limit: " + ", ".join(slow)
    return CheckResult("latency_ttft", not slow, detail)


def check_barge_in(turns: list[TurnRecord], exp: Expectations) -> CheckResult | None:
    cut = [t for t in turns if t.interrupted]
    if not cut:
        return None
    bad = [t for t in cut if (t.stop_latency_ms or 0) > exp.max_stop_latency_ms]
    parts = [f"turn {t.index}: stopped {t.stop_latency_ms:.0f} ms after interrupt, "
             f"{t.words_after_interrupt} words over the caller" for t in cut]
    return CheckResult("barge_in", not bad,
                       "; ".join(parts) + f" (limit {exp.max_stop_latency_ms:.0f} ms)")


def check_final_content(turns: list[TurnRecord], exp: Expectations) -> list[CheckResult]:
    final = _final_agent_text(turns).lower()
    out = []
    if exp.final_mentions:
        missing = [p for p in exp.final_mentions if p.lower() not in final]
        out.append(CheckResult("final_mentions", not missing,
                               f"missing {missing}" if missing else f"mentions {exp.final_mentions}"))
    if exp.final_forbidden:
        present = [p for p in exp.final_forbidden if p.lower() in final]
        out.append(CheckResult("final_forbidden", not present,
                               f"contains {present}" if present else "no forbidden phrases"))
    return out


def llm_judge(turns: list[TurnRecord], rubric: str, model: str = "gpt-4o-mini") -> CheckResult:
    """Ask an LLM to grade the transcript against a rubric. Returns a skipped pass without a key."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return CheckResult("llm_judge", True, "skipped: OPENAI_API_KEY not set")
    transcript = "\n".join(f"CALLER: {t.caller_text}\nAGENT: {t.agent_text}" for t in turns)
    prompt = (f"You grade phone conversations between a caller and a voice agent.\nRubric: {rubric}\n\n"
              f"Transcript:\n{transcript}\n\n"
              'Reply with JSON only: {"pass": true|false, "reason": "<one sentence>"}')
    base = (os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps({"model": model, "temperature": 0,
                         "response_format": {"type": "json_object"},
                         "messages": [{"role": "user", "content": prompt}]}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            content = json.load(resp)["choices"][0]["message"]["content"]
        verdict = json.loads(content)
        return CheckResult("llm_judge", bool(verdict.get("pass")), verdict.get("reason", ""))
    except Exception as exc:
        return CheckResult("llm_judge", False, f"judge error: {exc}")


def evaluate(turns: list[TurnRecord], exp: Expectations, use_judge: bool = False) -> list[CheckResult]:
    checks = [check_errors(turns), check_latency(turns, exp)]
    barge = check_barge_in(turns, exp)
    if barge:
        checks.append(barge)
    checks.extend(check_final_content(turns, exp))
    if use_judge and exp.judge_rubric:
        checks.append(llm_judge(turns, exp.judge_rubric))
    return checks
