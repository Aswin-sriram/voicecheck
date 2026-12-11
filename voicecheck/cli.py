"""Command line: run scenarios against an agent, and compare two runs.

  python -m voicecheck run --agent demo --out runs/baseline
  python -m voicecheck run --agent demo --opt bugs=ignore_interrupts,sticky_first_value --out runs/buggy
  python -m voicecheck compare runs/baseline runs/buggy
  python -m voicecheck run --agent openai --opt model=gpt-4o-mini --judge --out runs/llm
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

from .agents import build_agent
from .evaluators import evaluate
from .models import Scenario, ScenarioResult
from .report import compare, summarize, write_run
from .simulator import run_scenario


def _parse_opts(pairs: list[str]) -> dict:
    opts = {}
    for p in pairs:
        key, _, value = p.partition("=")
        try:
            opts[key] = json.loads(value)
        except json.JSONDecodeError:
            opts[key] = value
    return opts


def load_scenarios(path: str, only: list[str] | None = None) -> list[Scenario]:
    p = Path(path)
    files = sorted(p.glob("*.json")) if p.is_dir() else [p]
    scenarios = [Scenario.load(f) for f in files]
    if only:
        scenarios = [s for s in scenarios if s.name in only]
    return scenarios


async def run_all(agent_kind: str, options: dict, scenarios: list[Scenario], judge: bool) -> list[ScenarioResult]:
    results = []
    for sc in scenarios:
        agent = build_agent(agent_kind, options)  # fresh agent per call, like a new phone call
        turns = await run_scenario(agent, sc)
        results.append(ScenarioResult(sc.name, sc.persona, turns, evaluate(turns, sc.expect, judge)))
    return results


def cmd_run(args) -> int:
    options = _parse_opts(args.opt)
    scenarios = load_scenarios(args.scenarios, args.only)
    if not scenarios:
        print("no scenarios found", file=sys.stderr)
        return 2
    results = asyncio.run(run_all(args.agent, options, scenarios, args.judge))
    meta = {"agent": args.agent, "options": options, "timestamp": datetime.now().isoformat(timespec="seconds")}
    summary = summarize(results, meta)
    js, page = write_run(summary, args.out)
    for r in results:
        print(f"{'PASS' if r.passed else 'FAIL'}  {r.scenario}")
        for c in r.checks:
            if not c.passed:
                print(f"        x {c.name}: {c.detail}")
    t = summary["totals"]
    print(f"\n{t['passed']}/{t['scenarios']} passed | first token p50 {t['ttft_p50_ms']} ms, "
          f"p95 {t['ttft_p95_ms']} ms | barge-in stop p95 {t['barge_in_stop_p95_ms']} ms | "
          f"words over caller {t['words_over_caller']}")
    print(f"report: {page}")
    return 0 if t["passed"] == t["scenarios"] else 1


def cmd_compare(args) -> int:
    load = lambda d: json.loads((Path(d) / "summary.json").read_text(encoding="utf-8"))
    regressions, improvements = compare(load(args.baseline), load(args.candidate), args.tolerance)
    for line in regressions:
        print("REGRESSION  " + line)
    for line in improvements:
        print("improved    " + line)
    if not regressions and not improvements:
        print("no change")
    return 1 if regressions else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="voicecheck", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run scenarios against an agent")
    r.add_argument("--agent", default="demo", choices=["demo", "openai"])
    r.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE", help="agent option, repeatable")
    r.add_argument("--scenarios", default="scenarios")
    r.add_argument("--only", nargs="*", help="run only these scenario names")
    r.add_argument("--judge", action="store_true", help="also grade with an LLM judge (needs OPENAI_API_KEY)")
    r.add_argument("--out", default="runs/latest")
    r.set_defaults(func=cmd_run)
    c = sub.add_parser("compare", help="compare a candidate run with a baseline run")
    c.add_argument("baseline")
    c.add_argument("candidate")
    c.add_argument("--tolerance", type=float, default=0.2, help="allowed latency increase (0.2 = 20%%)")
    c.set_defaults(func=cmd_compare)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
