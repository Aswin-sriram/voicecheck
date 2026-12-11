"""Plain data types shared by the simulator, evaluators and reports."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class CallerTurn:
    """One thing the simulated caller says.

    interrupt_after_ms: if set, the caller starts saying this while the agent is still
    replying to the previous turn, this many ms after the agent's first token (barge-in).
    """
    say: str
    interrupt_after_ms: float | None = None


@dataclass
class Expectations:
    final_mentions: list[str] = field(default_factory=list)
    final_forbidden: list[str] = field(default_factory=list)
    max_ttft_ms: float = 800.0
    max_stop_latency_ms: float = 150.0
    judge_rubric: str | None = None


@dataclass
class Scenario:
    name: str
    persona: str
    turns: list[CallerTurn]
    expect: Expectations

    @staticmethod
    def from_dict(d: dict) -> "Scenario":
        return Scenario(
            name=d["name"],
            persona=d.get("persona", ""),
            turns=[CallerTurn(**t) for t in d["turns"]],
            expect=Expectations(**d.get("expect", {})),
        )

    @staticmethod
    def load(path: str | Path) -> "Scenario":
        return Scenario.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class TurnRecord:
    index: int
    caller_text: str
    agent_text: str               # what the caller actually heard (cut at the interrupt)
    ttft_ms: float | None         # time to first agent token
    total_ms: float               # time until the agent stream ended
    interrupted: bool = False
    stop_latency_ms: float | None = None   # interrupt signal -> agent stream ended
    words_after_interrupt: int = 0          # words the agent kept "speaking" over the caller
    error: str | None = None


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class ScenarioResult:
    scenario: str
    persona: str
    turns: list[TurnRecord]
    checks: list[CheckResult]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["passed"] = self.passed
        return d
