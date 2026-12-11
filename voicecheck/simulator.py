"""Drives one scripted caller through a conversation with a streaming agent and times every turn.

Barge-in is simulated the way it happens on a call: while the agent is still streaming its reply,
the caller starts the next utterance. The harness signals agent.interrupt(), keeps reading whatever
the agent still sends, and records how long it took to go quiet and how many words it talked over
the caller with. Only the words produced before the interrupt go into the history, because that is
all the caller actually heard.
"""
from __future__ import annotations

import asyncio
import time

from .agents import Agent
from .models import Scenario, TurnRecord


def _now_ms() -> float:
    return time.perf_counter() * 1000


async def run_turn(agent: Agent, history: list[dict], index: int, caller_text: str,
                   interrupt_after_ms: float | None) -> TurnRecord:
    start = _now_ms()
    first_token: float | None = None
    interrupt_at: float | None = None
    heard: list[str] = []
    words_after = 0
    timer: asyncio.Task | None = None

    async def barge_in() -> None:
        nonlocal interrupt_at
        await asyncio.sleep(interrupt_after_ms / 1000)
        interrupt_at = _now_ms()
        agent.interrupt()

    error = None
    try:
        async for chunk in agent.stream_reply(history):
            if first_token is None:
                first_token = _now_ms()
                if interrupt_after_ms is not None:
                    timer = asyncio.create_task(barge_in())
            if interrupt_at is None:
                heard.append(chunk)
            else:
                words_after += len(chunk.split())
    except Exception as exc:  # a crashing agent is a finding, not a harness failure
        error = f"{type(exc).__name__}: {exc}"
    end = _now_ms()
    if timer and not timer.done():
        timer.cancel()  # the agent finished before the caller would have cut in

    return TurnRecord(
        index=index,
        caller_text=caller_text,
        agent_text="".join(heard).strip(),
        ttft_ms=round(first_token - start, 1) if first_token is not None else None,
        total_ms=round(end - start, 1),
        interrupted=interrupt_at is not None,
        stop_latency_ms=round(end - interrupt_at, 1) if interrupt_at is not None else None,
        words_after_interrupt=words_after,
        error=error,
    )


async def run_scenario(agent: Agent, scenario: Scenario) -> list[TurnRecord]:
    history: list[dict] = []
    records: list[TurnRecord] = []
    turns = scenario.turns
    for i, turn in enumerate(turns):
        history.append({"role": "user", "content": turn.say})
        nxt = turns[i + 1] if i + 1 < len(turns) else None
        record = await run_turn(agent, history, i, turn.say, nxt.interrupt_after_ms if nxt else None)
        records.append(record)
        if record.error:
            break
        history.append({"role": "assistant", "content": record.agent_text})
    return records
