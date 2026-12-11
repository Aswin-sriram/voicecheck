"""Agents under test. Anything with stream_reply() and interrupt() can be plugged in."""
from __future__ import annotations

from typing import AsyncIterator, Protocol


class Agent(Protocol):
    def stream_reply(self, history: list[dict]) -> AsyncIterator[str]:
        """Yield the reply to `history` (OpenAI-style messages) as text chunks, as they are produced."""
        ...

    def interrupt(self) -> None:
        """Called when the caller starts talking over the agent. A good agent stops quickly."""
        ...


def build_agent(kind: str, options: dict) -> Agent:
    if kind == "demo":
        from .demo import DemoBookingAgent
        return DemoBookingAgent(**options)
    if kind == "openai":
        from .openai_agent import OpenAIChatAgent
        return OpenAIChatAgent(**options)
    raise ValueError(f"unknown agent kind: {kind!r} (expected 'demo' or 'openai')")
