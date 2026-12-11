"""Test a real LLM agent through any OpenAI-compatible streaming chat endpoint.

Uses only the standard library: the blocking HTTP stream is read in a worker thread and
handed to asyncio through a queue, so time-to-first-token is measured on real network traffic.

Environment: OPENAI_API_KEY (required), OPENAI_BASE_URL (default https://api.openai.com/v1).
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import urllib.request
from typing import AsyncIterator

DEFAULT_SYSTEM = (
    "You are the phone receptionist for Bella Cucina, an Italian restaurant. You take table bookings. "
    "Collect party size, day and time, read the booking back and ask the caller to confirm. "
    "Keep replies short and natural for speech. If the caller corrects something, use the new value."
)


class OpenAIChatAgent:
    def __init__(self, model: str = "gpt-4o-mini", system_prompt: str = DEFAULT_SYSTEM,
                 base_url: str | None = None, api_key: str | None = None, timeout_s: float = 30):
        self.model = model
        self.system_prompt = system_prompt
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self.timeout_s = timeout_s
        self._stop = threading.Event()

    def interrupt(self) -> None:
        self._stop.set()

    def _request(self, history: list[dict]) -> urllib.request.Request:
        body = {"model": self.model, "stream": True,
                "messages": [{"role": "system", "content": self.system_prompt}, *history]}
        return urllib.request.Request(
            f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})

    async def stream_reply(self, history: list[dict]) -> AsyncIterator[str]:
        self._stop.clear()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        done = object()

        def worker() -> None:
            try:
                with urllib.request.urlopen(self._request(history), timeout=self.timeout_s) as resp:
                    for raw in resp:
                        if self._stop.is_set():
                            break  # closing the response cancels generation on the server side
                        line = raw.decode("utf-8").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        delta = json.loads(data)["choices"][0]["delta"].get("content")
                        if delta:
                            loop.call_soon_threadsafe(queue.put_nowait, delta)
            except Exception as exc:  # surfaced to the simulator as a turn error
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, done)

        threading.Thread(target=worker, daemon=True).start()
        while True:
            item = await queue.get()
            if item is done:
                return
            if isinstance(item, Exception):
                raise item
            if self._stop.is_set():
                return
            yield item
