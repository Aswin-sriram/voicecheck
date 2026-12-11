"""A small rule-based restaurant-booking voice agent, used as the system under test.

It streams its reply word by word with realistic timing, and it can be switched into
known-buggy modes so the test harness has real failures to catch:

  ignore_interrupts   keeps talking when the caller barges in
  sticky_first_value  ignores corrections ("actually, make it six") and keeps the first value
  slow                4x slower time-to-first-token
"""
from __future__ import annotations

import asyncio
import re
from typing import AsyncIterator

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
_NUM = r"(\d{1,2}|" + "|".join(NUMBER_WORDS) + r")"
PARTY_PATTERNS = [
    re.compile(_NUM + r"\s+(?:people|persons|guests|of us)\b", re.I),
    re.compile(r"\b(?:party|table) (?:of|for)\s+" + _NUM + r"\b", re.I),
    re.compile(r"\bmake (?:that|it)\s+" + _NUM + r"\b", re.I),
]
TIME_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.I)
DAY_RE = re.compile(r"\b(today|tonight|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)
CONFIRM_RE = re.compile(r"\b(yes|yeah|yep|confirm|that's right|correct|sounds good|go ahead)\b", re.I)
FAQ = [
    (re.compile(r"\bpark", re.I), "There's free parking right behind the restaurant."),
    (re.compile(r"\b(vegan|vegetarian|veg)\b", re.I), "Yes, about half of our menu is vegetarian, and we have vegan options too."),
    (re.compile(r"\b(open|hours|close)\b", re.I), "We're open from noon to 11 pm every day."),
]


def _to_int(token: str) -> int:
    return int(token) if token.isdigit() else NUMBER_WORDS[token.lower()]


class DemoBookingAgent:
    def __init__(self, ttft_ms: float = 300, chunk_ms: float = 30, bugs: str | list[str] = ""):
        if isinstance(bugs, str):
            bugs = [b.strip() for b in bugs.split(",") if b.strip()]
        unknown = set(bugs) - {"ignore_interrupts", "sticky_first_value", "slow"}
        if unknown:
            raise ValueError(f"unknown bug(s): {sorted(unknown)}")
        self.bugs = set(bugs)
        self.ttft_ms = ttft_ms * (4 if "slow" in self.bugs else 1)
        self.chunk_ms = chunk_ms
        self._interrupted = False

    # ---- Agent protocol -------------------------------------------------
    def interrupt(self) -> None:
        self._interrupted = True

    async def stream_reply(self, history: list[dict]) -> AsyncIterator[str]:
        self._interrupted = False
        text = self.compose_reply(history)
        await asyncio.sleep(self.ttft_ms / 1000)
        for word in text.split():
            if self._interrupted and "ignore_interrupts" not in self.bugs:
                return
            yield word + " "
            await asyncio.sleep(self.chunk_ms / 1000)

    # ---- dialogue logic --------------------------------------------------
    def extract_slots(self, user_messages: list[str]) -> dict:
        slots: dict = {}
        for msg in user_messages:
            found = {}
            for pat in PARTY_PATTERNS:
                m = pat.search(msg)
                if m:
                    found["party"] = _to_int(m.group(1))
            m = TIME_RE.search(msg)
            if m:
                hour, minute, ampm = m.group(1), m.group(2), m.group(3).lower()
                found["time"] = f"{hour}:{minute} {ampm}" if minute else f"{hour} {ampm}"
            m = DAY_RE.search(msg)
            if m:
                found["day"] = m.group(1).lower()
            for k, v in found.items():
                if "sticky_first_value" in self.bugs and k in slots:
                    continue
                slots[k] = v
        return slots

    def compose_reply(self, history: list[dict]) -> str:
        user_msgs = [m["content"] for m in history if m["role"] == "user"]
        last = user_msgs[-1] if user_msgs else ""
        first_reply = not any(m["role"] == "assistant" for m in history)
        slots = self.extract_slots(user_msgs)
        parts = []
        if first_reply:
            parts.append("Thanks for calling Bella Cucina, I'd be happy to help you with that.")
        for pat, answer in FAQ:
            if pat.search(last):
                parts.append(answer)
                break

        missing = [k for k in ("party", "day", "time") if k not in slots]
        if missing:
            asks = {"party": "how many people will be joining", "day": "which day you'd like to come",
                    "time": "what time works best for you"}
            parts.append("Could you tell me " + " and ".join(asks[k] for k in missing) + "?")
            return " ".join(parts)

        booking = f"a table for {slots['party']} people {slots['day']} at {slots['time']}"
        already_offered = any(m["role"] == "assistant" and "Shall I" in m["content"] for m in history)
        if already_offered and CONFIRM_RE.search(last):
            parts.append(f"Perfect, {booking} is confirmed. We'll send you a reminder an hour before. "
                         "Is there anything else I can help you with?")
        else:
            parts.append(f"Great, so that's {booking}. Shall I go ahead and confirm the booking?")
        return " ".join(parts)
