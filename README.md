# voicecheck

**Simulated callers for voice AI agents: measure latency, catch barge-in failures, and flag regressions before customers do.**

Voice agents usually break in the same few ways: they are slow to answer, they keep talking when the
caller interrupts, and they ignore corrections ("actually, make that six people"). I ran into these bugs
by hand while building a production voice/chat AI platform. `voicecheck` turns those manual checks into
an automated test suite.

It plays scripted callers against a streaming agent, times every turn, and simulates the caller cutting in
mid-reply. Each conversation is then scored with deterministic checks and an optional LLM judge.
Finally, two runs can be compared to show exactly what regressed.

![report](docs/report.png)

## What it measures

| Check | What it catches |
|---|---|
| `latency_ttft` | Time to first token on every turn, against a per-scenario limit (p50/p95 reported per run) |
| `barge_in` | When the caller interrupts: how long the agent takes to go quiet, and how many words it says over the caller |
| `final_mentions` / `final_forbidden` | Whether the final confirmation has the right facts, e.g. the corrected party size, not the old one |
| `no_errors` | Crashes or failed requests mid-call |
| `llm_judge` (optional) | An LLM grades the transcript against a plain-English rubric |

During a barge-in, only the words the agent produced *before* the interrupt go into the conversation
history, because that is all the caller actually heard. An agent that keeps talking is penalised for
it rather than getting credit for words nobody heard.

## Quick start

Needs only Python 3.10+, with no packages to install.

```bash
python -m voicecheck run --agent demo --out runs/baseline
python -m voicecheck run --agent demo --opt bugs=ignore_interrupts,sticky_first_value --out runs/buggy
python -m voicecheck compare runs/baseline runs/buggy
python -m unittest discover tests
```

Output from the buggy run:

```
FAIL  barge_in_correction
        x barge_in: turn 0: stopped 957 ms after interrupt, 25 words over the caller (limit 150 ms)
        x final_mentions: missing ['6 people']
        x final_forbidden: contains ['4 people']
...
4/6 passed | first token p50 310 ms, p95 316 ms | barge-in stop p95 1069 ms | words over caller 54

REGRESSION  barge_in_correction: PASS -> FAIL (barge_in, final_mentions, final_forbidden)
REGRESSION  barge-in stop p95: 34 ms -> 1069 ms (+3045%)
REGRESSION  words spoken over the caller: 0 -> 54
```

`run` exits non-zero when a scenario fails, and `compare` exits non-zero when it finds a regression, so both can gate CI.

## Agents under test

* **`demo`**: a rule-based restaurant-booking agent that streams word by word with realistic timing.
  It has switchable known bugs (`ignore_interrupts`, `sticky_first_value`, `slow`), so you can see the
  harness catch real failures.
* **`openai`**: any OpenAI-compatible streaming chat endpoint, so the same scenarios run against a real
  LLM agent and measure real network time to first token.

  ```bash
  set OPENAI_API_KEY=...        # optional: OPENAI_BASE_URL for other compatible providers
  python -m voicecheck run --agent openai --opt model=gpt-4o-mini --judge --out runs/llm
  ```

Any object with `stream_reply(history)` (an async iterator of text chunks) and `interrupt()` can be plugged in.

## Scenarios

Scenarios are JSON files in `scenarios/`. Each one sets a persona, what the caller says, when they
barge in, and what a correct outcome looks like:

```json
{
  "name": "barge_in_correction",
  "persona": "Hurried caller who cuts the agent off to change the party size",
  "turns": [
    {"say": "Hi, I'd like to book a table for four people tomorrow at 7 pm."},
    {"say": "Sorry, actually make that six people.", "interrupt_after_ms": 250},
    {"say": "Yes, that's right."}
  ],
  "expect": {"final_mentions": ["6 people", "confirmed"], "final_forbidden": ["4 people"],
             "max_ttft_ms": 800, "max_stop_latency_ms": 150}
}
```

Included scenarios: happy path, barge-in correction, double barge-in time change, missing details asked
one by one, side question mid-booking, and speech-to-text noise (garbled numbers, where the agent must
ask rather than guess).

## Layout

```
voicecheck/
  simulator.py     runs a caller through a conversation, times turns, injects barge-in
  evaluators.py    deterministic checks + optional LLM judge
  report.py        JSON summary, HTML report, baseline-vs-candidate comparison
  agents/demo.py   streaming rule-based agent with switchable bugs
  agents/openai_agent.py   OpenAI-compatible streaming agent (stdlib only)
  cli.py           `run` and `compare` commands
scenarios/         caller scripts and expectations
tests/             unit + end-to-end tests (python -m unittest)
```

## Limits and next steps

This version works at the text and timing level: the caller's speech is already transcribed, and agent
"speech" is the token stream. Next steps, in order:

1. Audio in the loop: synthesize caller audio (TTS), stream it to a real voice pipeline
   (Pipecat / LiveKit / a Twilio media stream), and detect barge-in from voice-activity detection
   rather than an explicit signal.
2. LLM-driven callers that improvise from a persona and goal, instead of fixed scripts.
3. Noise, accents, silences and overlapping speech injected at the audio level.
4. Production-call replay: turn real call logs into regression scenarios automatically.
