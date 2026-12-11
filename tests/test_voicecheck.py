import asyncio
import unittest
from pathlib import Path

from voicecheck.agents.demo import DemoBookingAgent
from voicecheck.cli import load_scenarios, run_all
from voicecheck.models import CallerTurn, Expectations, Scenario
from voicecheck.report import compare, summarize
from voicecheck.simulator import run_scenario

SCENARIOS = str(Path(__file__).resolve().parent.parent / "scenarios")


def run(options, only=None):
    return asyncio.run(run_all("demo", options, load_scenarios(SCENARIOS, only), judge=False))


def failed_checks(result):
    return {c.name for c in result.checks if not c.passed}


class DemoAgentLogic(unittest.TestCase):
    def test_extracts_slots_and_latest_value_wins(self):
        agent = DemoBookingAgent()
        slots = agent.extract_slots(["table for four people tomorrow at 7 pm", "actually make that six"])
        self.assertEqual(slots, {"party": 6, "day": "tomorrow", "time": "7 pm"})

    def test_sticky_bug_keeps_first_value(self):
        agent = DemoBookingAgent(bugs="sticky_first_value")
        slots = agent.extract_slots(["four people tomorrow at 7 pm", "make that six people"])
        self.assertEqual(slots["party"], 4)

    def test_unknown_bug_rejected(self):
        with self.assertRaises(ValueError):
            DemoBookingAgent(bugs="typo_bug")


class Simulator(unittest.TestCase):
    def test_barge_in_cuts_what_caller_hears(self):
        sc = Scenario("t", "", [CallerTurn("book four people tomorrow at 7 pm"),
                                CallerTurn("make that six people", interrupt_after_ms=100)], Expectations())
        turns = asyncio.run(run_scenario(DemoBookingAgent(ttft_ms=50, chunk_ms=30), sc))
        first = turns[0]
        self.assertTrue(first.interrupted)
        self.assertLess(first.stop_latency_ms, 100)
        self.assertEqual(first.words_after_interrupt, 0)
        self.assertNotIn("confirm", first.agent_text)  # cut off before the end of the sentence

    def test_agent_that_ignores_interrupts_talks_over_caller(self):
        sc = Scenario("t", "", [CallerTurn("book four people tomorrow at 7 pm"),
                                CallerTurn("make that six people", interrupt_after_ms=100)], Expectations())
        turns = asyncio.run(run_scenario(DemoBookingAgent(ttft_ms=50, chunk_ms=30, bugs="ignore_interrupts"), sc))
        self.assertGreater(turns[0].words_after_interrupt, 5)
        self.assertGreater(turns[0].stop_latency_ms, 150)


class EndToEnd(unittest.TestCase):
    def test_good_agent_passes_every_scenario(self):
        results = run({})
        self.assertEqual(len(results), 6)
        for r in results:
            self.assertTrue(r.passed, f"{r.scenario}: {failed_checks(r)}")

    def test_each_bug_is_caught_by_the_right_check(self):
        cases = {
            "ignore_interrupts": ("barge_in_correction", "barge_in"),
            "sticky_first_value": ("barge_in_correction", "final_mentions"),
            "slow": ("happy_path", "latency_ttft"),
        }
        for bug, (scenario, check) in cases.items():
            with self.subTest(bug=bug):
                (result,) = run({"bugs": bug}, only=[scenario])
                self.assertIn(check, failed_checks(result))

    def test_compare_flags_regressions(self):
        base = summarize(run({}, only=["happy_path", "barge_in_correction"]), {})
        cand = summarize(run({"bugs": "ignore_interrupts,sticky_first_value"},
                             only=["happy_path", "barge_in_correction"]), {})
        regressions, _ = compare(base, cand)
        self.assertTrue(any("barge_in_correction: PASS -> FAIL" in r for r in regressions))
        self.assertTrue(any("words spoken over the caller" in r for r in regressions))


if __name__ == "__main__":
    unittest.main()
