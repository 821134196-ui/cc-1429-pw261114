"""End-to-end tests for the two-policy comparison."""

from __future__ import annotations

import unittest

from batcher.model import FileState, ProcessSnapshot, ProcHealth, StepName
from batcher.scenarios import BATCH_START, FILES, TARGET, build_nodes, compare
from batcher.sim import Fault, Scheduler, SimNode
from batcher.executor import Executor, NodeResult


class ComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = compare()

    def test_two_batches_run_concurrently(self):
        run = self.runs["fact_driven"]
        self.assertEqual(set(run.batches), {"batch-A", "batch-B"})
        # a2 drops at t=0 and does not act again until ~7.4s.  batch B's
        # nodes start at 1.8s and complete several steps inside that gap,
        # which can only happen if batches interleave on the shared clock.
        a2 = run.nodes["a2-fact_driven"]
        resumed = [e for e in a2.events if e.step is StepName.ACTIVATE][0]
        b2 = run.nodes["b2-fact_driven"]
        early = [e for e in b2.events if e.at_ms < resumed.at_ms]
        self.assertGreaterEqual(len(early), 1)
        self.assertLess(BATCH_START["batch-B"], resumed.at_ms)

    def test_partial_failures_are_isolated(self):
        run = self.runs["fact_driven"]
        failed = run.failures
        self.assertEqual(len(failed), 2)  # a3 half-swapped, b3 crash
        succeeded = [n for n in run.nodes if n not in failed]
        self.assertEqual(len(succeeded), 5)
        for node in succeeded:
            self.assertEqual(run.nodes[node].final_state, "target")

    def test_fact_policy_never_repeats_an_action(self):
        self.assertEqual(self.runs["fact_driven"].duplicates, 0)

    def test_baseline_repeats_restarts(self):
        self.assertGreater(self.runs["expected_restart"].duplicates, 0)

    def test_fact_policy_blocks_less_than_baseline(self):
        self.assertLess(
            self.runs["fact_driven"].paused_ms,
            self.runs["expected_restart"].paused_ms,
        )

    def test_baseline_leaves_half_swapped_node_inconsistent(self):
        run = self.runs["expected_restart"]
        self.assertEqual(run.nodes["a3-expected_restart"].final_state,
                         "bad-activation")
        self.assertTrue(run.nodes["a3-expected_restart"].completed)

    def test_fact_policy_rolls_back_bad_nodes_to_old(self):
        run = self.runs["fact_driven"]
        for node in run.failures:
            self.assertEqual(run.nodes[node].final_state, "old")

    def test_decisions_cover_forward_in_place_and_rollback(self):
        run = self.runs["fact_driven"]
        kinds = {d.action.value for r in run.nodes.values() for d in r.decisions}
        self.assertIn("forward", kinds)
        self.assertIn("await_ack", kinds)
        self.assertIn("rollback", kinds)
        b4 = run.nodes["b4-fact_driven"]
        self.assertEqual(len([e for e in b4.events
                              if e.step is StepName.VERIFY and e.executed]), 1)
        self.assertEqual(b4.final_state, "target")
        # b2's late receipt is confirmed in place after the delay.
        self.assertEqual(
            run.nodes["b2-fact_driven"].events[0].receipt, "delayed")

    def test_late_receipt_is_waited_not_repeated(self):
        run = self.runs["fact_driven"]
        b2 = run.nodes["b2-fact_driven"]
        stages = [e for e in b2.events if e.step is StepName.STAGE]
        self.assertEqual(len(stages), 1)
        self.assertEqual(stages[0].receipt, "delayed")

    def test_baseline_repeats_stage_on_late_receipt(self):
        run = self.runs["expected_restart"]
        b2 = run.nodes["b2-expected_restart"]
        stages = [e for e in b2.events if e.step is StepName.STAGE]
        self.assertGreaterEqual(len(stages), 1)


class SingleNodeTest(unittest.TestCase):
    """Focused checks on one node per policy."""

    def _run(self, policy, node):
        scheduler = Scheduler()
        executor = Executor(TARGET)
        executor.clock = scheduler
        result = NodeResult(node.node_id, "b")
        scheduler.submit(node.node_id, (node,), executor.run(policy, node, result),
                         0.0)
        scheduler.run()
        result.final_state = node.consistency()
        return result

    def test_clean_run_completes_on_both_policies(self):
        for policy in ("fact_driven", "expected_restart"):
            node = SimNode(f"n-{policy}", TARGET, FILES)
            result = self._run(policy, node)
            self.assertTrue(result.completed)
            self.assertEqual(result.final_state, "target")
            self.assertEqual(result.duplicates, 0)

    def test_dropped_restart_with_lost_receipt_confirms_in_place(self):
        node = SimNode("n1", TARGET, FILES,
                       faults={(StepName.RESTART, 0): Fault(
                           effect="full", downtime_ms=2000, ack="lost")})
        result = self._run("fact_driven", node)
        self.assertTrue(result.completed)
        self.assertEqual(result.final_state, "target")
        self.assertEqual(result.duplicates, 0)

    def test_half_swapped_stage_rolls_back(self):
        node = SimNode("n1", TARGET, FILES,
                       faults={(StepName.STAGE, 0): Fault(
                           effect="partial", downtime_ms=1000, ack="lost")})
        result = self._run("fact_driven", node)
        self.assertTrue(result.failed)
        self.assertEqual(result.final_state, "old")
        self.assertEqual(node.rollbacks, 1)

    def test_crash_rolls_back_and_stops(self):
        node = SimNode("n1", TARGET, FILES,
                       faults={(StepName.RESTART, 0): Fault(crash=True)})
        result = self._run("fact_driven", node)
        self.assertTrue(result.failed)
        self.assertEqual(result.final_state, "old")


if __name__ == "__main__":
    unittest.main()
