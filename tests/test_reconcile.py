"""Unit tests for the reconciliation decision table."""

from __future__ import annotations

import unittest

from batcher.model import (
    ALL_STEPS,
    FileState,
    FileSnapshot,
    ProcessSnapshot,
    ProcHealth,
    ProbeReport,
    ReconAction,
    StepName,
)
from batcher.reconcile import reconcile_node

TARGET = "release-1429+1"
OLD = "release-1429"


def report(
    *,
    proc: ProcHealth = ProcHealth.DOWN,
    release=None,
    files=None,
    active=OLD,
    verified=OLD,
    confirmed=(),
    error=None,
) -> ProbeReport:
    files = files or {f: FileState.OLD for f in ("a", "b", "c")}
    return ProbeReport(
        node_id="n1",
        process=ProcessSnapshot(proc, release),
        files=FileSnapshot(files),
        active=active,
        verified=verified,
        confirmed_steps=list(confirmed),
        last_error=error,
    )


NEW = {f: FileState.NEW for f in ("a", "b", "c")}


class ReconcileTest(unittest.TestCase):
    def test_crash_is_rollback_even_if_everything_looks_new(self):
        out = reconcile_node(
            report(proc=ProcHealth.FAILED_CRASH, files=NEW, active=TARGET,
                   verified=TARGET, confirmed=ALL_STEPS), TARGET)
        self.assertIs(out.action, ReconAction.ROLLBACK)

    def test_half_swapped_files_roll_back(self):
        half = {"a": FileState.NEW, "b": FileState.NEW, "c": FileState.PARTIAL}
        out = reconcile_node(report(files=half), TARGET)
        self.assertIs(out.action, ReconAction.ROLLBACK)
        self.assertIn("c", out.reason)

    def test_unknown_file_rolls_back(self):
        weird = {"a": FileState.NEW, "b": FileState.OLD, "c": FileState.UNKNOWN}
        out = reconcile_node(report(files=weird), TARGET)
        self.assertIs(out.action, ReconAction.ROLLBACK)

    def test_receipt_without_effect_is_stale(self):
        out = reconcile_node(
            report(confirmed=[StepName.STAGE]), TARGET)  # files still OLD
        self.assertIs(out.action, ReconAction.ROLLBACK)
        self.assertIn("absent", out.reason)

    def test_out_of_order_journal_is_contradiction(self):
        out = reconcile_node(
            report(files=NEW, active=TARGET, confirmed=[StepName.ACTIVATE]),
            TARGET)
        self.assertIs(out.action, ReconAction.ROLLBACK)
        self.assertIn("skips", out.reason)

    def test_staged_but_not_activated_forwards(self):
        out = reconcile_node(
            report(files=NEW, active=OLD, confirmed=[StepName.STAGE]), TARGET)
        self.assertIs(out.action, ReconAction.FORWARD)
        self.assertEqual(out.resumed_from, StepName.ACTIVATE.value)

    def test_visible_effects_skip_forward_past_them(self):
        # Only the verify effect is missing; forward resumes at verify even
        # though the receipt journal stops at stage.
        out = reconcile_node(
            report(files=NEW, active=TARGET, proc=ProcHealth.STARTED,
                   release=TARGET, confirmed=[StepName.STAGE]), TARGET)
        self.assertIs(out.action, ReconAction.FORWARD)
        self.assertEqual(out.resumed_from, StepName.VERIFY.value)

    def test_receipt_lost_but_all_effects_visible_awaits_ack(self):
        out = reconcile_node(
            report(files=NEW, active=TARGET, proc=ProcHealth.STARTED,
                   release=TARGET, verified=TARGET,
                   confirmed=[StepName.STAGE, StepName.ACTIVATE]), TARGET)
        self.assertIs(out.action, ReconAction.AWAIT_ACK)
        self.assertEqual(out.resumed_from, StepName.RESTART.value)

    def test_all_effects_visible_await_ack(self):
        out = reconcile_node(
            report(files=NEW, active=TARGET, proc=ProcHealth.STARTED,
                   release=TARGET, verified=TARGET,
                   confirmed=ALL_STEPS[:-1]), TARGET)
        self.assertIs(out.action, ReconAction.AWAIT_ACK)

    def test_nothing_applied_forwards_from_stage(self):
        out = reconcile_node(report(), TARGET)
        self.assertIs(out.action, ReconAction.FORWARD)
        self.assertEqual(out.resumed_from, StepName.STAGE.value)

    def test_unknown_release_process_rolls_back(self):
        out = reconcile_node(
            report(files=NEW, active=TARGET, proc=ProcHealth.WILDCARD,
                   release="unknown"), TARGET)
        self.assertIs(out.action, ReconAction.ROLLBACK)

    def test_failed_verify_is_partial(self):
        out = reconcile_node(
            report(files=NEW, active=TARGET, proc=ProcHealth.STARTED,
                   release=TARGET, verified="unknown"), TARGET)
        self.assertIs(out.action, ReconAction.ROLLBACK)


if __name__ == "__main__":
    unittest.main()
