"""Reconciliation decision table.

Core invariant: the controller's *intent* never overrides *observation*.
For each node the reconciler walks the plan in order and asks, per step,
whether the node shows the step's effect:

    True  -- fully visible
    False -- absent
    None  -- partially applied / corrupt / unidentifiable

Rules, in priority order:

1. Crash loop or partially-swapped files  -> ROLLBACK (撤回).
2. A step marked confirmed by a receipt whose effect is not visible
   -> ROLLBACK: the receipt is stale or the node was reset.
3. First step whose effect is absent          -> FORWARD (补执行) from it.
4. Every step's effect visible, receipts lag  -> AWAIT_ACK (原地确认).

This is why a lost "restart" receipt on an already-healthy node does not
cause a second restart: observation (process on target release) already
proves the step.
"""

from __future__ import annotations

from typing import Optional

from .model import (
    ALL_STEPS,
    Outcome,
    ProbeReport,
    ProcHealth,
    ReconAction,
    StepName,
)


def observe(report: ProbeReport, step: StepName, target: str) -> Optional[bool]:
    """True / False / None for the step's observable effect on the node."""
    if step is StepName.STAGE:
        if report.files.all_new():
            return True
        if report.files.all_old():
            return False
        return None
    if step is StepName.ACTIVATE:
        if report.active == target:
            return True
        if report.active == "release-1429":
            return False
        return None
    if step is StepName.RESTART:
        if report.process.health is ProcHealth.FAILED_CRASH:
            return None
        if report.process.matches(target):
            return True
        if report.process.health is ProcHealth.DOWN:
            return False
        return None if report.process.health is ProcHealth.WILDCARD else False
    if step is StepName.VERIFY:
        if report.verified == target:
            return True
        if report.verified == "unknown":
            return None
        return False
    return False


def _rollback(report: ProbeReport, reason: str) -> Outcome:
    return Outcome(report.node_id, ReconAction.ROLLBACK, None, reason)


def reconcile_node(report: ProbeReport, target_release: str) -> Outcome:
    # 1a. Crash loop: never treat as done, whatever the receipts say.
    if report.process.health is ProcHealth.FAILED_CRASH:
        return _rollback(
            report,
            f"service exited non-zero (last_error={report.last_error!r})",
        )

    # 1b. Half-swapped release can never be confirmed by a receipt.
    partial = report.files.partial()
    if partial:
        return _rollback(
            report,
            f"release files inconsistent: {partial}",
        )

    # 2. Receipts whose effects are gone prove the receipt is stale.
    for step in report.confirmed_steps:
        observed = observe(report, step, target_release)
        if observed is not True:
            return _rollback(
                report,
                f"{step.value} was confirmed but its effect is "
                f"{'partially applied' if observed is None else 'absent'}",
            )

    # Out-of-order receipts are also a contradiction.
    confirmed = report.confirmed_through()
    if len(report.confirmed_steps) > confirmed:
        extra = [s.value for s in report.confirmed_steps[confirmed:]]
        return _rollback(
            report,
            f"journal skips unconfirmed steps: {extra}",
        )

    # 3/4. Walk the plan against observation.
    for step in ALL_STEPS[confirmed:]:
        observed = observe(report, step, target_release)
        if observed is None:
            return _rollback(
                report,
                f"{step.value} effect partially applied",
            )
        if observed is False:
            return Outcome(
                report.node_id,
                ReconAction.FORWARD,
                step.value,
                f"resume at {step.value}: earlier effects are on the node",
            )

    # Every effect visible; only receipts are missing.
    resumed = (
        ALL_STEPS[confirmed].value if confirmed < len(ALL_STEPS) else None
    )
    return Outcome(
        report.node_id,
        ReconAction.AWAIT_ACK,
        resumed,
        "all effects observable; confirm in place instead of re-running",
    )
