"""Batch executor: two policies over one shared transport.

``fact_driven`` (核对事实后继续)
    After each action the controller waits for a receipt.  On a dropped
    link, a late receipt or a lost receipt it re-probes the node and asks
    :func:`batcher.reconcile.reconcile_node` what to do: forward (补执行,
    only the steps whose effects are missing), await_ack (原地确认, no
    repeat), rollback (撤回).  Late receipts are *waited for*, not repeated.

``expected_restart`` (按期望强制重启)
    The plan-driven baseline: assume every action landed.  After any
    reconnect force a restart regardless of the node's observed health,
    and treat late/missing receipts as failures to be repeated.

Every node is a generator task on one :class:`~batcher.sim.Scheduler` clock,
so two batches progress concurrently and a stalled node stalls only itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .model import ALL_STEPS, Outcome, ReconAction, StepName
from .reconcile import observe, reconcile_node
from .sim import PROBE_MS, RECONNECT_MS, SimNode, STEP_COST_MS


@dataclass
class StepEvent:
    node_id: str
    step: StepName
    at_ms: float
    executed: bool
    duplicate: bool
    receipt: str  # confirmed|delayed|dropped|lost|forced|in-place
    note: str = ""


@dataclass
class NodeResult:
    node_id: str
    batch_id: str
    events: List[StepEvent] = field(default_factory=list)
    outcome: Optional[Outcome] = None
    finished_at: Optional[float] = None
    failed: bool = False
    paused_ms: float = 0.0
    reconnects: int = 0
    completed: bool = False
    decisions: List[Outcome] = field(default_factory=list)
    final_state: str = ""

    @property
    def duplicates(self) -> int:
        return sum(1 for e in self.events if e.duplicate)

    @property
    def executions(self) -> int:
        return sum(1 for e in self.events if e.executed)


@dataclass
class BatchResult:
    batch_id: str
    nodes: Dict[str, NodeResult] = field(default_factory=dict)

    @property
    def finished_at(self) -> Optional[float]:
        ends = [n.finished_at for n in self.nodes.values() if n.finished_at]
        return max(ends) if ends else None

    @property
    def duplicates(self) -> int:
        return sum(n.duplicates for n in self.nodes.values())

    @property
    def paused_ms(self) -> float:
        return sum(n.paused_ms for n in self.nodes.values())

    @property
    def failures(self) -> List[str]:
        return [nid for nid, n in self.nodes.items() if n.failed]


def receipt_delay_ms(ack: str) -> Optional[float]:
    """Delay before the receipt arrives; ``None`` means it never does."""
    if ack == "immediate":
        return 0.0
    if ack.startswith("delayed:"):
        return float(ack.split(":", 1)[1])
    return None


class Executor:
    def __init__(self, target_release: str) -> None:
        self.target = target_release
        self.clock = None  # Scheduler, set by the caller

    def _now(self) -> float:
        return self.clock.now if self.clock is not None else 0.0

    def run(self, policy: str, node: SimNode, result: NodeResult):
        if policy == "fact_driven":
            return self._fact_driven(node, result)
        if policy == "expected_restart":
            return self._expected_restart(node, result)
        raise ValueError(f"unknown policy {policy!r}")

    # -- transport -----------------------------------------------------

    def _attempt(self, node: SimNode, step: StepName):
        """One attempt at a step; returns (fault, duplicate, cost).

        ``duplicate`` is True when this step was already attempted before:
        the same action is being sent twice.
        """
        duplicate = node.attempts.get(step, 0) >= 1
        fault, cost = node.execute(step)
        return fault, duplicate, cost

    def _record(self, result, node, step, executed, duplicate, receipt, note=""):
        event = StepEvent(node.node_id, step, self._now(), executed, duplicate,
                          receipt, note)
        result.events.append(event)
        return event

    # -- fact-driven ---------------------------------------------------

    def _fact_driven(self, node: SimNode, result: NodeResult):
        while True:
            index = node.probe().confirmed_through()
            if index >= len(ALL_STEPS):
                result.completed = True
                result.finished_at = self._now()
                return
            step = ALL_STEPS[index]

            # Steps whose effect is already visible need no action: claim
            # them and continue.  This is where the fact policy differs
            # from the baseline, which re-sends them.
            if node.effect_visible(step) is True:
                node.claim(step)
                result.events.append(
                    StepEvent(node.node_id, step, self._now(), False, False,
                              "in-place", "effect already observable")
                )
                continue

            fault, duplicate, cost = self._attempt(node, step)
            event = self._record(result, node, step, True, duplicate, "confirmed")

            if fault.crash:
                event.receipt = "crash"
                yield cost
                result.failed = True
                result.outcome = Outcome(
                    node.node_id, ReconAction.ROLLBACK, None,
                    "service exited non-zero after the action")
                result.decisions.append(result.outcome)
                result.finished_at = self._now()
                node.roll_back()
                return

            yield cost

            if fault.dropped:
                event.receipt = "dropped"
                result.reconnects += 1
                wait = fault.downtime_ms + RECONNECT_MS + PROBE_MS
                result.paused_ms += wait
                yield wait
                if not self._reconcile(node, result):
                    return
                continue

            delay = receipt_delay_ms(fault.ack)
            if delay is None:
                # Receipt lost but link is up: probe and reconcile -- do
                # not assume success, and do not blindly repeat.
                event.receipt = "lost"
                result.paused_ms += PROBE_MS
                yield PROBE_MS
                if not self._reconcile(node, result):
                    return
                continue
            if delay > 0:
                event.receipt = "delayed"
                result.paused_ms += delay
                yield delay
            node.claim(step)

    def _reconcile(self, node: SimNode, result: NodeResult) -> bool:
        """Rebuild the journal from observation after a lost receipt."""
        outcome = reconcile_node(node.probe(), self.target)
        result.outcome = outcome
        result.decisions.append(outcome)
        if outcome.action is ReconAction.ROLLBACK:
            node.roll_back()
            result.failed = True
            result.finished_at = self._now()
            return False
        # Claim every contiguous step whose effect is fully observable.
        ordered = []
        for step in ALL_STEPS:
            if observe(node.probe(), step, self.target) is True:
                ordered.append(step)
            else:
                break
        node.journal = ordered
        observed = (
            StepName(outcome.resumed_from) if outcome.resumed_from else None
        )
        if outcome.action is ReconAction.AWAIT_ACK and observed is not None:
            result.events.append(
                StepEvent(node.node_id, observed, self._now(), False, False,
                          "in-place", outcome.reason))
        return True

    # -- expected-restart baseline -------------------------------------

    def _expected_restart(self, node: SimNode, result: NodeResult):
        for step in ALL_STEPS:
            fault, duplicate, cost = self._attempt(node, step)
            event = self._record(result, node, step, True, duplicate, "confirmed")
            yield cost
            if fault.crash:
                event.receipt = "crash"
                result.failed = True
                result.outcome = Outcome(
                    node.node_id, ReconAction.ROLLBACK, None,
                    "service exited non-zero after the action")
                result.finished_at = self._now()
                return
            if fault.dropped:
                event.receipt = "dropped"
                result.reconnects += 1
                wait = fault.downtime_ms + RECONNECT_MS
                result.paused_ms += wait
                yield wait
                wait = self._force_restart(node, result, "after reconnect")
                result.paused_ms += wait
                yield wait
            delay = receipt_delay_ms(fault.ack)
            if not fault.dropped and (delay is None or delay > 0):
                event.receipt = "lost" if delay is None else "delayed"
                wait = self._force_restart(node, result, "receipt not immediate")
                result.paused_ms += wait
                yield wait
            node.claim(step)
        result.completed = not result.failed
        result.finished_at = self._now()

    def _force_restart(self, node: SimNode, result: NodeResult, why: str) -> float:
        """Baseline behaviour: repeat the restart unconditionally."""
        duplicate = node.attempts.get(StepName.RESTART, 0) >= 1
        fault, _ = node.execute(StepName.RESTART)
        node.claim(StepName.RESTART)
        self._record(result, node, StepName.RESTART, True, duplicate, "forced", why)
        return STEP_COST_MS[StepName.RESTART] + 250 + fault.downtime_ms
