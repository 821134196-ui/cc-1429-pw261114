"""Deterministic node/transport simulator.

A virtual clock keeps runs reproducible.  Every action has a fixed cost and
fault injection is driven by an explicit per-(node, step, attempt) script.
Nothing here knows about reconciliation policy -- it only applies side
effects and exposes observations.

Each step has a *distinct* observable fingerprint:

    STAGE     -> all release files on disk are the new bytes
    ACTIVATE  -> the active-release pointer names the target release
    RESTART   -> the service process runs the target release
    VERIFY    -> a successful health probe against the target release

Receipts are the controller's journal, not the node's: the node never writes
its own journal, so a receipt can be lost while the effect survives.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Dict, Generator, List, Optional, Tuple

from .model import (
    FileState,
    FileSnapshot,
    ProcessSnapshot,
    ProbeReport,
    ProcHealth,
    StepName,
)

# Virtual millisecond cost of each step when it actually executes.
STEP_COST_MS = {
    StepName.STAGE: 4000,
    StepName.ACTIVATE: 2000,
    StepName.RESTART: 1500,
    StepName.VERIFY: 1000,
}

# Reconnect latency after a dropped link, and a full probe round-trip.
RECONNECT_MS = 300
PROBE_MS = 100


@dataclass(frozen=True)
class Fault:
    """Scripted fault for one attempt at one step.

    ``effect``  -- how much of the side effect lands before the drop:
                   ``none``, ``full`` or ``partial``.
    ``downtime_ms`` -- how long the node stays unreachable (0 = no drop).
    ``ack``    -- receipt: ``immediate``, ``lost`` or ``delayed:<ms>``.
    ``crash``  -- service exits non-zero after the effect lands.
    """

    effect: str = "full"          # none | full | partial
    downtime_ms: int = 0
    ack: str = "immediate"
    crash: bool = False

    @property
    def dropped(self) -> bool:
        return self.downtime_ms > 0


class SimNode:
    """A node plus the faults its link will inject."""

    def __init__(
        self,
        node_id: str,
        target: str,
        file_names: List[str],
        faults: Optional[Dict[Tuple[StepName, int], Fault]] = None,
        process: Optional[ProcessSnapshot] = None,
    ):
        self.node_id = node_id
        self.target = target
        self.file_names = list(file_names)
        self.faults = dict(faults or {})
        self.attempts: Dict[StepName, int] = {}
        self.rollbacks = 0
        self.files: Dict[str, FileState] = {n: FileState.OLD for n in file_names}
        self.active: str = "release-1429"          # activation pointer
        self.verified: str = "release-1429"        # last healthy verify
        self.process = process or ProcessSnapshot(ProcHealth.DOWN, None)
        self.journal: List[StepName] = []

    # -- observation -----------------------------------------------------

    def probe(self, last_error: Optional[str] = None) -> ProbeReport:
        return ProbeReport(
            node_id=self.node_id,
            process=self.process,
            files=FileSnapshot(dict(self.files)),
            active=self.active,
            verified=self.verified,
            confirmed_steps=list(self.journal),
            last_error=last_error,
        )

    def effect_visible(self, step: StepName) -> Optional[bool]:
        """True -> fully observable, False -> not attempted, None -> partial."""
        if step is StepName.STAGE:
            if all(s is FileState.NEW for s in self.files.values()):
                return True
            if any(s is not FileState.OLD for s in self.files.values()):
                return None
            return False
        if step is StepName.ACTIVATE:
            if self.active == self.target:
                return True
            if self.active in ("release-1429", "unknown"):
                return None if self.active == "unknown" else False
            return None
        if step is StepName.RESTART:
            if self.process.health is ProcHealth.FAILED_CRASH:
                return None
            if self.process.matches(self.target):
                return True
            if self.process.health is ProcHealth.DOWN:
                return False
            if self.process.health is ProcHealth.WILDCARD:
                return None
            return False
        if step is StepName.VERIFY:
            if self.verified == self.target:
                return True
            return False
        return False

    # -- side effects ----------------------------------------------------

    def _apply_effect(self, step: StepName, effect: str) -> None:
        if effect == "none":
            return
        if step is StepName.STAGE:
            if effect == "partial":
                half = max(1, len(self.file_names) // 2)
                for name in self.file_names[:half]:
                    self.files[name] = FileState.NEW
                for name in self.file_names[half:]:
                    self.files[name] = FileState.PARTIAL
            else:
                for name in self.file_names:
                    self.files[name] = FileState.NEW
        elif step is StepName.ACTIVATE:
            self.active = self.target if effect == "full" else "unknown"
        elif step is StepName.RESTART:
            if effect == "partial":
                self.process = ProcessSnapshot(ProcHealth.STARTED, "unknown")
            elif self.files and all(
                s is FileState.NEW for s in self.files.values()
            ) and self.active == self.target:
                self.process = ProcessSnapshot(ProcHealth.STARTED, self.target)
            else:
                self.process = ProcessSnapshot(ProcHealth.STARTED_STALE, "release-1429")
        elif step is StepName.VERIFY:
            if self.process.matches(self.target):
                self.verified = self.target
            else:
                self.verified = "unknown"

    def execute(self, step: StepName) -> Tuple[Fault, float]:
        """Apply one attempt of ``step``; return (fault, cost_ms).

        The node applies the side effect but never journals it -- that is
        the controller's receipt.
        """
        index = self.attempts.get(step, 0)
        self.attempts[step] = index + 1
        fault = self.faults.get((step, index), Fault())
        self._apply_effect(step, fault.effect)
        if fault.crash:
            self.process = ProcessSnapshot(ProcHealth.FAILED_CRASH, None)
            self.verified = "unknown"
        elif self.process.health is ProcHealth.FAILED_CRASH and fault.effect == "full":
            # A fully-landed restart clears the crash.
            self.process = ProcessSnapshot(ProcHealth.STARTED, self.target)
        return fault, STEP_COST_MS[step]

    def claim(self, step: StepName) -> None:
        if step not in self.journal:
            self.journal.append(step)

    def consistency(self) -> str:
        """Final on-node verdict, independent of what the controller claims."""
        if self.process.health is ProcHealth.FAILED_CRASH:
            return "crash-loop"
        if any(s in (FileState.PARTIAL, FileState.UNKNOWN)
               for s in self.files.values()):
            return "half-swapped"
        if self.active not in ("release-1429", self.target):
            return "bad-activation"
        if self.process.health is ProcHealth.WILDCARD:
            return "unknown-release"
        if all(s is FileState.NEW for s in self.files.values()):
            if self.active == self.target and self.process.matches(self.target):
                return "target"
            return "staged-unactivated"
        return "old"

    def roll_back(self) -> None:
        """Undo everything back to the old release."""
        for name in self.file_names:
            self.files[name] = FileState.OLD
        self.active = "release-1429"
        self.verified = "release-1429"
        self.journal.clear()
        self.process = ProcessSnapshot(ProcHealth.STARTED_STALE, "release-1429")
        self.rollbacks += 1


class Scheduler:
    """Runs per-node generator tasks on one virtual clock.

    Each task yields the milliseconds it needs before being resumed; the
    scheduler always advances to the earliest waker, so unrelated nodes and
    batches make progress concurrently and a stalled node stalls only
    itself.
    """

    def __init__(self) -> None:
        self.now = 0.0
        self._heap: List[Tuple[float, int, str, object, Generator]] = []
        self._seq = itertools.count()
        self.finished: List[Tuple[str, object]] = []

    def submit(self, key: str, payload: object, gen: Generator, start_at: float) -> None:
        heapq.heappush(self._heap, (start_at, next(self._seq), key, payload, gen))

    def run(self) -> List[Tuple[str, object]]:
        while self._heap:
            at, _, key, payload, gen = heapq.heappop(self._heap)
            if at > self.now:
                self.now = at
            try:
                delay = gen.send(None)
            except StopIteration:
                self.finished.append((key, payload))
                continue
            heapq.heappush(
                self._heap, (self.now + delay, next(self._seq), key, payload, gen)
            )
        return self.finished
