"""Node-state model for the batch deployment executor.

The executor never trusts what it *thinks* it told a node.  After a
connection loss it derives the node's reconciliation action purely from
observed facts: the process snapshot, the on-disk file states, the
activation pointer, the last healthy verify, and the confirmed-step journal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


OLD_RELEASE = "release-1429"


class ReconAction(str, Enum):
    """What the controller decides to do with an interrupted node."""

    FORWARD = "forward"        # effect not present: re-run from the journal
    AWAIT_ACK = "await_ack"    # effect already present: confirm in place
    ROLLBACK = "rollback"      # contradictory/partial state: undo


class ProcHealth(str, Enum):
    DOWN = "down"
    STARTED = "started"              # running, serving the target release
    STARTED_STALE = "started_stale"  # running the old release
    FAILED_CRASH = "failed_crash"    # exited non-zero
    WILDCARD = "wildcard"            # running an unidentifiable release


class FileState(str, Enum):
    OLD = "old"
    NEW = "new"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


class StepName(str, Enum):
    STAGE = "stage"
    ACTIVATE = "activate"
    RESTART = "restart"
    VERIFY = "verify"


ALL_STEPS: List[StepName] = [
    StepName.STAGE,
    StepName.ACTIVATE,
    StepName.RESTART,
    StepName.VERIFY,
]


@dataclass(frozen=True)
class ProcessSnapshot:
    """What a probe observed about the service process.

    ``release`` is the release id the *running* process was started from;
    ``None`` when the process is down.
    """

    health: ProcHealth
    release: Optional[str]

    def matches(self, target_release: str) -> bool:
        return (
            self.health is ProcHealth.STARTED and self.release == target_release
        )


@dataclass(frozen=True)
class FileSnapshot:
    files: Dict[str, FileState]

    def all_new(self) -> bool:
        return bool(self.files) and all(s is FileState.NEW for s in self.files.values())

    def all_old(self) -> bool:
        return all(s is FileState.OLD for s in self.files.values())

    def partial(self) -> List[str]:
        return sorted(
            name
            for name, state in self.files.items()
            if state in (FileState.PARTIAL, FileState.UNKNOWN)
        )


@dataclass
class ProbeReport:
    """A full observation of one node, taken after (re)connecting."""

    node_id: str
    process: ProcessSnapshot
    files: FileSnapshot
    active: str = OLD_RELEASE          # activation pointer
    verified: str = OLD_RELEASE        # last successful health verify
    confirmed_steps: List[StepName] = field(default_factory=list)
    last_error: Optional[str] = None

    def confirmed_through(self) -> int:
        """Number of contiguous confirmed steps from the start of the plan."""
        index = 0
        for step in ALL_STEPS:
            if step in self.confirmed_steps:
                index += 1
            else:
                break
        return index

    def confirmed_step(self, step: StepName) -> bool:
        return step in self.confirmed_steps

@dataclass(frozen=True)
class Outcome:
    """Result of reconciling a single node."""

    node_id: str
    action: ReconAction
    resumed_from: Optional[str]
    reason: str

    @property
    def failed(self) -> bool:
        return self.action is ReconAction.ROLLBACK
