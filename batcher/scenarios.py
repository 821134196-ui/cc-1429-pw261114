"""End-to-end scenarios: two concurrent batches, partial failures, late
receipts -- run against both policies and compare.

Fault inventory (all deterministic):

batch A (t=0)
  a1 clean                         -- control
  a2 STAGE lands, link drops 3s,
     receipt lost                  -- files new, activate/restart not run.
                                     Fact: confirm stage in place, resume
                                     at activate.  Baseline: repeat stage,
                                     force restart.
  a3 ACTIVATE lands half the files,
     link drops 2s                 -- half-swapped release -> ROLLBACK /
     partial failure                  (partial failure) for the fact policy;
                                     baseline promotes the corrupt node.

batch B (t=1.8s, overlapping A)
  b1 RESTART lands fully, link
     drops 2s, receipt lost        -- new service already healthy.  Fact:
                                     confirm restart in place.  Baseline:
                                     repeat restart on a healthy service.
  b2 STAGE lands, receipt delayed
     2.5s                          -- fact waits for the receipt.  Baseline:
                                     repeats stage because it is not
                                     immediate.
  b3 RESTART crashes the service   -- partial failure; both roll back.
  b4 VERIFY lands, link drops 2s,
     receipt lost                  -- everything already done on the node.
                                     Fact: AWAIT_ACK, no step re-run.
                                     Baseline: force-restart a finished
                                     node.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .executor import BatchResult, Executor, NodeResult
from .model import StepName
from .sim import Fault, Scheduler, SimNode

FILES = ["bin/batcher-service", "etc/batcher.conf", "lib/plugin.so"]
TARGET = "release-1429+1"

BATCH_START = {"batch-A": 0.0, "batch-B": 1800.0}


def build_nodes(tag: str) -> Dict[str, List[SimNode]]:
    suffix = f"-{tag}"
    return {
        "batch-A": [
            SimNode(f"a1{suffix}", TARGET, FILES),
            SimNode(
                f"a2{suffix}", TARGET, FILES,
                faults={(StepName.STAGE, 0): Fault(
                    effect="full", downtime_ms=3000, ack="lost")},
            ),
            SimNode(
                f"a3{suffix}", TARGET, FILES,
                faults={(StepName.ACTIVATE, 0): Fault(
                    effect="partial", downtime_ms=2000, ack="lost")},
            ),
        ],
        "batch-B": [
            SimNode(
                f"b1{suffix}", TARGET, FILES,
                faults={(StepName.RESTART, 0): Fault(
                    effect="full", downtime_ms=2000, ack="lost")},
            ),
            SimNode(
                f"b2{suffix}", TARGET, FILES,
                faults={(StepName.STAGE, 0): Fault(
                    effect="full", ack="delayed:2500")},
            ),
            SimNode(
                f"b3{suffix}", TARGET, FILES,
                faults={(StepName.RESTART, 0): Fault(crash=True)},
            ),
            SimNode(
                f"b4{suffix}", TARGET, FILES,
                faults={(StepName.VERIFY, 0): Fault(
                    effect="full", downtime_ms=2000, ack="lost")},
            ),
        ],
    }


@dataclass
class PolicyRun:
    policy: str
    batches: Dict[str, BatchResult]

    @property
    def nodes(self) -> Dict[str, NodeResult]:
        out: Dict[str, NodeResult] = {}
        for batch in self.batches.values():
            out.update(batch.nodes)
        return out

    @property
    def makespan_ms(self) -> float:
        ends = [b.finished_at for b in self.batches.values() if b.finished_at]
        return max(ends) if ends else 0.0

    @property
    def duplicates(self) -> int:
        return sum(b.duplicates for b in self.batches.values())

    @property
    def paused_ms(self) -> float:
        return sum(b.paused_ms for b in self.batches.values())

    @property
    def failures(self) -> List[str]:
        return [n for n, r in self.nodes.items() if r.failed]

    @property
    def inconsistent(self) -> List[str]:
        """Nodes whose final on-disk/process state is not a clean target."""
        return [
            n for n, r in self.nodes.items()
            if r.final_state in ("half-swapped", "bad-activation",
                                 "unknown-release", "crash-loop")
        ]

    @property
    def decisions(self) -> Dict[str, List[str]]:
        return {
            n: [d.action.value for d in r.decisions]
            for n, r in self.nodes.items()
        }

    @property
    def rollbacks(self) -> int:
        return len(self.failures)


def run_policy(policy: str) -> PolicyRun:
    scheduler = Scheduler()
    executor = Executor(TARGET)
    executor.clock = scheduler
    nodes = build_nodes(policy)
    results: Dict[str, NodeResult] = {}
    for batch_id, batch_nodes in nodes.items():
        for node in batch_nodes:
            result = NodeResult(node.node_id, batch_id)
            results[node.node_id] = result
            scheduler.submit(
                node.node_id, (batch_id, node),
                executor.run(policy, node, result),
                start_at=BATCH_START[batch_id],
            )
    scheduler.run()
    node_by_id = {n.node_id: n for ns in nodes.values() for n in ns}
    batches: Dict[str, BatchResult] = {}
    for node_id, result in results.items():
        result.final_state = node_by_id[node_id].consistency()
        batch = batches.setdefault(result.batch_id, BatchResult(result.batch_id))
        batch.nodes[node_id] = result
    return PolicyRun(policy, batches)


def compare() -> Dict[str, PolicyRun]:
    return {
        "fact_driven": run_policy("fact_driven"),
        "expected_restart": run_policy("expected_restart"),
    }
