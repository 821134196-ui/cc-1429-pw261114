#!/usr/bin/env python3
"""Print the two-policy comparison trace and summary."""

from __future__ import annotations

import argparse

from batcher.scenarios import compare


def fmt_ms(ms: float) -> str:
    return f"{ms / 1000:.2f}s"


def render(run) -> None:
    print(f"\n=== policy: {run.policy} ===")
    for batch_id, batch in run.batches.items():
        print(f"  {batch_id}  finished at {fmt_ms(batch.finished_at or 0)}"
              f"  paused {fmt_ms(batch.paused_ms)}"
              f"  duplicates {batch.duplicates}")
        for node_id, node in batch.nodes.items():
            status = ("completed" if node.completed
                      else "FAILED" if node.failed else "incomplete")
            print(f"    {node_id}: {status}  final={node.final_state}")
            for event in node.events:
                mark = "DUP" if event.duplicate else "   "
                print(f"      {fmt_ms(event.at_ms):>6} {mark}"
                      f" {event.step.value:<8} {event.receipt:<10} {event.note}")
            for decision in node.decisions:
                print(f"      DECISION {decision.action.value}"
                      f"<{decision.resumed_from or '-'}> {decision.reason}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="store_true", help="print per-event trace")
    args = parser.parse_args()

    runs = compare()
    for run in runs.values():
        if args.trace:
            render(run)

    base = runs["expected_restart"]
    fact = runs["fact_driven"]
    print("\n=== comparison ===")
    print(f"{'metric':<24}{'fact_driven':>14}{'expected_restart':>20}")
    print(f"{'makespan':<24}{fmt_ms(fact.makespan_ms):>14}"
          f"{fmt_ms(base.makespan_ms):>20}")
    print(f"{'paused (blocked)':<24}{fmt_ms(fact.paused_ms):>14}"
          f"{fmt_ms(base.paused_ms):>20}")
    print(f"{'duplicate actions':<24}{fact.duplicates:>14}{base.duplicates:>20}")
    print(f"{'rolled back nodes':<24}{fact.rollbacks:>14}{base.rollbacks:>20}")
    print(f"{'failed nodes':<24}{len(fact.failures):>14}{len(base.failures):>20}")
    print(f"{'inconsistent nodes':<24}{len(fact.inconsistent):>14}"
          f"{len(base.inconsistent):>20}")
    print(f"  fact failed:  {sorted(fact.failures)}")
    print(f"  base failed:  {sorted(base.failures)}")
    print(f"  fact inconsistent: {sorted(fact.inconsistent)}")
    print(f"  base inconsistent: {sorted(base.inconsistent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
