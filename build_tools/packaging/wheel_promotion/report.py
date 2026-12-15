# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The JSON report of a promotion run, and what is printed about it."""

import dataclasses
import json
from collections import Counter
from pathlib import Path

from promotion_common import BYTES_PER_GIB, json_value, now_utc
from wheel_promotion.plan import Action, WheelPlan


def summarize(plan: WheelPlan) -> dict:
    """Counts and bytes by action, product and status, plus bytes promoted and run duration."""
    by_action = {}
    by_product = {}
    for entry in plan.entries:
        for totals, name in (
            (by_action, entry.action.value),
            (by_product, entry.product),
        ):
            counts = totals.setdefault(name, {"packages": 0, "bytes": 0})
            counts["packages"] += 1
            counts["bytes"] += entry.source.size
    end = plan.completed_at or now_utc()
    return {
        "packages": len(plan.entries),
        "bytes": sum(e.source.size for e in plan.entries),
        "bytes_uploaded": sum(e.promoted_size or 0 for e in plan.entries),
        "by_action": by_action,
        "by_product": by_product,
        "by_status": Counter(entry.status for entry in plan.entries),
        "duration_seconds": round((end - plan.started_at).total_seconds(), 1),
    }


def write_report(plan: WheelPlan, path: Path) -> None:
    """Writes the plan and results as JSON; called after every package and on failures, via a rename so it is never half written."""
    report = {**dataclasses.asdict(plan), "summary": summarize(plan)}
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(report, indent=2, default=json_value) + "\n")
    partial.replace(path)


def print_plan(plan: WheelPlan) -> None:
    """Prints the totals per product and action, and every package that will not simply be promoted."""
    mode = "EXECUTE" if plan.execute else "DRY RUN"
    print(
        f"[{mode}] {plan.source_version} -> {plan.promoted_version} ({plan.index}): "
        f"s3://therock-repo-amd-rc-<product> -> s3://therock-repo-amd-stable-staging-<product>"
    )
    if plan.include_globs:
        print(f"  only packages matching: {', '.join(plan.include_globs)}")
    if plan.exclude_globs:
        print(f"  except packages matching: {', '.join(plan.exclude_globs)}")
    for entry in plan.entries:
        if entry.action is not Action.PROMOTE:
            print(f"  {entry.action.value:<14} {entry.dest_key}")
    summary = summarize(plan)
    for product, counts in summary["by_product"].items():
        print(
            f"  {product}: {counts['packages']} packages, {counts['bytes'] / BYTES_PER_GIB:.2f} GiB"
        )
    for action, counts in summary["by_action"].items():
        print(f"  {action}: {counts['packages']}")


def print_result(plan: WheelPlan) -> None:
    """Prints the one-line outcome of the run."""
    summary = summarize(plan)
    statuses = summary["by_status"]
    counts = ", ".join(
        f"{name} {statuses[name]}"
        for name in ("promoted", "skipped", "failed", "planned")
        if statuses.get(name)
    )
    print(
        f"{plan.status}: {counts} of {summary['packages']} packages "
        f"({summary['bytes_uploaded'] / BYTES_PER_GIB:.2f} GiB uploaded), {summary['duration_seconds']}s"
    )
