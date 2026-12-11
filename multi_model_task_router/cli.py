"""CLI for Multi-Model Task Router."""
import argparse
import json
from typing import Any, Dict, List, Optional
from .core import RouterPolicy, TaskRouter, TaskSignal, TaskType

_DEMO_TASKS: List[Dict[str, Any]] = [
    {
        "task_id": "step-1-plan",
        "prompt": "Design distributed lock migration architecture and safety invariant",
        "task_type": "architecture",
        "context_tokens": 36000,
        "expected_output_tokens": 2200,
        "files_touched": 8,
        "cross_module_deps": 4,
    },
    {
        "task_id": "step-2-edit",
        "prompt": "Rename internal helper and format docstrings in module",
        "task_type": "doc_format",
        "context_tokens": 1800,
        "expected_output_tokens": 400,
        "files_touched": 1,
    },
    {
        "task_id": "step-3-test",
        "prompt": "Generate unit tests for retry backoff",
        "task_type": "test_generation",
        "context_tokens": 8000,
        "expected_output_tokens": 1000,
        "files_touched": 2,
        "retry_count": 1,
    },
]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Route coding agent tasks across cost/capability model tiers")
    parser.add_argument("--file", help="Path to JSON file containing a list of task signal dicts")
    parser.add_argument("--budget-pressure", action="store_true", help="Enable tighter thresholds to prefer cheaper tiers")
    args = parser.parse_args(argv)

    if args.file:
        with open(args.file, "r", encoding="utf-8") as fh:
            raw_tasks = json.load(fh)
    else:
        raw_tasks = _DEMO_TASKS

    signals = [
        TaskSignal(
            task_id=str(item["task_id"]),
            prompt=str(item["prompt"]),
            task_type=TaskType(item.get("task_type", "code_edit")),
            context_tokens=int(item.get("context_tokens", 2000)),
            expected_output_tokens=int(item.get("expected_output_tokens", 600)),
            files_touched=int(item.get("files_touched", 1)),
            cross_module_deps=int(item.get("cross_module_deps", 0)),
            requires_tools=bool(item.get("requires_tools", False)),
            requires_json_schema=bool(item.get("requires_json_schema", False)),
            retry_count=int(item.get("retry_count", 0)),
            max_latency_ms=item.get("max_latency_ms"),
            min_capability=item.get("min_capability"),
        )
        for item in raw_tasks
    ]

    router = TaskRouter.with_default_catalog(RouterPolicy(budget_pressure=args.budget_pressure))
    report = router.route_batch(signals)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
