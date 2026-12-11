import contextlib
import io
import json
import os
import tempfile
import unittest
from multi_model_task_router import (
    ModelProfile,
    ModelTier,
    RouterPolicy,
    RoutingError,
    TaskRouter,
    TaskSignal,
    TaskType,
)
from multi_model_task_router.cli import main


class TestMultiModelTaskRouter(unittest.TestCase):
    def test_routes_mechanical_edit_to_fast_open_and_saves_cost(self):
        router = TaskRouter.with_default_catalog()
        dec = router.route(
            TaskSignal(
                task_id="fmt-1",
                prompt="Rename variable and format docstring",
                task_type=TaskType.DOC_FORMAT,
                context_tokens=1200,
                expected_output_tokens=300,
                files_touched=1,
            )
        )
        self.assertEqual(dec.tier, ModelTier.FAST_OPEN)
        self.assertGreater(dec.savings_usd, 0.0)
        self.assertFalse(dec.escalated)

    def test_routes_distributed_architecture_to_frontier(self):
        router = TaskRouter.with_default_catalog()
        dec = router.route(
            TaskSignal(
                task_id="arch-1",
                prompt="Design distributed consensus migration invariant with backward compatibility",
                task_type=TaskType.ARCHITECTURE,
                context_tokens=45000,
                expected_output_tokens=2000,
                files_touched=10,
                cross_module_deps=5,
            )
        )
        self.assertEqual(dec.tier, ModelTier.FRONTIER_REASONING)
        self.assertGreaterEqual(dec.complexity.total_score, 0.68)

    def test_retry_count_escalates_tier(self):
        router = TaskRouter.with_default_catalog()
        first = router.route(TaskSignal("r0", "Simple code edit", TaskType.CODE_EDIT, retry_count=0))
        second = router.route(TaskSignal("r1", "Simple code edit", TaskType.CODE_EDIT, retry_count=1))
        self.assertEqual(first.tier, ModelTier.FAST_OPEN)
        self.assertEqual(second.tier, ModelTier.BALANCED)
        self.assertTrue(second.escalated)

    def test_respects_context_window_and_latency_constraints(self):
        router = TaskRouter.with_default_catalog()
        dec = router.route(
            TaskSignal(
                task_id="huge-ctx",
                prompt="Summarize long log",
                task_type=TaskType.DOC_FORMAT,
                context_tokens=300000,
                expected_output_tokens=1000,
            )
        )
        self.assertIn(dec.selected_model, ("gemini-2.5-flash", "gemini-2.5-pro"))

        with self.assertRaises(RoutingError):
            router.route(TaskSignal("impossible", "edit", max_latency_ms=10))

    def test_batch_routing_aggregates_savings_and_tier_counts(self):
        router = TaskRouter.with_default_catalog()
        batch = router.route_batch([
            TaskSignal("a", "Rename symbol", TaskType.DOC_FORMAT, context_tokens=2000),
            TaskSignal("b", "Plan migration architecture across concurrency layers", TaskType.ARCHITECTURE, context_tokens=30000, files_touched=8, cross_module_deps=4),
        ])
        self.assertEqual(len(batch.decisions), 2)
        self.assertGreater(batch.savings_pct, 10.0)
        self.assertEqual(sum(batch.tier_counts.values()), 2)

    def test_cli_demo_and_file_mode(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["total_tasks"], 3)
        self.assertGreater(data["total_savings_usd"], 0.0)

        tasks = [{"task_id": "x", "prompt": "Fix typo", "task_type": "doc_format"}]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(tasks, fh)
            path = fh.name
        try:
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = main(["--file", path, "--budget-pressure"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["total_tasks"], 1)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
