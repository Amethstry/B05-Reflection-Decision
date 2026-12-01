"""Run focused offline checks on the generic runtime support module.

Invoke this probe explicitly from any directory. An optional argument selects
another checkout. The default exit status is 1 when any check fails, including
the boundary checks for issues still open at the time of this handoff.
"""

import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


def reject_nonstandard_number(value):
    raise ValueError(f"Nonstandard JSON number: {value}")


def read_events(output):
    return [json.loads(line, parse_constant=reject_nonstandard_number) for line in output.splitlines()]


class RuntimeContract(unittest.TestCase):
    def test_stopwatch_lap_and_reset(self):
        stopwatch = runtime.Stopwatch()
        with patch.object(runtime.time, "perf_counter", side_effect=[10.0, 10.125, 10.5]):
            stopwatch.start()
            stopwatch.lap("step")
            stopwatch.stop()
        self.assertFalse(stopwatch.is_running)
        self.assertEqual(stopwatch.elapsed_ms(), 500)
        self.assertEqual(stopwatch.laps[0]["elapsed_ms"], 125)
        stopwatch.reset()
        self.assertEqual(stopwatch.elapsed(), 0.0)
        self.assertEqual(stopwatch.laps, [])

    def test_budget_checkpoint_and_resize(self):
        stopwatch = runtime.Stopwatch()
        budget = runtime.TimeBudget(2.0, stopwatch)
        with patch.object(stopwatch, "elapsed", return_value=0.5):
            status = budget.checkpoint()
        self.assertEqual((status.remaining_seconds, status.used_ratio, status.is_exhausted), (1.5, 0.25, False))
        with patch.object(stopwatch, "elapsed", return_value=2.5):
            status = budget.checkpoint()
            self.assertEqual((status.remaining_seconds, status.used_ratio, status.is_exhausted), (0.0, 1.0, True))
            budget.resize(None)
            status = budget.checkpoint()
            self.assertEqual((status.remaining_seconds, status.used_ratio, status.is_exhausted), (None, None, False))

    def test_config_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "runtime.json"
            source.write_text('{"max_reflection_rounds": 4}', encoding="utf-8")
            overrides = {"max_reflection_rounds": 5}
            configs = [
                runtime.ConfigLoader(),
                runtime.ConfigLoader(config_path=str(source)),
                runtime.ConfigLoader(overrides, str(source)),
            ]
            with patch.dict(os.environ, {"B05_RT_MAX_REFLECTION_ROUNDS": "6"}):
                configs.append(runtime.ConfigLoader(overrides, str(source)))
        self.assertEqual([cfg.get("max_reflection_rounds") for cfg in configs], [3, 4, 5, 6])

    def test_logger_writes_matching_json_lines(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "events.jsonl"
            with redirect_stdout(output):
                logger = runtime.StructuredLogger(str(target), scene_id="sample")
                try:
                    logger.info("start", phase="entry")
                    logger.warn("limit", phase="checkpoint", remaining_ms=10)
                    logger.error("failed", phase="exit", exc=ValueError("synthetic failure"))
                finally:
                    logger.close()
            self.assertEqual(target.read_text(encoding="utf-8"), output.getvalue())
        events = read_events(output.getvalue())
        self.assertEqual([event["level"] for event in events], ["INFO", "WARN", "ERROR"])
        for event in events:
            self.assertEqual(event["scene_id"], "sample")
            self.assertTrue({"timestamp_iso", "level", "event", "phase", "scene_id"} <= event.keys())
        self.assertEqual(events[1]["remaining_ms"], 10)
        self.assertEqual(events[2]["exc_type"], "ValueError")

    def test_context_lifecycle_and_exception(self):
        @runtime.trace_process
        def step(ctx, fail=False):
            if fail:
                raise ValueError("synthetic failure")
            return "done"

        output = io.StringIO()
        with redirect_stdout(output):
            ctx = runtime.RunContext(config={"scene_id": "sample", "total_budget_seconds": 1.0})
            try:
                self.assertEqual(step(ctx), "done")
                self.assertFalse(ctx.sw.is_running)
                with self.assertRaisesRegex(ValueError, "synthetic failure"):
                    step(ctx=ctx, fail=True)
                self.assertFalse(ctx.sw.is_running)
            finally:
                ctx.close()
        events = read_events(output.getvalue())
        self.assertEqual([event["event"] for event in events], [
            "run_context_init", "process_enter", "process_exit", "process_enter",
            "process_exception", "run_context_close",
        ])


class RuntimeBoundaries(unittest.TestCase):
    def test_nonfinite_budget_is_rejected(self):
        stopwatch = runtime.Stopwatch()
        for value in (float("nan"), float("inf")):
            with self.subTest(operation="constructor", value=value), self.assertRaises(ValueError):
                runtime.TimeBudget(value, stopwatch)
            budget = runtime.TimeBudget(1.0, stopwatch)
            with self.subTest(operation="resize", value=value), self.assertRaises(ValueError):
                budget.resize(value)

    def test_invalid_budget_cannot_emit_nonstandard_json(self):
        output = io.StringIO()
        snapshot = None
        with patch.dict(os.environ, {"B05_RT_TOTAL_BUDGET_SECONDS": "NaN"}), redirect_stdout(output):
            try:
                ctx = runtime.RunContext()
            except ValueError:
                pass
            else:
                try:
                    snapshot = ctx.snapshot()
                finally:
                    ctx.close()
        try:
            read_events(output.getvalue())
            json.dumps(snapshot, allow_nan=False)
        except ValueError as exc:
            self.fail(f"Non-finite budget produced invalid structured output: {exc}")

    def test_log_fields_preserve_fixed_scene_id(self):
        output = io.StringIO()
        logger = runtime.StructuredLogger(scene_id="sample")
        with redirect_stdout(output):
            try:
                logger.info("start", scene_id="other")
            except (ValueError, TypeError):
                return
        self.assertEqual(read_events(output.getvalue())[0]["scene_id"], "sample")

    def test_configuration_log_does_not_echo_dummy_secret(self):
        output = io.StringIO()
        marker = "SYNTHETIC_VALUE_MUST_NOT_APPEAR_IN_LOG"
        with redirect_stdout(output):
            ctx = runtime.RunContext(config={"custom_api_key": marker})
            ctx.close()
        if marker in output.getvalue():
            self.fail("Initialization logs echoed a dummy value from an arbitrary config key.")


def load_runtime(source):
    spec = importlib.util.spec_from_file_location("b05_probe_runtime", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load runtime source {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    with patch.object(sys, "dont_write_bytecode", True):
        spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkout", nargs="?", type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    relative_source = Path("dev/src/processor_runtime.py")
    source = args.checkout / relative_source
    if not source.is_file():
        parser.error(f"Cannot find {relative_source.as_posix()} in the selected checkout.")
    print(f"Runtime SHA-256: {hashlib.sha256(source.read_bytes()).hexdigest()}", flush=True)
    print(f"Python: {sys.version.split()[0]}", flush=True)
    global runtime
    with patch.dict(os.environ, {}, clear=True):
        runtime = load_runtime(source)
        suite = unittest.TestSuite(
            unittest.defaultTestLoader.loadTestsFromTestCase(test_case)
            for test_case in (RuntimeContract, RuntimeBoundaries)
        )
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
