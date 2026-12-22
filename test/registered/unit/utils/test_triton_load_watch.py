"""Unit tests for srt/utils/triton_load_watch.py: what a kernel's first load during serving does."""

import unittest
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.utils import triton_load_watch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class TestLateTritonLoad(CustomTestCase):
    def _load(self, free_gb, serving=True, capturing=False):
        """Run the load hook with ``free_gb`` as the successive free-memory readings."""
        readings = iter(free_gb)
        with (
            patch.object(triton_load_watch, "_serving_started", serving),
            patch.object(
                triton_load_watch,
                "_free_device_memory_gb",
                side_effect=lambda: next(readings),
            ),
            patch.object(triton_load_watch.torch.cuda, "empty_cache") as empty_cache,
            patch.object(
                triton_load_watch.torch.cuda,
                "is_current_stream_capturing",
                return_value=capturing,
            ),
            patch.object(triton_load_watch.logger, "warning") as warning,
        ):
            triton_load_watch._on_kernel_load(None, None, "kernel", {}, "hash")
        return empty_cache.call_count, warning.call_count

    def test_low_memory_releases_the_torch_cache(self):
        self.assertEqual(self._load([0.13, 1.6]), (1, 0))

    def test_warns_when_the_cache_did_not_help(self):
        self.assertEqual(self._load([0.13, 0.2]), (1, 1))

    def test_enough_memory_keeps_the_cache(self):
        self.assertEqual(self._load([1.5]), (0, 0))

    def test_unknown_free_memory_keeps_the_cache(self):
        self.assertEqual(self._load([None]), (0, 0))

    def test_never_during_graph_capture(self):
        self.assertEqual(self._load([0.13], capturing=True), (0, 1))

    def test_nothing_before_serving(self):
        self.assertEqual(self._load([], serving=False), (0, 0))

    def test_crash_mode_raises_without_releasing(self):
        with envs.SGLANG_CRASH_ON_TRITON_LOAD_AFTER_READY.override(True):
            with self.assertRaisesRegex(RuntimeError, "after serving started"):
                self._load([1.5])


if __name__ == "__main__":
    unittest.main()
