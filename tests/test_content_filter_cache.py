import importlib.util
import sys
import threading
import unittest
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


FILTER_DIR = Path(__file__).resolve().parents[1] / "content_filter"
sys.path.insert(0, str(FILTER_DIR))
spec = importlib.util.spec_from_file_location("filter_cache_test_module", FILTER_DIR / "content_filter.py")
content_filter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(content_filter)


class Session:
    def __init__(self):
        self.calls = 0
        self.fail = False

    def run(self, outputs, inputs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("transient inference failure")
        return [inputs["input"].copy()]


class ContentFilterCacheTests(unittest.TestCase):
    def setUp(self):
        self.filter = object.__new__(content_filter.ContentFilter)
        self.filter._results = OrderedDict()
        self.filter._results_lock = threading.Lock()
        self.session = Session()
        self.filter.sessions = {"model": self.session}
        self.image = np.arange(12, dtype=np.float32).reshape(1, 3, 2, 2)

    def run_model(self, image=None):
        return self.filter._run_model("model", self.image if image is None else image)

    def test_equal_input_hits(self):
        first = self.run_model()
        second = self.run_model(self.image.copy())
        np.testing.assert_array_equal(first, second)
        self.assertEqual(self.session.calls, 1)

    def test_changed_input_misses(self):
        self.run_model()
        self.image.flat[0] = 42
        np.testing.assert_array_equal(self.run_model(), self.image)
        self.assertEqual(self.session.calls, 2)

    def test_shape_and_dtype_participate(self):
        self.run_model()
        self.run_model(self.image.reshape(1, 12))
        self.run_model(self.image.view(np.int32))
        self.assertEqual(self.session.calls, 3)

    def test_strided_input_with_equal_values_hits(self):
        storage = np.zeros((1, 3, 2, 4), dtype=np.float32)
        storage[..., ::2] = self.image
        self.run_model()
        np.testing.assert_array_equal(self.run_model(storage[..., ::2]), self.image)
        self.assertEqual(self.session.calls, 1)

    def test_replaced_model_misses(self):
        self.run_model()
        replacement = Session()
        self.filter.sessions["model"] = replacement
        self.run_model()
        self.assertEqual(replacement.calls, 1)

    def test_models_do_not_share_results(self):
        self.run_model()
        self.filter.sessions["other"] = Session()
        self.filter._run_model("other", self.image)
        self.assertEqual(self.filter.sessions["other"].calls, 1)

    def test_failure_is_not_cached(self):
        self.session.fail = True
        with self.assertRaises(RuntimeError):
            self.run_model()
        self.assertFalse(self.filter._results)
        self.session.fail = False
        self.run_model()
        self.assertEqual(self.session.calls, 2)

    def test_bounded_lru(self):
        for offset in range(7):
            self.run_model(self.image + offset)
        self.assertEqual(len(self.filter._results), 6)
        self.run_model(self.image + 1)
        self.assertEqual(self.session.calls, 7)
        self.run_model(self.image)
        self.assertEqual(self.session.calls, 8)

    def test_concurrent_equal_input_runs_once(self):
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: self.run_model(self.image.copy()), range(12)))
        self.assertEqual(self.session.calls, 1)
        for result in results:
            np.testing.assert_array_equal(result, self.image)

    def test_recurring_source_survives_new_targets(self):
        self.filter.sessions = {name: Session() for name in ("a", "b", "c")}
        for offset in range(3):
            for frame in (self.image, self.image + offset + 1):
                for name in self.filter.sessions:
                    self.filter._run_model(name, frame)
        self.assertEqual(sum(session.calls for session in self.filter.sessions.values()), 12)
        self.assertEqual(len(self.filter._results), 6)


if __name__ == "__main__":
    unittest.main()
