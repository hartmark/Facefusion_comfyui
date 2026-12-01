import importlib.util
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

spec = importlib.util.spec_from_file_location('new_score_cache', Path(__file__).resolve().parents[1] / 'facefusion_score_cache.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class LatestScoreCacheTests(unittest.TestCase):
    def test_exact_input_and_model_identity_required(self):
        cache = module.RawScoreCache()
        session = object()
        frame = np.array([1., 2.], dtype=np.float32)
        forward = Mock(return_value=np.array([.15, .55]))
        first = cache.run(session, 'model', frame, forward)
        np.testing.assert_array_equal(cache.run(session, 'model', frame.copy(), forward), first)
        self.assertEqual(forward.call_count, 1)
        cache.run(object(), 'model', frame, forward)
        cache.run(session, 'other-model', frame, forward)
        cache.run(session, 'model', frame + .01, forward)
        cache.run(session, 'model', frame.reshape(1, 2), forward)
        cache.run(session, 'model', frame.astype(np.float64), forward)
        self.assertEqual(forward.call_count, 6)

    def test_results_cannot_mutate_cache(self):
        cache = module.RawScoreCache()
        session = object()
        forward = Mock(return_value=np.array([.15, .55]))
        result = cache.run(session, 'model', np.zeros(2), forward)
        result[0] = 100
        np.testing.assert_array_equal(cache.run(session, 'model', np.zeros(2), forward), [.15, .55])

    def test_failed_inference_retries(self):
        cache = module.RawScoreCache()
        session = object()
        forward = Mock(side_effect=[RuntimeError('transient'), np.array([.1])])
        with self.assertRaises(RuntimeError):cache.run(session, 'model', np.zeros(1), forward)
        np.testing.assert_array_equal(cache.run(session, 'model', np.zeros(1), forward), [.1])

    def test_three_source_models_survive_changing_targets(self):
        cache = module.RawScoreCache()
        sessions = [object() for _ in range(3)]
        source = Mock(return_value=np.array([.1]))
        for target in range(20):
            for i, session in enumerate(sessions):cache.run(session, str(i), np.zeros(1), source)
            for i, session in enumerate(sessions):cache.run(session, str(i), np.array([target+1]), lambda: np.array([.2]))
        self.assertEqual(source.call_count, 3)
        self.assertLessEqual(len(cache.values), 6)
        cache.clear()
        self.assertFalse(cache.values)


if __name__ == '__main__':unittest.main()
