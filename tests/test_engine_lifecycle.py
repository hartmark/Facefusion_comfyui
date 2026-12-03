"""Exercise ownership/invalidation without loading production model weights."""
import gc
import importlib
import os
import sys
import tempfile
import types
import unittest
import weakref
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
package = types.ModuleType('inprocess_engine_test')
package.__path__ = [str(ROOT)]
sys.modules[package.__name__] = package
engine = importlib.import_module(package.__name__ + '.facefusion_engine')
cache_module = importlib.import_module(package.__name__ + '.facefusion_score_cache')


class EngineLifecycleTests(unittest.TestCase):
    def test_asset_replacement_invalidates_even_with_same_size_and_mtime(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.onnx'
            path.write_bytes(b'old')
            previous = engine._assets(directory)
            stamp = path.stat().st_mtime_ns
            replacement = path.with_suffix('.tmp')
            replacement.write_bytes(b'new')
            os.utime(replacement, ns=(stamp, stamp))
            replacement.replace(path)
            self.assertNotEqual(engine._assets(directory), previous)

    def test_release_removes_score_cache_references_and_both_pool_contexts(self):
        class Session:
            pass
        session = Session()
        reference = weakref.ref(session)
        cache = cache_module.RawScoreCache()
        cache.run(session, 'classifier', np.zeros(1), lambda: np.ones(1))
        manager = types.SimpleNamespace(INFERENCE_POOL_SET={'cli': {'x': {'model': session}},
                                                           'ui': {'x': {'model': session}}},
                                        resolve_static_inference_providers=types.SimpleNamespace(cache_clear=Mock()))
        store = types.SimpleNamespace(clear_faces=Mock())
        initializer = types.SimpleNamespace(cache_clear=Mock())
        facefusion = types.ModuleType('facefusion')
        facefusion.face_store = store
        helper = types.ModuleType('facefusion.model_helper')
        helper.get_static_model_initializer = initializer
        del session
        with patch.dict(sys.modules, {'facefusion': facefusion, 'facefusion.inference_manager': manager,
                                      'facefusion.model_helper': helper}), patch.object(engine, '_SCORE_CACHE', cache):
            self.assertEqual(engine.release_sessions(), 1)
            self.assertEqual(engine.release_sessions(), 0)
        gc.collect()
        self.assertIsNone(reference())
        self.assertFalse(cache.values)
        self.assertEqual(manager.INFERENCE_POOL_SET, {'cli': {}, 'ui': {}})
        initializer.cache_clear.assert_called()
        store.clear_faces.assert_called()

    def test_gpu_reclaim_preserves_cpu_classifier_sessions_and_scores(self):
        class Session:
            def __init__(self, providers):self.providers=providers
            def get_providers(self):return self.providers
        cpu=Session(['CPUExecutionProvider']);gpu=Session(['ROCMExecutionProvider','CPUExecutionProvider'])
        cpu_ref,gpu_ref=weakref.ref(cpu),weakref.ref(gpu)
        cache=cache_module.RawScoreCache()
        cache.run(cpu,'guard',np.zeros(1),lambda:np.ones(1))
        manager=types.SimpleNamespace(INFERENCE_POOL_SET={'cli':{'guard':{'cpu':cpu},'face':{'gpu':gpu}},'ui':{}},resolve_static_inference_providers=types.SimpleNamespace(cache_clear=Mock()))
        facefusion=types.ModuleType('facefusion');facefusion.face_store=types.SimpleNamespace(clear_faces=Mock())
        helper=types.ModuleType('facefusion.model_helper');helper.get_static_model_initializer=types.SimpleNamespace(cache_clear=Mock())
        del cpu,gpu
        with patch.dict(sys.modules,{'facefusion':facefusion,'facefusion.inference_manager':manager,'facefusion.model_helper':helper}),patch.object(engine,'_SCORE_CACHE',cache):
            self.assertEqual(engine.release_sessions(gpu_only=True),1)
            self.assertIsNone(gpu_ref())
            self.assertIsNotNone(cpu_ref())
            self.assertTrue(cache.values)
            self.assertEqual(list(manager.INFERENCE_POOL_SET['cli']),['guard'])
            self.assertEqual(engine.release_sessions(),1)
            self.assertIsNone(cpu_ref())
            self.assertFalse(cache.values)


if __name__ == '__main__':
    unittest.main()
