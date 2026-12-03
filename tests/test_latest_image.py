import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


utils = load('latest_adapter_test.utils', ROOT / 'facefusion_api/utils.py')
sys.modules['latest_adapter_test.api.utils'] = utils
memory = types.ModuleType('latest_adapter_test.api.memory')
memory.reserve_latest_memory = lambda: None
sys.modules[memory.__name__] = memory
package = types.ModuleType('latest_adapter_test')
package.__path__ = [str(ROOT)]
sys.modules[package.__name__] = package
engine = types.ModuleType('latest_adapter_test.facefusion_engine')
engine.run = lambda request: []
sys.modules[engine.__name__] = engine
adapter = load('latest_adapter_test.api.nodes.latest_image', ROOT / 'facefusion_api/nodes/latest_image.py')


class LatestAdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = types.SimpleNamespace(models_dir=self.tmp.name)
        self.ort = types.SimpleNamespace(get_available_providers=lambda: ['ROCMExecutionProvider', 'CPUExecutionProvider'])
        from unittest.mock import Mock
        self.memory = types.SimpleNamespace(unload_all_models=Mock(), soft_empty_cache=Mock())
        self.modules = patch.dict(sys.modules, {'folder_paths': self.folder, 'onnxruntime': self.ort,
                                              'comfy': types.SimpleNamespace(model_management=self.memory)})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.request = None

    def engine(self, request, **kwargs):
        self.request = request
        records = []
        for task in request['tasks']:
            frame = task['target'].copy()
            frame[0, 0, 0] = 128
            records.append({'frame': frame, 'faces': 1, 'status': 'success', 'sessions': []})
        return records

    def test_batch_keeps_target_order_and_hdr_outside_modified_pixel(self):
        source = torch.rand(1, 3, 3, 3)
        target = torch.full((2, 3, 3, 3), 4.)
        target[1, 1, 1] = -0.5
        with patch.object(adapter.facefusion_engine, 'run', self.engine):
            result, = adapter.FaceFusionLatestImage.process(source, target, mask_preset='full-preserve-mouth')
        self.assertEqual(len(self.request['tasks']), 2)
        self.assertEqual(self.request['provider'], 'rocm')
        self.memory.unload_all_models.assert_not_called()
        self.memory.soft_empty_cache.assert_not_called()
        self.assertEqual(self.request['tasks'][0]['settings']['face_mask_regions'], ['skin', 'nose'])
        torch.testing.assert_close(result[:, 1:, :, :], target[:, 1:, :, :], rtol=0, atol=0)
        self.assertGreater(float(result[:, 0, 0, 2].min()), 3.)
        self.assertEqual(result.shape, target.shape)

    def test_explicit_cpu_does_not_follow_auto_gpu_preference(self):
        image = torch.rand(1, 3, 3, 3)
        with patch.object(adapter.facefusion_engine, 'run', self.engine):
            adapter.FaceFusionLatestImage.process(image, image, execution_provider='cpu')
        self.assertEqual(self.request['provider'], 'cpu')
        self.memory.unload_all_models.assert_not_called()

    def test_compare_expands_targets_in_declared_preset_order(self):
        image = torch.rand(2, 3, 3, 3)
        with patch.object(adapter.facefusion_engine, 'run', self.engine):
            result = adapter.FaceFusionCompareImage.process(image[:1], image,
                '[{"mask_preset":"box"},{"mask_preset":"full-preserve-mouth"}]')
        output, measurements = result['result']
        self.assertEqual(output.shape[0], 4)
        self.assertEqual([t['target_index'] for t in self.request['tasks']], [0, 0, 1, 1])
        self.assertEqual(self.request['tasks'][0]['settings']['face_mask_types'], ['box'])
        self.assertEqual(self.request['tasks'][1]['settings']['face_mask_regions'], ['skin', 'nose'])
        self.assertTrue(self.request['continue_on_error'])

    def test_compare_rejects_bad_options_before_starting_inference(self):
        image = torch.rand(1, 3, 3, 3)
        for options in ['[]', '[{"mask_preset":"invalid"}]', '[{"face_swapper_weight":2}]', '[{"unknown":true}]']:
            with self.subTest(options=options), patch.object(adapter.facefusion_engine, 'run') as child:
                with self.assertRaises(ValueError):
                    adapter.FaceFusionCompareImage.process(image, image, options)
                child.assert_not_called()

    def test_engine_failure_is_visible_instead_of_unchanged_success(self):
        with patch.object(adapter.facefusion_engine, 'run', side_effect=RuntimeError('No faces detected')):
            with self.assertRaisesRegex(RuntimeError, 'No faces detected'):
                adapter.FaceFusionLatestImage.process(torch.rand(1, 3, 3, 3), torch.rand(1, 3, 3, 3))

    def test_failed_comparison_variant_does_not_shift_target_alignment(self):
        image = torch.rand(2, 3, 3, 3)
        def partly_failed(request, **kwargs):
            records = self.engine(request)
            records[1] = {'error': 'bad variant'}
            return records
        with patch.object(adapter.facefusion_engine, 'run', partly_failed):
            result = adapter.FaceFusionCompareImage.process(image[:1], image,
                '[{"mask_preset":"box"},{"mask_preset":"full"}]')
        output, metadata = result['result']
        self.assertEqual(len(output), 3)
        self.assertEqual(len(json.loads(metadata)), 4)
        torch.testing.assert_close(output[1, 1:], image[1, 1:], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
