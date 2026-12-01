import importlib.util
import json
import subprocess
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
load('latest_adapter_test.facefusion_process', ROOT / 'facefusion_process.py')
adapter = load('latest_adapter_test.api.nodes.latest_image', ROOT / 'facefusion_api/nodes/latest_image.py')


class LatestAdapterTests(unittest.TestCase):
    def setUp(self):
        self.ephemeral = patch.dict(adapter.os.environ, {'FACEFUSION_EPHEMERAL': '1'})
        self.ephemeral.start()
        self.addCleanup(self.ephemeral.stop)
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

    def child(self, arguments, **options):
        self.options = options
        self.assertEqual(arguments[0], sys.executable)
        self.assertTrue(arguments[1].endswith('facefusion_worker.py'))
        self.request = json.loads(Path(arguments[2]).read_text())
        for task in self.request['tasks']:
            frame = cv2.imread(task['target'])
            frame[0, 0, 0] = 128
            cv2.imwrite(task['output'], frame)
        return types.SimpleNamespace(returncode=0, communicate=lambda **kw: ('', ''))

    def test_batch_keeps_target_order_and_hdr_outside_modified_pixel(self):
        source = torch.rand(1, 3, 3, 3)
        target = torch.full((2, 3, 3, 3), 4.)
        target[1, 1, 1] = -0.5
        with patch.object(adapter.subprocess, 'Popen', self.child):
            result, = adapter.FaceFusionLatestImage.process(source, target, mask_preset='full-preserve-mouth')
        self.assertEqual(len(self.request['tasks']), 2)
        self.assertEqual(self.request['provider'], 'rocm')
        self.memory.unload_all_models.assert_called_once()
        self.memory.soft_empty_cache.assert_called_once()
        self.assertEqual(self.request['tasks'][0]['settings']['face_mask_regions'], ['skin', 'nose'])
        torch.testing.assert_close(result[:, 1:, :, :], target[:, 1:, :, :], rtol=0, atol=0)
        self.assertGreater(float(result[:, 0, 0, 2].min()), 3.)
        self.assertEqual(result.shape, target.shape)

    def test_explicit_cpu_does_not_follow_auto_gpu_preference(self):
        image = torch.rand(1, 3, 3, 3)
        with patch.object(adapter.subprocess, 'Popen', self.child):
            adapter.FaceFusionLatestImage.process(image, image, execution_provider='cpu')
        self.assertEqual(self.request['provider'], 'cpu')
        self.memory.unload_all_models.assert_not_called()

    def test_torch_wait_shim_removed_only_from_child_environment(self):
        value = '/lib/libjemalloc.so.2:/usr/local/lib/hsa-gentle-wait.so'
        image = torch.rand(1, 3, 3, 3)
        with patch.dict(adapter.os.environ, {'LD_PRELOAD': value}), patch.object(adapter.subprocess, 'Popen', self.child):
            adapter.FaceFusionLatestImage.process(image, image)
            self.assertEqual(adapter.os.environ['LD_PRELOAD'], value)
        self.assertEqual(self.options['env']['LD_PRELOAD'], '/lib/libjemalloc.so.2')

    def test_compare_expands_targets_in_declared_preset_order(self):
        image = torch.rand(2, 3, 3, 3)
        with patch.object(adapter.subprocess, 'Popen', self.child):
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
            with self.subTest(options=options), patch.object(adapter.subprocess, 'Popen') as child:
                with self.assertRaises(ValueError):
                    adapter.FaceFusionCompareImage.process(image, image, options)
                child.assert_not_called()

    def test_worker_failure_is_visible_instead_of_unchanged_success(self):
        child = types.SimpleNamespace(returncode=23, communicate=lambda **kw: ('', 'No faces detected'))
        with patch.object(adapter.subprocess, 'Popen', return_value=child):
            with self.assertRaisesRegex(RuntimeError, 'No faces detected'):
                adapter.FaceFusionLatestImage.process(torch.rand(1, 3, 3, 3), torch.rand(1, 3, 3, 3))

    @unittest.skipIf(sys.platform == 'win32', 'POSIX process groups')
    def test_timeout_cancels_worker_and_download_process_group(self):
        from unittest.mock import Mock
        child = Mock(pid=999999)
        child.communicate.side_effect = [subprocess.TimeoutExpired('worker', 1800), ('', '')]
        with patch.object(adapter.subprocess, 'Popen', return_value=child), patch.object(adapter.os, 'killpg') as kill:
            with self.assertRaises(subprocess.TimeoutExpired):
                adapter.FaceFusionLatestImage.process(torch.rand(1, 3, 3, 3), torch.rand(1, 3, 3, 3))
        kill.assert_called_once_with(child.pid, adapter.signal.SIGKILL)


if __name__ == '__main__':
    unittest.main()
