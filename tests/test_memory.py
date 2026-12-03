import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = 'facefusion_api_memory_test'


def load_memory():
	"""Import facefusion_api.memory and the cache modules without running the package __init__
	(which imports ComfyUI and registers the nodes)."""
	# A private package name keeps this independent of stubs other tests put in sys.modules.
	if PACKAGE not in sys.modules:
		package = types.ModuleType(PACKAGE)
		package.__path__ = [str(REPO_ROOT / 'facefusion_api')]
		sys.modules[PACKAGE] = package
	return importlib.import_module(PACKAGE + '.memory')


def submodule(name):
	return importlib.import_module(f'{PACKAGE}.{name}')


class FakeModelManagement(types.ModuleType):
	def __init__(self, free_after=0):
		super().__init__('comfy.model_management')
		self.calls = []
		self.free_after = free_after
		self.unload_all_models = lambda: self.calls.append('unload_all')
		self.free_memory = lambda memory_required, device, *a, **k: self.calls.append(('free', memory_required))
		self.get_free_memory = lambda device=None: self.free_after
		self.soft_empty_cache = lambda force=False: self.calls.append('empty_cache')


class ReleaseTests(unittest.TestCase):
	@classmethod
	def setUpClass(cls):
		cls.memory = load_memory()

	def test_every_session_cache_is_cleared(self):
		detector = submodule('detection.detector')
		deep_swapper, occluder, parser, swapper = (submodule('models.' + n) for n in
			('deep_swapper', 'occluder', 'parser', 'swapper'))
		detector._detector_instances['scrfd_2.5g'] = object()
		occluder._occluder_instances['xseg_1'] = object()
		parser._parser_instances['bisenet_resnet_34'] = object()
		deep_swapper._SWAPPER_CACHE[('m', 1)] = object()
		swapper._swapper_instance = object()
		with mock.patch.object(detector.FaceDetector._create_anchors, 'cache_clear') as anchors:
			self.assertEqual(self.memory.release_onnx_sessions(), 5)
		anchors.assert_called_once_with()
		self.assertEqual((detector._detector_instances, occluder._occluder_instances, parser._parser_instances,
			deep_swapper._SWAPPER_CACHE, swapper._swapper_instance), ({}, {}, {}, {}, None))

	def test_nothing_cached_releases_nothing(self):
		self.assertEqual(self.memory.release_onnx_sessions(), 0)

	def test_latest_engine_sessions_are_released_by_same_hook(self):
		engine = types.SimpleNamespace(release_sessions=mock.Mock(return_value=4))
		name = self.memory.__package__.rsplit('.', 1)[0] + '.facefusion_engine'
		with mock.patch.dict(sys.modules, {name: engine}):
			self.assertEqual(self.memory.release_onnx_sessions(), 4)
		engine.release_sessions.assert_called_once_with(gpu_only=False)


class HookTests(unittest.TestCase):
	@classmethod
	def setUpClass(cls):
		cls.memory = load_memory()

	def _install(self, free_after):
		mm = FakeModelManagement(free_after)
		comfy = types.ModuleType('comfy')
		comfy.model_management = mm
		with mock.patch.dict(sys.modules, {'comfy': comfy, 'comfy.model_management': mm}):
			installed = self.memory.install_comfy_hooks()
			again = self.memory.install_comfy_hooks()
		return mm, installed, again

	def test_hooks_install_once(self):
		_, installed, again = self._install(0)
		self.assertTrue(installed)
		self.assertFalse(again)

	def test_without_comfyui_nothing_is_hooked(self):
		with mock.patch.dict(sys.modules, {'comfy': None, 'comfy.model_management': None}):
			self.assertFalse(self.memory.install_comfy_hooks())

	def test_unload_all_models_also_releases_sessions(self):
		mm, _, _ = self._install(0)
		with mock.patch.object(self.memory, 'release_onnx_sessions', return_value=3) as release:
			mm.unload_all_models()
		release.assert_called_once_with()
		self.assertEqual(mm.calls, ['unload_all', 'empty_cache'])

	def test_free_memory_releases_only_when_still_short(self):
		gpu = types.SimpleNamespace(type='cuda')
		mm, _, _ = self._install(free_after=10)
		with mock.patch.object(self.memory, 'release_onnx_sessions', return_value=1) as release:
			mm.free_memory(5, gpu)
			release.assert_not_called()
			mm.free_memory(50, gpu)
			release.assert_called_once_with(gpu_only=True)
			mm.free_memory(50, types.SimpleNamespace(type='cpu'))
			release.assert_called_once_with(gpu_only=True)
		self.assertEqual(mm.calls, [('free', 5), ('free', 50), 'empty_cache', ('free', 50)])

	def test_new_gpu_cache_is_reclaimed_before_torch_weights(self):
		mm, _, _ = self._install(free_after=10)
		def reclaim(**kwargs):
			self.assertEqual(kwargs, {'gpu_only': True})
			mm.calls.append('reclaim_latest_gpu')
			mm.free_after = 100
			return 1
		engine = types.SimpleNamespace(release_sessions=mock.Mock(side_effect=reclaim))
		name = self.memory.__package__.rsplit('.', 1)[0] + '.facefusion_engine'
		with mock.patch.dict(sys.modules, {name: engine}), mock.patch.object(self.memory, 'release_onnx_sessions') as fallback:
			mm.free_memory(50, types.SimpleNamespace(type='cuda'))
		fallback.assert_not_called()
		self.assertEqual(mm.calls, ['reclaim_latest_gpu', 'empty_cache', ('free', 50)])


class AdmissionTests(unittest.TestCase):
	def _check(self, enough_after_small):
		memory=load_memory();device=types.SimpleNamespace(type='cuda',index=0)
		large=types.SimpleNamespace(device=device,is_dead=lambda:False,model_memory=lambda:9*1024**3)
		small=types.SimpleNamespace(device=device,is_dead=lambda:False,model_memory=lambda:3*1024**3)
		calls=[];free=[0]
		def reserve(required,dev,**kwargs):
			self.assertEqual(required,6*1024**3)
			calls.append(kwargs.get('keep_loaded'))
			free[0]=required if enough_after_small or not kwargs else 0
		mm=types.SimpleNamespace(synchronize=mock.Mock(),soft_empty_cache=mock.Mock(),free_memory=reserve,
		                        get_torch_device=lambda:device,current_loaded_models=[small,large],get_free_memory=lambda dev:free[0])
		with mock.patch.dict(sys.modules,{'comfy':types.SimpleNamespace(model_management=mm)}):memory.reserve_latest_memory()
		self.assertIs(calls[0][0],large)
		return calls

	def test_largest_model_stays_loaded_when_smaller_models_suffice(self):
		self.assertEqual(len(self._check(True)),1)

	def test_falls_back_to_normal_manager_when_the_budget_still_cannot_fit(self):
		calls=self._check(False)
		self.assertEqual(len(calls),2)
		self.assertIsNone(calls[1])


if __name__ == '__main__':
	unittest.main()
