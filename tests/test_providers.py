import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_providers(available):
    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: list(available)
    sys.modules["onnxruntime"] = fake_ort
    spec = importlib.util.spec_from_file_location("facefusion_providers", REPO_ROOT / "facefusion_api" / "providers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ExecutionProviderTests(unittest.TestCase):
    def tearDown(self):
        sys.modules.pop("onnxruntime", None)

    def test_rocm_build_uses_rocm_not_migraphx(self):
        providers = load_providers(["MIGraphXExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(providers.select_execution_providers(), ["ROCMExecutionProvider", "CPUExecutionProvider"])

    def test_cuda_build_keeps_cuda_first(self):
        providers = load_providers(["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(providers.select_execution_providers(), ["CUDAExecutionProvider", "CPUExecutionProvider"])

    def test_directml_and_cpu_only_builds(self):
        self.assertEqual(load_providers(["DmlExecutionProvider", "CPUExecutionProvider"]).select_execution_providers(),
                         ["DmlExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(load_providers(["CPUExecutionProvider"]).select_execution_providers(),
                         ["CPUExecutionProvider"])


def load_with_webgpu(available, fail_webgpu=False):
    """providers.py on a fake onnxruntime that has the plugin EP API and a fake onnxruntime_ep_webgpu."""
    calls = []
    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: list(available)
    registered = []
    gpu = types.SimpleNamespace(ep_name="WebGpuExecutionProvider", device=types.SimpleNamespace(type="GPU"))
    fake_ort.OrtHardwareDeviceType = types.SimpleNamespace(GPU="GPU", CPU="CPU")
    fake_ort.get_ep_devices = lambda: [gpu] if registered else []
    fake_ort.register_execution_provider_library = lambda name, path: registered.append((name, path))

    class SessionOptions:
        def __init__(self):
            self.devices = None

        def add_provider_for_devices(self, devices, options):
            self.devices = devices

    def InferenceSession(path, providers=None, sess_options=None):
        if sess_options is not None and fail_webgpu:
            raise RuntimeError("unsupported op")
        calls.append((path, providers, sess_options.devices if sess_options else None))
        return calls[-1]

    fake_ort.SessionOptions = SessionOptions
    fake_ort.InferenceSession = InferenceSession
    fake_ep = types.ModuleType("onnxruntime_ep_webgpu")
    fake_ep.get_ep_name = lambda: "WebGpuExecutionProvider"
    fake_ep.get_library_path = lambda: "/fake/libwebgpu.so"
    sys.modules["onnxruntime_ep_webgpu"] = fake_ep
    sys.modules["onnxruntime"] = fake_ort
    spec = importlib.util.spec_from_file_location("facefusion_providers", REPO_ROOT / "facefusion_api" / "providers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, calls, gpu


class WebGpuSessionTests(unittest.TestCase):
    def tearDown(self):
        sys.modules.pop("onnxruntime", None)
        sys.modules.pop("onnxruntime_ep_webgpu", None)
        os.environ.pop("FACEFUSION_WEBGPU", None)

    def test_cpu_build_uses_webgpu_when_installed(self):
        providers, calls, gpu = load_with_webgpu(["CPUExecutionProvider"])
        providers.create_session("m.onnx")
        self.assertEqual(calls, [("m.onnx", None, [gpu])])

    def test_gpu_build_keeps_its_own_provider(self):
        providers, calls, _ = load_with_webgpu(["ROCMExecutionProvider", "CPUExecutionProvider"])
        providers.create_session("m.onnx")
        self.assertEqual(calls, [("m.onnx", ["ROCMExecutionProvider", "CPUExecutionProvider"], None)])

    def test_failed_webgpu_session_falls_back_to_cpu(self):
        providers, calls, _ = load_with_webgpu(["CPUExecutionProvider"], fail_webgpu=True)
        providers.create_session("m.onnx")
        self.assertEqual(calls, [("m.onnx", ["CPUExecutionProvider"], None)])

    def test_env_turns_webgpu_off(self):
        os.environ["FACEFUSION_WEBGPU"] = "0"
        providers, calls, _ = load_with_webgpu(["CPUExecutionProvider"])
        providers.create_session("m.onnx")
        self.assertEqual(calls, [("m.onnx", ["CPUExecutionProvider"], None)])


if __name__ == "__main__":
    unittest.main()
