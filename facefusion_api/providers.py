"""onnxruntime execution provider selection shared by all ONNX models of this node pack."""
import os
from typing import List, Optional

import onnxruntime as ort

# Preferred order. Only providers the installed onnxruntime build offers are used, so the CUDA
# build picks CUDA, onnxruntime-rocm picks ROCm, DirectML/CoreML/OpenVINO builds pick theirs and
# everything else runs on the CPU.
PREFERRED_PROVIDERS = (
    "CUDAExecutionProvider",
    "ROCMExecutionProvider",
    "DmlExecutionProvider",
    "CoreMLExecutionProvider",
    "OpenVINOExecutionProvider",
    "CPUExecutionProvider",
)

_webgpu_devices = None


def select_execution_providers() -> List[str]:
    available = set(ort.get_available_providers())
    return [provider for provider in PREFERRED_PROVIDERS if provider in available]


def webgpu_devices() -> list:
    """GPUs of the WebGPU plugin execution provider (pip package onnxruntime-ep-webgpu, onnxruntime >= 1.24),
    which runs on Vulkan, Metal or D3D12 through Dawn. Empty when it is not installed or
    FACEFUSION_WEBGPU=0."""
    global _webgpu_devices
    if _webgpu_devices is None:
        _webgpu_devices = []
        if os.environ.get("FACEFUSION_WEBGPU", "1") != "0" and hasattr(ort, "register_execution_provider_library"):
            try:
                import onnxruntime_ep_webgpu as webgpu_ep
            except ImportError:
                return _webgpu_devices
            name = webgpu_ep.get_ep_name()
            if not any(d.ep_name == name for d in ort.get_ep_devices()):
                try:
                    ort.register_execution_provider_library("webgpu", webgpu_ep.get_library_path())
                except Exception as error:
                    print(f"[FaceFusion] WebGPU execution provider unavailable: {error}")
                    return _webgpu_devices
            devices = [d for d in ort.get_ep_devices() if d.ep_name == name]
            _webgpu_devices = [d for d in devices if d.device.type == ort.OrtHardwareDeviceType.GPU][:1]
            if _webgpu_devices:
                print("[FaceFusion] ONNX models run on the WebGPU execution provider")
    return _webgpu_devices


def create_session(model_path, providers: Optional[List[str]] = None) -> ort.InferenceSession:
    """An InferenceSession on the best provider: a GPU provider of the onnxruntime build itself (CUDA, ROCm,
    ...), else the WebGPU plugin provider when it is installed, else the CPU."""
    providers = providers or select_execution_providers()
    if providers[0] == "CPUExecutionProvider" and webgpu_devices():
        options = ort.SessionOptions()
        options.add_provider_for_devices(webgpu_devices(), {})
        try:
            return ort.InferenceSession(str(model_path), sess_options=options)
        except Exception as error:
            print(f"[FaceFusion] WebGPU session for {os.path.basename(str(model_path))} failed, using the CPU: {error}")
    return ort.InferenceSession(str(model_path), providers=providers)
