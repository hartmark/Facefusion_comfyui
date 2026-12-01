"""Dependency diagnostics; importing a node must never replace a GPU runtime."""
import importlib.util


def install() -> None:
    missing = [name for name in ('onnxruntime', 'onnx', 'numpy', 'scipy', 'cv2', 'tqdm', 'httpx', 'httpx_retries')
               if importlib.util.find_spec(name) is None]
    if missing:
        print('[FaceFusion] Missing dependencies: ' + ', '.join(missing) +
              '. Install requirements.txt and the ONNX Runtime build for your hardware; see README.')
