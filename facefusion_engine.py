"""Pinned FaceFusion image engine, sharing ComfyUI's process and memory lifecycle."""
import json
import os
import subprocess
import sys
import tempfile
import time
import threading
import functools
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / 'vendor' / 'facefusion-3.9.2'
existing = sys.modules.get('facefusion')
if existing is not None and Path(existing.__file__).resolve().parent != VENDOR / 'facefusion':
    raise RuntimeError('Another FaceFusion installation is already loaded in this process')
sys.path.insert(0, str(VENDOR))
_BASE_RESOLVER = None
_SCORE_CACHE = None
_ACTIVE_MODEL_DIRECTORY = None
_ASSET_KEY = None
_PREVIOUS_SETTINGS = None
_CHECKED = {}
_LOCK = threading.RLock()


def _assets(directory):
    paths = sorted([*Path(directory).glob('*.onnx'), *Path(directory).glob('*.hash')])
    return tuple((str(p), *_stat(p)) for p in paths)


def _stat(path):
    s = Path(path).stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _serialized(fn):
    @functools.wraps(fn)
    def call(*args, **kwargs):
        with _LOCK:
            return fn(*args, **kwargs)
    return call


@_serialized
def release_sessions(gpu_only=False):
    """Called by the existing ComfyUI memory hooks, not after every image."""
    global _PREVIOUS_SETTINGS
    manager = sys.modules.get('facefusion.inference_manager')
    if manager is None:
        return 0
    sessions = set()
    for pool in manager.INFERENCE_POOL_SET.values():
        for context, models in list(pool.items()):
            for name, session in list(models.items()):
                if not gpu_only or any(p != 'CPUExecutionProvider' for p in session.get_providers()):
                    sessions.add(id(session))
                    del models[name]
            if not models:
                del pool[context]
    # Score keys refer only to CPU classifiers. Keep them on GPU-only reclaim;
    # explicit unload still drops every session reference and host arena.
    if not gpu_only and _SCORE_CACHE is not None:
        _SCORE_CACHE.clear()
    manager.resolve_static_inference_providers.cache_clear()
    from facefusion import face_store
    from facefusion.model_helper import get_static_model_initializer
    face_store.clear_faces()
    get_static_model_initializer.cache_clear()
    _PREVIOUS_SETTINGS = None
    return len(sessions)



def initialize(model_directory, provider):
    global _BASE_RESOLVER, _ACTIVE_MODEL_DIRECTORY
    import onnxruntime
    from facefusion import filesystem, state_manager

    model_directory = Path(model_directory).resolve()
    _ACTIVE_MODEL_DIRECTORY = model_directory
    model_directory.mkdir(parents=True, exist_ok=True)
    if _BASE_RESOLVER is None: _BASE_RESOLVER = filesystem.resolve_relative_path
    def resolve(path):
        if path.startswith('../.assets/models/'):
            return str(model_directory / Path(path).name)
        return _BASE_RESOLVER(path)
    filesystem.resolve_relative_path = resolve
    defaults = {
        'execution_device_ids': [0], 'execution_providers': [provider, 'cpu'] if provider != 'cpu' else ['cpu'],
        'execution_thread_count': 4, 'download_providers': ['github', 'huggingface'],
        'download_scope': 'full', 'log_level': 'warn', 'video_memory_strategy': 'strict',
        'face_detector_model': 'scrfd', 'face_detector_size': '640x640',
        'face_detector_margin': (0, 0, 0, 0), 'face_detector_angles': [0],
        'face_detector_score': 0.3, 'face_landmarker_model': '2dfan4', 'face_landmarker_score': 0.5,
        'face_selector_mode': 'many', 'face_selector_order': 'large-small',
        'face_selector_age_start': None, 'face_selector_age_end': None,
        'face_selector_gender': None, 'face_selector_race': None,
        'face_swapper_model': 'hyperswap_1c_256', 'face_swapper_pixel_boost': '1024x1024',
        'face_swapper_weight': 0.5, 'face_mask_types': ['box'],
        'face_occluder_model': 'xseg_3', 'face_parser_model': 'bisenet_resnet_34',
        'face_mask_areas': ['upper-face', 'lower-face', 'mouth'],
        'face_mask_regions': ['skin', 'nose', 'mouth', 'upper-lip', 'lower-lip'],
        'face_mask_blur': 0.3, 'face_mask_padding': (0, 0, 0, 0),
        'face_enhancer_model': 'gfpgan_1.4', 'face_enhancer_blend': 80, 'face_enhancer_weight': 0.5,
        'expression_restorer_model': 'live_portrait', 'expression_restorer_factor': 80,
        'expression_restorer_areas': ['upper-face', 'lower-face'], 'workflow_mode': 'image-to-image',
    }
    for key, value in defaults.items():
        state_manager.init_item(key, value)
    from facefusion.execution import get_available_execution_providers
    if provider not in get_available_execution_providers():
        raise RuntimeError(f'Requested provider {provider!r} unavailable: {onnxruntime.get_available_providers()}')
    return defaults


@_serialized
def run(request, reserve_memory=None):
    try:
        return _run(request, reserve_memory)
    finally:
        # Per-frame face metadata must not accumulate across unrelated images.
        store = sys.modules.get('facefusion.face_store')
        if store is not None:
            store.clear_faces()


def _run(request, reserve_memory=None):
    global _SCORE_CACHE, _ASSET_KEY, _PREVIOUS_SETTINGS
    import cv2
    import numpy as np
    settings_path = ROOT / 'facefusion-runtime.json'
    runtime_settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    model_directory = os.environ.get('FACEFUSION_MODEL_DIRECTORY', runtime_settings.get('model_directory', request['model_directory']))
    key = (str(Path(model_directory).resolve()), request.get('provider', 'cpu'), _assets(model_directory))
    if key != _ASSET_KEY:
        release_sessions()
        _CHECKED.clear()
        for name, module in list(sys.modules.items()):
            factory = getattr(module, 'create_static_model_set', None) if name.startswith('facefusion.') else None
            if hasattr(factory, 'cache_clear'):
                factory.cache_clear()
        _ASSET_KEY = key
    defaults = initialize(model_directory, request.get('provider', 'cpu'))
    from facefusion import content_analyser, face_classifier, face_detector, face_landmarker, face_masker, face_recognizer, face_store, inference_manager, state_manager
    from facefusion.face_creator import get_static_faces
    from facefusion.face_selector import sort_faces_by_order
    from facefusion import download
    from facefusion.download import conditional_download_hashes, conditional_download_sources
    from facefusion.processors.modules.face_swapper import core as swapper
    from facefusion.processors.modules.face_enhancer import core as enhancer
    from facefusion.processors.modules.expression_restorer import core as expression
    # Keep content analysis enabled on CPU. Three independent classifier GPU
    # arenas can exhaust a 16 GB card before the swapper even runs. This also
    # matches the CPU guard used by the Vulkan workflow; policy is unchanged.
    content_analyser.override_inference_providers = lambda: ['CPUExecutionProvider']
    from .facefusion_score_cache import RawScoreCache
    capacity = int(request.get('score_cache_size', 6))
    if _SCORE_CACHE is None or _SCORE_CACHE.capacity != capacity: _SCORE_CACHE = RawScoreCache(capacity)
    score_cache = _SCORE_CACHE
    if not hasattr(content_analyser, '_ff_original_forward_nsfw'):
        content_analyser._ff_original_forward_nsfw = content_analyser.forward_nsfw
    original_forward_nsfw = content_analyser._ff_original_forward_nsfw
    def cached_nsfw(frame, model_name):
        session = content_analyser.get_inference_pool().get(model_name)
        return score_cache.run(session, model_name, frame,
                               lambda: original_forward_nsfw(frame, model_name))
    content_analyser.forward_nsfw = cached_nsfw
    # Keep CPU work bounded on hosts also serving ComfyUI. The upstream model
    # code is unchanged; session construction is owned by this adapter.
    import onnxruntime as ort
    session_log = []
    gpu_prepared = False
    def create_session(model_path, providers):
        nonlocal gpu_prepared
        print('Loading session ' + Path(model_path).name + ' ' + str(providers), flush=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        provider_names = [p[0] if isinstance(p, tuple) else p for p in providers]
        if any(name != 'CPUExecutionProvider' for name in provider_names) and reserve_memory is not None and not gpu_prepared:
            reserve_memory()
            gpu_prepared = True
        if 'ROCMExecutionProvider' in provider_names and (Path(model_path).name == 'hrffa.onnx' or Path(model_path).name.startswith('live_portrait_')):
            # ORT 1.22's fused kernels can request zero workspace from newer
            # MIOpen and corrupt a later inference. Preserve the primitive GPU
            # graph for these models rather than relying on extended fusions.
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        session = ort.InferenceSession(model_path, sess_options=options, providers=providers)
        requested = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
        if requested != 'CPUExecutionProvider' and requested not in session.get_providers():
            raise RuntimeError(f'{Path(model_path).name}: requested {requested}, '
                               f'but runtime activated {session.get_providers()}; check GPU runtime libraries')
        session._facefusion_info = {'model': Path(model_path).name, 'providers': session.get_providers(),
                                    'optimization': str(options.graph_optimization_level)}
        session_log.append(session._facefusion_info)
        return session
    inference_manager.create_inference_session = create_session
    def bounded_download(directory, urls):
        # Upstream polls a curl child by expected file size. A failed transfer
        # can otherwise leave that polling loop alive. Publish only complete
        # transfers; upstream's hash validation still runs afterwards.
        from urllib.parse import urlparse
        Path(directory).mkdir(parents=True, exist_ok=True)
        for url in urls:
            name = Path(urlparse(url).path).name
            fd, staged = tempfile.mkstemp(prefix=name+'.', suffix='.part', dir=directory)
            os.close(fd)
            try:
                subprocess.run(['curl', '--fail', '--location', '--silent', '--show-error',
                                '--retry', '2', '--connect-timeout', '10', '--max-time', '600',
                                '--output', staged, url], check=True, timeout=650)
                if not Path(staged).stat().st_size:
                    raise RuntimeError(f'Empty model download: {name}')
                os.replace(staged, str(Path(directory) / name))
            finally:
                if os.path.exists(staged): os.unlink(staged)
    download.conditional_download = bounded_download
    def prepare(module):
        if hasattr(module, 'get_model_options'):
            options = module.get_model_options()
            hashes, sources = options['hashes'], options['sources']
        elif hasattr(module, 'collect_model_downloads'):
            hashes, sources = module.collect_model_downloads()
        else:
            return
        key = tuple(sorted({x['path'] for x in sources.values()} | {x['path'] for x in hashes.values()}))
        signature = tuple(_stat(p) if Path(p).exists() else None for p in key)
        if _CHECKED.get(key) != signature:
            print('Preparing ' + module.__name__, flush=True)
            if not conditional_download_hashes(hashes) or not conditional_download_sources(sources):
                raise RuntimeError(f'Model download/hash validation failed: {module.__name__}')
            _CHECKED[key] = tuple(_stat(p) for p in key)
    results = []
    previous_settings = _PREVIOUS_SETTINGS
    for task in request['tasks']:
        # Upstream face-store keys contain pixels, not landmark/model settings.
        # Reuse compatible sessions; invalidate landmark data when its inputs change.
        if task.get('settings', {}) != previous_settings:
            current = defaults | task.get('settings', {})
            old = defaults | (previous_settings or {})
            dependencies = {
                'facefusion.face_detector.': ['face_detector_model', 'face_detector_size'],
                'facefusion.face_landmarker.': ['face_landmarker_model'],
                'facefusion.face_masker.': ['face_occluder_model', 'face_parser_model'],
                'facefusion.processors.modules.face_swapper.core.': ['face_swapper_model'],
                'facefusion.processors.modules.face_enhancer.core.': ['face_enhancer_model'],
            }
            for pool in inference_manager.INFERENCE_POOL_SET.values():
                for context in list(pool):
                    if any(context.startswith(prefix) and any(old[k] != current[k] for k in keys)
                           for prefix, keys in dependencies.items()):
                        del pool[context]
            if any(old[k] != current[k] for k in defaults if k.startswith(('face_detector_', 'face_landmarker_'))):
                face_store.clear_faces()
            # Classifier model/provider/session are unchanged by face/mask
            # settings, so their exact-input score cache remains valid.
            previous_settings = dict(task.get('settings', {}))
        try:
            for key, value in defaults.items():
                state_manager.init_item(key, task.get('settings', {}).get(key, value))
            if not state_manager.get_item('face_mask_types'):
                raise ValueError('At least one face mask is required')
            modules = [content_analyser, face_classifier, face_detector, face_landmarker, face_recognizer, swapper]
            if any(x in state_manager.get_item('face_mask_types') for x in ['occlusion', 'region']):
                modules.append(face_masker)
            if task.get('enhance'): modules.append(enhancer)
            if task.get('restore_expression'): modules.append(expression)
            for module in modules: prepare(module)
            if task.get('prepare_only'):
                continue
            source = task['source'] if isinstance(task['source'], np.ndarray) else cv2.imread(task['source'])
            target = task['target'] if isinstance(task['target'], np.ndarray) else cv2.imread(task['target'])
            if source is None or target is None:
                raise ValueError('Unable to decode source/target')
            if content_analyser.analyse_frame(source) or content_analyser.analyse_frame(target):
                raise RuntimeError('FaceFusion content analysis rejected source/target')
            started = time.perf_counter()
            source_faces = sort_faces_by_order(get_static_faces([source]), 'large-small')
            target_faces = sort_faces_by_order(get_static_faces([target]), state_manager.get_item('face_selector_order'))
            if not source_faces:
                raise RuntimeError('No source face detected')
            if state_manager.get_item('face_selector_mode') == 'one':
                target_faces = target_faces[:1]
            detected = time.perf_counter()
            output = target.copy()
            swapped = []
            for face in target_faces:
                before = output.copy()
                output = swapper.swap_face(source_faces[0], face, source, output)
                swapped.append(bool(np.any(before != output)))
            swap_finished = time.perf_counter()
            if task.get('restore_expression'):
                for face in target_faces:
                    output = expression.restore_expression(face, target, output)
            if task.get('enhance'):
                for face in target_faces:
                    output = enhancer.enhance_face(face, output)
            ended = time.perf_counter()
            if not all(swapped):
                raise RuntimeError(f'Face swap produced unchanged pixels: {swapped}')
            if task.get('output'):
                destination = Path(task['output']); destination.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(destination), output):
                    raise RuntimeError(f'Unable to write {destination}')
            result = {'id': task.get('id'), 'output': task.get('output'), 'faces': len(target_faces),
                      'status': 'success' if target_faces else 'no_target_faces',
                      'swapped': swapped, 'detection_s': detected-started, 'swap_s': swap_finished-detected,
                      'postprocess_s': ended-swap_finished, 'processing_s': ended-started,
                      'face_boxes': [f.bounding_box.tolist() for f in target_faces],
                      'landmarks': [f.landmark_set['68'].tolist() for f in target_faces],
                      'settings': task.get('settings', {}), 'provider': request.get('provider', 'cpu'),
                      'sessions': [session._facefusion_info for pool in inference_manager.INFERENCE_POOL_SET.values()
                                   for context in pool.values() for session in context.values()]}
            if not task.get('output'):
                result['frame'] = output
            results.append(result)
            print(json.dumps({k:v for k,v in result.items() if k not in ('landmarks', 'frame')}), flush=True)
            if request.get('results'):
                Path(request['results']).write_text(json.dumps([{k:v for k,v in r.items() if k != 'frame'} for r in results], indent=2))
        except Exception as error:
            if not request.get('continue_on_error'):
                raise
            results.append({'id': task.get('id'), 'error': str(error), 'output': task.get('output')})
            print(json.dumps(results[-1]), flush=True)
            if request.get('results'):
                Path(request['results']).write_text(json.dumps([{k:v for k,v in r.items() if k != 'frame'} for r in results], indent=2))
        finally:
            session_log.clear()
            _PREVIOUS_SETTINGS = previous_settings
    return results

