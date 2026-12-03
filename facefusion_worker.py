"""Optional standalone diagnostic CLI; ComfyUI calls facefusion_engine directly."""
import argparse
import faulthandler
import importlib
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent
faulthandler.enable()
# Load without importing the ComfyUI package entry point.
package = types.ModuleType('_facefusion_cli')
package.__path__ = [str(ROOT)]
sys.modules[package.__name__] = package
engine = importlib.import_module(package.__name__ + '.facefusion_engine')
run = engine.run

def release_after_request():
    """Keep only CPU content-model sessions; return GPU arenas to the sampler."""
    import gc
    from facefusion import face_store, inference_manager
    from facefusion.model_helper import get_static_model_initializer
    for pool in inference_manager.INFERENCE_POOL_SET.values():
        for context in list(pool):
            if not context.startswith('facefusion.content_analyser.'):
                del pool[context]
    face_store.clear_faces()
    get_static_model_initializer.cache_clear()
    gc.collect()


def serve():
    import select
    import traceback
    while select.select([sys.stdin], [], [], 600)[0]:
        line = sys.stdin.readline()
        if not line: break
        envelope = json.loads(line)
        reply = {'id': envelope['id'], 'ok': False}
        try:
            run(json.loads(Path(envelope['path']).read_text()))
            reply['ok'] = True
        except Exception:
            reply['error'] = traceback.format_exc()
        finally:
            release_after_request()
        print('\n__FACEFUSION_DONE__'+json.dumps(reply), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('request', nargs='?')
    p.add_argument('--server', action='store_true')
    args = p.parse_args()
    if args.server: serve()
    elif args.request: run(json.loads(Path(args.request).read_text()))
    else: p.error('request path or --server is required')
