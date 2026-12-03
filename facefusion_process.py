"""Private pipe worker owned by one ComfyUI process; no network listener."""
import atexit
from collections import deque
import json
import os
import select
import signal
import subprocess
import threading
import time
import uuid

MARKER = b'__FACEFUSION_DONE__'


class IsolatedWorker:
    def __init__(self):
        self.lock = threading.RLock()
        self.child = None
        self.key = None
        self.buffer = b''
        self.errors = deque(maxlen=50)
        atexit.register(self.close)

    def close(self):
        with self.lock:
            child, self.child = self.child, None
            if child is None: return
            if child.poll() is None:
                try: os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError: pass
            try: child.wait(timeout=5)
            except subprocess.TimeoutExpired: pass
            for stream in (child.stdin, child.stdout, child.stderr):
                if stream is not None:
                    try: stream.close()
                    except OSError: pass
            self.buffer = b''

    def run(self, command, request_path, environment, key, timeout=1800):
        with self.lock:
            if self.child is None or self.child.poll() is not None or self.key != key:
                self.close()
                self.errors = deque(maxlen=50)
                self.child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                              stderr=subprocess.PIPE, start_new_session=True, env=environment)
                self.key = key
                def drain(stream, errors):
                    try:
                        for line in iter(stream.readline, b''):
                            errors.append(line.decode(errors='replace'))
                    except (OSError, ValueError): pass
                threading.Thread(target=drain, args=(self.child.stderr, self.errors), daemon=True).start()
            request_id = str(uuid.uuid4())
            deadline = time.monotonic() + timeout
            lines = []
            try:
                self.child.stdin.write((json.dumps({'id': request_id, 'path': str(request_path)})+'\n').encode())
                self.child.stdin.flush()
                while True:
                    while b'\n' in self.buffer:
                        line, self.buffer = self.buffer.split(b'\n', 1)
                        if line.startswith(MARKER):
                            reply = json.loads(line[len(MARKER):])
                            if reply['id'] != request_id: raise RuntimeError('Worker response id mismatch')
                            if not reply['ok']: raise RuntimeError(reply.get('error', 'FaceFusion failed'))
                            return '\n'.join(lines), ''.join(self.errors)
                        lines.append(line.decode(errors='replace'))
                    remaining = deadline-time.monotonic()
                    if remaining <= 0 or not select.select([self.child.stdout], [], [], remaining)[0]:
                        raise TimeoutError('FaceFusion worker timed out')
                    chunk = os.read(self.child.stdout.fileno(), 65536)
                    if not chunk:
                        raise RuntimeError('FaceFusion worker exited unexpectedly:\n'+''.join(self.errors)[-6000:])
                    self.buffer += chunk
            except BaseException:
                self.close()
                raise
