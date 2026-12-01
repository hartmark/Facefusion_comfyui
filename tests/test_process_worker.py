import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

spec = importlib.util.spec_from_file_location('process_worker_test', Path(__file__).resolve().parents[1] / 'facefusion_process.py')
module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

ECHO = '''import json,sys
for line in sys.stdin:
 request=json.loads(line)
 print(json.dumps({'request':request['path']}),flush=True)
 print('__FACEFUSION_DONE__'+json.dumps({'id':request['id'],'ok':True}),flush=True)
'''


@unittest.skipIf(os.name != 'posix', 'POSIX pipe worker')
class WorkerProcessTests(unittest.TestCase):
    def setUp(self):
        self.worker = module.IsolatedWorker()
        self.addCleanup(self.worker.close)

    def test_reuses_process_and_routes_responses(self):
        command = [sys.executable, '-u', '-c', ECHO]
        stdout, _ = self.worker.run(command, '/tmp/request-one.json', os.environ.copy(), 'same', timeout=3)
        first_pid = self.worker.child.pid
        self.assertIn('request-one.json', stdout)
        stdout, _ = self.worker.run(command, '/tmp/request-two.json', os.environ.copy(), 'same', timeout=3)
        self.assertIn('request-two.json', stdout)
        self.assertNotIn('request-one.json', stdout)
        self.assertEqual(self.worker.child.pid, first_pid)
        self.worker.run(command, '/tmp/three.json', os.environ.copy(), 'changed-assets', timeout=3)
        self.assertNotEqual(self.worker.child.pid, first_pid)

    def test_native_exit_is_error_and_next_request_restarts(self):
        with self.assertRaisesRegex(RuntimeError, 'exited unexpectedly'):
            self.worker.run([sys.executable, '-c', 'raise SystemExit(11)'], 'unused', os.environ.copy(), 'broken', timeout=3)
        self.assertIsNone(self.worker.child)
        stdout, _ = self.worker.run([sys.executable, '-u', '-c', ECHO], 'recovery', os.environ.copy(), 'fixed', timeout=3)
        self.assertIn('recovery', stdout)

    def test_timeout_terminates_process_group(self):
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            self.worker.run([sys.executable, '-c', 'import time;time.sleep(10)'], 'unused', os.environ.copy(), 'slow', timeout=.05)
        self.assertLess(time.monotonic()-started, 3)
        self.assertIsNone(self.worker.child)

    def test_requests_are_serialized(self):
        from concurrent.futures import ThreadPoolExecutor
        command = [sys.executable, '-u', '-c', ECHO]
        def run(index):
            stdout, _ = self.worker.run(command, f'request-{index}', os.environ.copy(), 'same', timeout=3)
            return json.loads(stdout.strip())['request']
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(run, range(8))), [f'request-{i}' for i in range(8)])


if __name__ == '__main__':unittest.main()
