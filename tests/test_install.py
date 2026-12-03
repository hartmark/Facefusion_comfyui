"""Import-time diagnostics must preserve the user's installed GPU runtime."""
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('facefusion_install', Path(__file__).resolve().parents[1] / 'install.py')
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class InstallTests(unittest.TestCase):
    def test_existing_dependencies_need_no_action(self):
        with patch.object(installer.importlib.util, 'find_spec', return_value=object()), patch('builtins.print') as output:
            installer.install()
        output.assert_not_called()

    def test_missing_dependencies_are_reported_without_invoking_pip(self):
        import subprocess
        with patch.object(installer.importlib.util, 'find_spec', side_effect=lambda name: None if name == 'onnxruntime' else object()), patch('builtins.print') as output, patch.object(subprocess, 'run') as run, patch.object(subprocess, 'check_call') as check:
            installer.install()
        self.assertIn('onnxruntime', output.call_args.args[0])
        self.assertIn('Install requirements.txt', output.call_args.args[0])
        run.assert_not_called()
        check.assert_not_called()


if __name__ == '__main__':
    unittest.main()
