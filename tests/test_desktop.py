"""Checks of the launcher that can run without Streamlit installed."""

from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import launch_sciextract as desktop


class DesktopLauncherTest(unittest.TestCase):
    def test_ready_checks_streamlit_health_on_loopback(self):
        connection = Mock()
        response = connection.getresponse.return_value
        response.status = 200
        response.read.return_value = b"ok"
        with patch.object(desktop, "HTTPConnection", return_value=connection) as connect:
            self.assertTrue(desktop.is_ready(50123))
        connect.assert_called_once_with("127.0.0.1", 50123, timeout=0.5)
        connection.request.assert_called_once_with("GET", "/_stcore/health")
        connection.close.assert_called_once_with()

    def test_parent_stops_server_after_the_startup_check(self):
        child = Mock()
        child.poll.return_value = None
        with (patch.object(desktop, "free_port", return_value=50123),
              patch.object(desktop.subprocess, "Popen", return_value=child) as spawn,
              patch.object(desktop, "wait_until_ready") as ready,
              patch.object(desktop, "verify_demo") as verify_demo,
              patch.object(desktop.webbrowser, "open") as browser,
              patch("builtins.print")):
            self.assertEqual(desktop.launch(check=True), 0)
        ready.assert_called_once_with(child, 50123)
        verify_demo.assert_called_once_with()
        browser.assert_not_called()
        self.assertEqual(spawn.call_args.kwargs["cwd"], desktop.BUNDLE_ROOT)
        self.assertEqual(spawn.call_args.args[0][-2:], ["--serve", "50123"])
        child.terminate.assert_called_once_with()
        child.wait.assert_called_once_with(timeout=5)

    def test_parent_stops_a_child_if_the_startup_check_fails(self):
        child = Mock()
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("server", 5), 0]
        with (patch.object(desktop, "free_port", return_value=50123),
              patch.object(desktop.subprocess, "Popen", return_value=child),
              patch.object(desktop, "wait_until_ready", side_effect=RuntimeError("startup failed"))):
            with self.assertRaisesRegex(RuntimeError, "startup failed"):
                desktop.launch()
        child.terminate.assert_called_once_with()
        child.kill.assert_called_once_with()

    def test_source_passes_script_and_frozen_launch_reuses_executable(self):
        with patch.object(sys, "frozen", False, create=True):
            args = desktop.server_command(50123)
        self.assertEqual(Path(args[1]).name, "launch_sciextract.py")
        with patch.object(sys, "frozen", True, create=True):
            self.assertEqual(desktop.server_command(50123), [sys.executable, "--serve", "50123"])

    def test_launcher_passes_the_engine_and_upload_paths_to_the_server(self):
        with patch.object(desktop, "launch", return_value=0) as launch:
            self.assertEqual(desktop.main(["--engine-project", "project folder", "--engine-python", sys.executable,
                                           "--uploads-dir", "stored pdfs"]), 0)
        environment = launch.call_args.kwargs["env"]
        self.assertEqual(Path(environment["SCIEXTRACT_ENGINE_PROJECT"]).name, "project folder")
        self.assertEqual(Path(environment["SCIEXTRACT_ENGINE_PYTHON"]), Path(sys.executable))
        self.assertEqual(Path(environment["SCIEXTRACT_UPLOADS_DIR"]).name, "stored pdfs")
