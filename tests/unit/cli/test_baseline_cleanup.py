#
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for cleanup performed by ``bandit.cli.baseline``.

``baseline_setup`` creates a temporary directory, yields it to the caller of
``main`` and must then remove that directory and reset the repository to the
commit the run started from.  ``main`` resets the working tree to the parent
commit inside the ``with`` block, so a skipped finalizer leaves the repository
on the parent commit and leaks the temporary directory.

The tests below use the real context manager, real ``tempfile`` directories and
real removal.  Only the module level git repository object, ``initialize`` and
``subprocess.check_output`` are mocked, so a failure here describes the
production cleanup path rather than a stub.
"""

import io
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from bandit.cli import baseline

_REAL_MKDTEMP = tempfile.mkdtemp
_REAL_RMTREE = shutil.rmtree


class _FakeParent:
    """Minimal stand-in for the parent commit object."""

    hexsha = "deadbeefdeadbeef"
    name_rev = "deadbeef parent"


class _FakeCommit:
    """Minimal stand-in for the repository commit object."""

    hexsha = "c0ffeec0ffee"
    name_rev = "c0ffee current"
    parents = [_FakeParent()]


class _FakeRepo:
    """Records the reset sequence instead of touching a real repository."""

    def __init__(self):
        self.reset_calls = []
        self.head = mock.MagicMock()
        self.head.reset.side_effect = self._record_reset

    def _record_reset(self, **kwargs):
        self.reset_calls.append(kwargs)

    def commit(self):
        return _FakeCommit()


class _TrackingMkdtemp:
    """Real temporary directory creation that remembers what it created."""

    def __init__(self, test):
        self.created = []
        test.addCleanup(self._dispose)

    def __call__(self, *args, **kwargs):
        directory = _REAL_MKDTEMP(*args, **kwargs)
        self.created.append(directory)
        return directory

    def _dispose(self):
        for directory in self.created:
            if os.path.exists(directory):
                _REAL_RMTREE(directory, True)


class BaselineSetupTests(unittest.TestCase):
    """Cleanup contract of ``baseline_setup`` itself."""

    def setUp(self):
        self.repo = _FakeRepo()
        patcher = mock.patch.object(baseline, "repo", self.repo)
        patcher.start()
        self.addCleanup(patcher.stop)
        commit_patcher = mock.patch.object(
            baseline, "current_commit", "c0ffeec0ffee"
        )
        commit_patcher.start()
        self.addCleanup(commit_patcher.stop)
        self.mkdtemp = _TrackingMkdtemp(self)
        mkdtemp_patcher = mock.patch.object(
            baseline.tempfile, "mkdtemp", self.mkdtemp
        )
        mkdtemp_patcher.start()
        self.addCleanup(mkdtemp_patcher.stop)

    def test_normal_exit_removes_directory_and_restores_commit(self):
        with baseline.baseline_setup() as directory:
            self.assertTrue(os.path.isdir(directory))

        self.assertFalse(os.path.exists(directory))
        self.repo.head.reset.assert_called_once_with(
            commit="c0ffeec0ffee", working_tree=True
        )

    def test_body_runtime_error_still_cleans_up_and_restores_commit(self):
        error = RuntimeError("bandit run failed")

        with self.assertRaises(RuntimeError) as caught:
            with baseline.baseline_setup() as directory:
                raise error

        self.assertIs(caught.exception, error)
        self.assertFalse(
            os.path.exists(directory),
            "temporary baseline directory survived the failed run",
        )
        self.repo.head.reset.assert_called_once_with(
            commit="c0ffeec0ffee", working_tree=True
        )

    def test_body_keyboard_interrupt_still_cleans_up_and_restores_commit(self):
        with self.assertRaises(KeyboardInterrupt):
            with baseline.baseline_setup() as directory:
                raise KeyboardInterrupt()

        self.assertFalse(
            os.path.exists(directory),
            "temporary baseline directory survived the interrupt",
        )
        self.repo.head.reset.assert_called_once_with(
            commit="c0ffeec0ffee", working_tree=True
        )

    def test_cleanup_error_still_attempts_repository_restore(self):
        # The context manager creates the directory; the tracking mkdtemp
        # helper removes whatever survives the mocked production removal.
        with mock.patch.object(
            baseline.shutil, "rmtree", side_effect=OSError("cannot remove")
        ):
            with self.assertRaises(OSError):
                with baseline.baseline_setup():
                    pass

        self.repo.head.reset.assert_called_once_with(
            commit="c0ffeec0ffee", working_tree=True
        )

    def test_no_repository_restore_when_directory_creation_fails(self):
        with mock.patch.object(
            baseline.tempfile, "mkdtemp", side_effect=OSError("no tmpdir")
        ):
            with self.assertRaises(OSError):
                with baseline.baseline_setup():
                    pass

        self.repo.head.reset.assert_not_called()

    def test_no_repository_skips_reset_on_normal_exit(self):
        with mock.patch.object(baseline, "repo", None):
            with baseline.baseline_setup() as directory:
                self.assertTrue(os.path.isdir(directory))

        self.assertFalse(os.path.exists(directory))
        self.repo.head.reset.assert_not_called()

    def test_no_repository_preserves_body_exception(self):
        error = RuntimeError("no repository configured")

        with mock.patch.object(baseline, "repo", None):
            with self.assertRaises(RuntimeError) as caught:
                with baseline.baseline_setup() as directory:
                    raise error

        self.assertIs(caught.exception, error)
        self.assertFalse(
            os.path.exists(directory),
            "temporary baseline directory survived the failed run",
        )
        self.repo.head.reset.assert_not_called()


class BaselineMainTests(unittest.TestCase):
    """Recovery behaviour of ``main`` after the parent commit reset."""

    def setUp(self):
        self.repo = _FakeRepo()
        self.mkdtemp = _TrackingMkdtemp(self)
        self.stdout = io.StringIO()

        saved = {
            "repo": baseline.repo,
            "current_commit": baseline.current_commit,
        }
        self.addCleanup(self._restore_module_state, saved)

        patches = [
            mock.patch.object(baseline, "init_logger"),
            mock.patch.object(
                baseline,
                "initialize",
                return_value=("terminal", self.repo, None),
            ),
            mock.patch.object(baseline.tempfile, "mkdtemp", self.mkdtemp),
            mock.patch("sys.stdout", self.stdout),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def _restore_module_state(self, saved):
        baseline.repo = saved["repo"]
        baseline.current_commit = saved["current_commit"]

    def _assert_restored(self):
        self.assertGreaterEqual(
            len(self.repo.reset_calls),
            2,
            "repository was not returned to the starting commit",
        )
        self.assertEqual(
            self.repo.reset_calls[0],
            {"commit": "deadbeefdeadbeef", "working_tree": True},
            "run did not reset the working tree to the parent commit",
        )
        self.assertEqual(
            self.repo.reset_calls[-1],
            {"commit": "c0ffeec0ffee", "working_tree": True},
            "repository was not returned to the starting commit",
        )
        self.assertEqual(len(self.mkdtemp.created), 1)
        self.assertFalse(os.path.exists(self.mkdtemp.created[0]))

    def test_missing_bandit_executable_restores_starting_commit(self):
        error = FileNotFoundError("bandit")
        with mock.patch.object(
            baseline.subprocess, "check_output", side_effect=error
        ):
            with self.assertRaises(FileNotFoundError) as caught:
                baseline.main()

        self.assertIs(caught.exception, error)
        self._assert_restored()

    def test_keyboard_interrupt_restores_starting_commit(self):
        interrupt = KeyboardInterrupt()
        with mock.patch.object(
            baseline.subprocess, "check_output", side_effect=interrupt
        ):
            with self.assertRaises(KeyboardInterrupt) as caught:
                baseline.main()

        self.assertIs(caught.exception, interrupt)
        self._assert_restored()

    def test_successful_run_restores_commit_and_exits_zero(self):
        with mock.patch.object(
            baseline.subprocess, "check_output", return_value=b"clean\n"
        ) as check:
            with self.assertRaises(SystemExit) as caught:
                baseline.main()

        self.assertEqual(check.call_count, 2)
        self.assertEqual(caught.exception.code, 0)
        self.assertEqual(self.stdout.getvalue().strip(), "clean")
        self._assert_restored()

    def test_bandit_finding_exit_code_is_preserved(self):
        failure = subprocess.CalledProcessError(
            1, ["bandit"], output=b"issues\n"
        )
        with mock.patch.object(
            baseline.subprocess, "check_output", side_effect=failure
        ) as check:
            with self.assertRaises(SystemExit) as caught:
                baseline.main()

        self.assertEqual(check.call_count, 2)
        self.assertEqual(caught.exception.code, 1)
        self._assert_restored()

    def test_unusable_repository_exits_two_without_cleanup(self):
        with mock.patch.object(
            baseline, "initialize", return_value=(None, None, None)
        ):
            with mock.patch.object(baseline.tempfile, "mkdtemp", self.mkdtemp):
                with self.assertRaises(SystemExit) as caught:
                    baseline.main()

        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(self.mkdtemp.created, [])
        self.assertEqual(self.repo.reset_calls, [])


if __name__ == "__main__":
    unittest.main()
