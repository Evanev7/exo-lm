"""A process opens Metal's shader caches while no other exo-lm of its user does: two that open
one at the same moment can deadlock (exo.engine.runner.open_metal_caches_one_process_at_a_time).
"""

import fcntl
import os
import subprocess
import sys

import pytest

from exo.engine.runner import metal_open_lock_path

pytestmark = pytest.mark.skipif(
    metal_open_lock_path() is None, reason="Metal's shader caches are macOS's"
)

_PREPARE = "from exo.engine.runner import prepare_mlx; prepare_mlx(); print('prepared')"


def test_a_process_waits_for_the_one_that_is_opening_the_caches() -> None:
    """With the lock held here, as by a process in the middle of opening its caches, another
    does not start on its own; let go of, it does."""
    path = metal_open_lock_path()
    assert path is not None
    lock = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        other = subprocess.Popen(  # noqa: S603
            [sys.executable, "-c", _PREPARE], stdout=subprocess.PIPE, text=True
        )
        try:
            # Alone it is prepared in well under a second, the import of MLX included
            with pytest.raises(subprocess.TimeoutExpired):
                other.wait(timeout=3)
            fcntl.flock(lock, fcntl.LOCK_UN)
            assert other.communicate(timeout=30)[0] == "prepared\n"
            assert other.returncode == 0
        finally:
            other.kill()
            other.wait()
    finally:
        os.close(lock)
