"""File roots over fixed mounts, without the database, and a second writer beside a save through them."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import fcntl
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from lib.host_files.file_roots import FileRoots

SECOND_WRITER_TIMEOUT_SECONDS = 30


def mounted_roots(*directories: Path | str, host_access: bool = False) -> FileRoots:
    """File roots with *directories* mounted. Changes of the mounts are not saved."""
    repository = SimpleNamespace(
        load=lambda: [str(directory) for directory in directories],
        add=lambda folder: None,
        add_unless_removed=lambda folders: folders,
        remove=lambda folder, registered_as: None,
    )
    return FileRoots(repository=repository, host_access=host_access)


@contextmanager
def second_writer_during_save(
    monkeypatch: pytest.MonkeyPatch, roots: FileRoots, second_writer: Callable[[], object]
) -> Iterator[None]:
    """Run *second_writer* on another thread while the block's save through *roots* is between its read and its write.

    The save goes on once the second writer asks for a file lock or has ended. The block ends after both.
    """
    second_writer_waits_or_ended = threading.Event()
    lock_file, write_file = fcntl.flock, roots.write

    def run_second_writer() -> None:
        try:
            second_writer()
        finally:
            second_writer_waits_or_ended.set()

    # A daemon, so that a second writer that hangs fails the test instead of hanging it
    other_thread = threading.Thread(target=run_second_writer, daemon=True)

    def announcing_flock(file: int, operation: int) -> None:
        if threading.current_thread() is other_thread:
            second_writer_waits_or_ended.set()
        lock_file(file, operation)

    def write_once_the_second_writer_began(path: str, content: str) -> Path:
        if threading.current_thread() is threading.main_thread():
            other_thread.start()
            assert second_writer_waits_or_ended.wait(SECOND_WRITER_TIMEOUT_SECONDS)
        return write_file(path, content)

    monkeypatch.setattr(fcntl, "flock", announcing_flock)
    monkeypatch.setattr(roots, "write", write_once_the_second_writer_began)
    yield
    other_thread.join(SECOND_WRITER_TIMEOUT_SECONDS)
    assert not other_thread.is_alive()
