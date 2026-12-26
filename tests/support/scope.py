"""A user scope without the database (no package)."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace


class RecordingScope:
    """`UserScope` stand-in that keeps every recorded change."""

    def __init__(self) -> None:
        self.changes: list[dict] = []

    @contextmanager
    def connection(self):
        yield SimpleNamespace(transaction=nullcontext)

    def record(self, connection, **change) -> None:
        self.changes.append(change)
