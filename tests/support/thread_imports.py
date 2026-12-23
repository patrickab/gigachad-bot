"""Rows of threads imported from terminal sessions."""

from psycopg_pool import ConnectionPool

from lib.thread_imports import ImportedThread


def record_import(pool: ConnectionPool, imported: ImportedThread) -> None:
    """Insert an `imported_threads` row, as earlier imports left them; the thread must be registered first."""
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO imported_threads"
            " (thread_id, source, path, continuable, history_end_item_id, archived, synced_last_entry)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (
                imported.thread_id,
                imported.source,
                str(imported.path),
                imported.continuable,
                imported.history_end_item_id,
                imported.archived,
                imported.synced_last_entry,
            ),
        )
