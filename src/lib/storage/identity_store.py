"""Finds the database user behind a trusted login and keeps track of their devices, one per loaded page of the app."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from uuid import UUID

    from psycopg_pool import ConnectionPool

DEVICE_SEEN_INTERVAL = timedelta(minutes=1)
# Longer than any request runs, whose writes name its device. A page unseen for longer is registered again.
DEVICE_RETENTION = timedelta(days=7)


def resolve_user(pool: ConnectionPool, login: str, device_id: UUID | None) -> UUID:
    """The user owning *login*, registered with *device_id* when new.

    Refreshes the device every `DEVICE_SEEN_INTERVAL` and then removes the user's devices unseen for `DEVICE_RETENTION`.
    """
    # Runs for every request: writing each time would queue a user's concurrent requests on one row lock.
    with pool.connection() as connection:
        known = connection.execute(
            """
            SELECT users.id, devices.user_id IS NOT DISTINCT FROM users.id AND devices.last_seen_at > now() - %s
            FROM users LEFT JOIN devices ON devices.id = %s
            WHERE users.tailscale_login = %s
            """,
            (DEVICE_SEEN_INTERVAL, device_id, login),
        ).fetchone()
    if known is not None and (device_id is None or known[1]):
        return known[0]
    with pool.connection() as connection, connection.transaction():
        user_id = connection.execute(
            """
            INSERT INTO users (tailscale_login) VALUES (%s)
            ON CONFLICT (tailscale_login) DO UPDATE SET tailscale_login = EXCLUDED.tailscale_login
            RETURNING id
            """,
            (login,),
        ).fetchone()[0]
        if device_id is not None:
            connection.execute(
                """
                INSERT INTO devices (id, user_id) VALUES (%s, %s)
                ON CONFLICT (id) DO UPDATE SET user_id = EXCLUDED.user_id, last_seen_at = now()
                """,
                (device_id, user_id),
            )
            connection.execute(
                "DELETE FROM devices WHERE user_id = %s AND last_seen_at < now() - %s", (user_id, DEVICE_RETENTION),
            )
    return user_id
