"""Which threads this backend may change: a preview only those it created."""

import logging

from pydantic import TypeAdapter

from config import own_threads_file

log = logging.getLogger(__name__)

_OWN_THREAD_IDS = TypeAdapter(list[str])


def is_foreign_thread(thread_id: str) -> bool:
    """Whether this backend is a preview that did not create the thread; also when it cannot tell."""
    own_threads = own_threads_file()
    if own_threads is None:
        return False
    try:
        return thread_id not in _OWN_THREAD_IDS.validate_json(own_threads.read_bytes())
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        log.exception("The own-threads file %s is unreadable: refusing changes to thread %s", own_threads, thread_id)
        return True
