# `db/schema/0028_thread_factory_sessions.sql`

Table of factory agent sessions imported as hidden engine threads (t3 import sweep).

Written only by ThreadOwners.mark_factory_session (called from factory_sessions._FactoryOwners.register_import); read by ThreadOwners._HIDDEN (list filter), factory_sessions._todo (skip set) and ThreadOwners.factory_session_files (tests only). Rows cascade with agent_threads.

Consumes:
- agent_threads(thread_id)

Provides:
- thread_factory_sessions(thread_id, session_file UNIQUE, role, caller_kind, caller_id, created_at)
- index thread_factory_sessions_caller

Invariants:
- Every row's thread is hidden from every thread list through thread_owners._HIDDEN but stays owned/readable by id

## Directory

- [`db/schema/`](../schema.md)
