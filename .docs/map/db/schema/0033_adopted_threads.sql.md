# `db/schema/0033_adopted_threads.sql`

Table of Pi-engine sessions adopted as threads of the owner login.

Written by ThreadOwners.adopt (Pi adoption path). Its only reader is ThreadOwners.adopted(), whose only caller is thread_imports.importable_sessions in the branch where the engine does not list sessions itself (t3).

Consumes:
- agent_threads(thread_id)

Provides:
- adopted_threads(thread_id, adopted_at)

Invariants:
- The comment still says 'back on t3, an adopted session's file is offered and swept for import'

## Directory

- [`db/schema/`](../schema.md)
