# `db/schema/0023_thread_secret_requests.sql`

Stores the secrets an agent thread asked the user for, as password-manager references, never as values.

Consumes:
- The owner row of 0022_agent_threads.sql

Provides:
- The open requests of a thread and how each was settled

Invariants:
- No secret value is ever stored: the reference (`bw://` or `op://`) is resolved through the password manager's command line when needed
- An open request has no settling time, a settled one has
- Written only by the thread secrets library

Facts:
- The rule for an answered request is replaced by 0024_thread_secret_values.sql, which adds answers by value

## Directory

- [`db/schema/`](../schema.md)
