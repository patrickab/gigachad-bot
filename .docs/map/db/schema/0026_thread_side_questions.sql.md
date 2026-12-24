# `db/schema/0026_thread_side_questions.sql`

Marks the hidden threads behind side questions, which a user asks beside a running agent thread (/btw).

A side question runs in a copy of the thread, so it does not disturb the conversation. The mark keeps these copies out of the thread lists.

Consumes:
- The owner row of 0022_agent_threads.sql

Provides:
- Which threads the lists leave out, and to which thread each side question belongs

Invariants:
- Written only by the thread owners library

Facts:
- The parent has no database reference on purpose: deleting the parent would drop the mark and make the hidden copy appear in the lists
- Hidden threads stay readable by their id

## Directory

- [`db/schema/`](../schema.md)
