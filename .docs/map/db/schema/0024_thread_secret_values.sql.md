# `db/schema/0024_thread_secret_values.sql`

Lets the user answer an agent's secret request with a typed value, of which only the fact is recorded.

Consumes:
- The table of 0023_thread_secret_requests.sql

Provides:
- A mark that a request was answered by value

Invariants:
- An answered request has either a reference or the by-value mark, never both
- The value itself is held in the agent host's memory and never reaches the database

Facts:
- The value is gone when the agent host's memory is, while the row still says answered
- It drops the old rule by the name PostgreSQL gave it, since the first step left it unnamed

## Directory

- [`db/schema/`](../schema.md)
