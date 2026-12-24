# `db/schema/0022_decision_asks.sql`

Stores questions agents put to the owner, decisions they took for the owner, and the owner's overrules.

Agents working in the background need a place to ask and to report what they decided alone. Answers and corrections are saved first and then delivered to the agent, so a failed delivery loses nothing.

Provides:
- The open questions, the decided entries and the delivery state the decision library works with

Invariants:
- A question or decision names at least one origin: a session, a wave or a task
- Answer text and answer time are set together, and a question is answered at most once

Facts:
- The records belong to the host, not to a user
- An overrule can name a decision held in the factory (`factory:<key>`), so it has no reference the database could check
- Delivery is sent, pending or failed, with the error text beside it

## Directory

- [`db/schema/`](../schema.md)
