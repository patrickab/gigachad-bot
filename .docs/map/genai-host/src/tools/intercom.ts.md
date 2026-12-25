# `genai-host/src/tools/intercom.ts`

The agent tool by which agent sessions message each other: list, send, ask, reply, read.

It lets sessions of any harness talk, including a Pi running in a terminal. The recipient is woken with one line holding the message, or a pointer to read it when it is too long or has several lines. A question does not block its asker: the reply wakes the asker later as a message of its own.

Consumes:
- The engine's session list and the wake line to a session, which holds at most 500 characters
- The workspace lookup of a session, which tells that a session the engine once listed was deleted

Provides:
- Messages, questions and replies between sessions; each call returns once its message is delivered
- The wake line of an ask, and reading it while it is open, name the message id to reply with
- A list of running sessions and those of the last 24 hours, at most 30, and a query over all sessions

Invariants:
- A message can be read only by the session it was sent to
- A reply with a message id answers that ask or is refused; it does not fall back to another open ask
- An ask is closed before its reply is delivered and opened again when the delivery fails, so it is answered once and a failed reply can be repeated
- Shortening a wake line cuts the sender part, not the read and reply hints at its end

State:
- The last 256 messages with their open asks, the sessions that called the tool and those the engine ever listed, in memory only: a restart drops them

Facts:
- An ask has no timeout: it stays open until its reply is delivered or it is evicted as one of the oldest messages
- A terminal session the engine does not know can be reached only after it called this tool once
- A recipient is matched by exact id, then title, then id prefix; the asker in a reply only by id prefix, not by title
- In a reply the message id decides over a named asker, which is then ignored
- A reply without a message id or asker goes to the one ask that waits, even when it was meant for an ask that has ended

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`intercomTools`](#interface-intercomTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/intercom.ts:65-81` |

<a id="interface-intercomTools"></a>

**`intercomTools`** · `genai-host/src/tools/intercom.ts:65-81` · constant · ×1 files · ×1 uses

```ts
export const intercomTools: ToolFactory
```
