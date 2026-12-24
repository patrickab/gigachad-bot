# `genai-host/src/tools/intercom.ts`

The agent tool by which agent sessions message each other: list, send, ask and wait, reply, read.

It lets sessions of any harness talk, including a Pi running in a terminal. The recipient is woken with one line holding the message, or a pointer to read it when it is too long or has several lines.

Consumes:
- The engine's session list and the wake line to a session, which holds at most 500 characters

Provides:
- Messages between sessions, and questions whose call blocks until the reply, a timeout or an abort

Invariants:
- An ask is registered before its recipient is woken, so an immediate reply finds it
- A message can be read only by the session it was sent to

State:
- The last 256 messages, the open asks and the sessions that called the tool, in memory only: a restart drops them

Facts:
- The list action answers one line for every session that is not archived, however many there are: the text has no limit here
- Listing, sending and asking each read the engine's whole session list
- A terminal session the engine does not know can be reached only after it called this tool once
- A recipient is matched by exact id, then title, then id prefix; the asker in a reply only by id prefix, not by title
- A reply after the ask timed out is refused when no other ask waits for that session, which then has to send a message instead; while exactly one other waits, a reply that names no asker goes to that one
- Asks wait 10 minutes by default and at most one hour

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`intercomTools`](#interface-intercomTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/intercom.ts:60-76` |

<a id="interface-intercomTools"></a>

**`intercomTools`** · `genai-host/src/tools/intercom.ts:60-76` · constant · ×1 files · ×1 uses

```ts
export const intercomTools: ToolFactory
```
