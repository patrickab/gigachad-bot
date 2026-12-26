# `genai-host/src/tools/intercom.ts`

Decides which agent sessions can message each other through the `intercom` tool, and opens the store of their messages.

All sessions share one message pool, a group whose members may write to each other. harness-bridge provides the tool, stores the messages and delivers them; this file tells it who is in the pool, how a session is shown and whether it still exists. The tool host opens it at its start and hands it to the tool server.

Consumes:
- The engine's session list and single lookups, through the connection the host gives
- harness-bridge's message pools, which own the tool, the store, delivery and returns

Provides:
- The pool with every session as member under its own id, nobody above anybody, so a question needs a default
- A listing with the viewer first, then running sessions, then those of the last 24 hours; the rest is found by query only
- The lookup of one engine session that answers undefined for an unknown one, which the tool host uses too

Invariants:
- Only the engine's `not_found` reads as a session that is gone; any other failure rejects, or messages would go back to their senders
- A session the engine knows is taken off the record of callers, or its deletion would go unnoticed
- An archived session is not listed but still counts as a member, so it gets its messages and answers
- A state file that cannot be read rejects the opening; it is not replaced by an empty one

State:
- intercom-messages.sqlite: the messages, written by harness-bridge
- intercom-callers.json: the last call of each session the engine did not know when it called; forgotten 30 days after that call

Facts:
- The viewer leads the listing because the tool shows at most 30 members and would otherwise cut it off
- A caller is recorded when the tool asks for its seats, which it does at each call
- The engine's list is read for every message text, so simultaneous reads share one

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/tools/host.ts`](host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`INTERCOM_TOOL_NAME`](#interface-INTERCOM_TOOL_NAME) | constant | ×1 | ×1 |  | `genai-host/src/tools/intercom.ts:20` |
| [`knownSession`](#interface-knownSession) | function | ×1 | ×2 | The engine's summary of `session`, undefined when it does not know the session. | `genai-host/src/tools/intercom.ts:56-63` |
| [`openIntercom`](#interface-openIntercom) | function | ×1 | ×1 | Opens the pool of all sessions, with its messages and callers kept in `stateDirectory`. | `genai-host/src/tools/intercom.ts:48-53` |

<a id="interface-INTERCOM_TOOL_NAME"></a>

**`INTERCOM_TOOL_NAME`** · `genai-host/src/tools/intercom.ts:20` · constant · ×1 files · ×1 uses

```ts
export const INTERCOM_TOOL_NAME
```

<a id="interface-knownSession"></a>

**`knownSession`** · `genai-host/src/tools/intercom.ts:56-63` · function · ×1 files · ×2 uses

```ts
export async function knownSession(engine: Engine, session: SessionId): Promise<SessionSummary | undefined>
```

The engine's summary of `session`, undefined when it does not know the session.

<a id="interface-openIntercom"></a>

**`openIntercom`** · `genai-host/src/tools/intercom.ts:48-53` · function · ×1 files · ×1 uses

```ts
export async function openIntercom(engine: Engine, stateDirectory: string): Promise<MessagePools>
```

Opens the pool of all sessions, with its messages and callers kept in `stateDirectory`.
