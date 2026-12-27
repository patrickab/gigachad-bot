# `packages/harness-bridge/src/messagePools/agentText.ts`

Words a pool message as the text an agent reads and as a one-line summary for people.

The pool tool's read and the delivery into agent sessions both use it, so a message reads the same on both ways.

Consumes:
- The pool owner's member list, to name the sender; a failure leaves the address alone

Provides:
- The full text: heading with id, sender and pool, text, data, and for a question or a returned message what to do
- A summary line of at most 500 characters

Facts:
- The agent factory reads coders' questions back out of orchestrator prompts with a regular expression over this wording (wave/orchestrator-session.ts), so a changed wording breaks that reading

## Directory

- [`packages/harness-bridge/src/messagePools/`](../messagePools.md)

## Imports

- [`packages/harness-bridge/src/messagePools/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/messagePools/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/messagePools/tool.ts`](tool.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`agentText`](#interface-agentText) | function | ×2 | ×2 | What the recipient reads of `message`: `text` whole, with sender, pool, data and how to answer a question through tool… | `packages/harness-bridge/src/messagePools/agentText.ts:15-21` |
| [`AgentText`](#interface-AgentText) | type | ×1 | ×1 |  | `packages/harness-bridge/src/messagePools/agentText.ts:9` |

<a id="interface-agentText"></a>

**`agentText`** · `packages/harness-bridge/src/messagePools/agentText.ts:15-21` · function · ×2 files · ×2 uses

```ts
export async function agentText(message: PoolMessage, options: { toolName: string; owner: PoolOwner }): Promise<AgentText>
```

What the recipient reads of `message`: `text` whole, with sender, pool, data and how to answer a question through
tool `toolName`; `summary` one line of 1 to 500 characters for people.

<a id="interface-AgentText"></a>

**`AgentText`** · `packages/harness-bridge/src/messagePools/agentText.ts:9` · type · ×1 files · ×1 uses

```ts
export type AgentText
```
