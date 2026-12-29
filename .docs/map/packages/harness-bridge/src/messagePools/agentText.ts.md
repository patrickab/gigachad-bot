# `packages/harness-bridge/src/messagePools/agentText.ts`

Words a pool message as the text an agent reads and as a one-line summary for people.

The pool tool, the delivery into agent sessions and the owner's program all get the text from here, so a message reads the same on each way.

Consumes:
- The pool owner's member list, to name the sender; a failure leaves the address alone

Provides:
- The full text: heading with id, sender and pool, text, data, and for a question or a returned message what to do
- A summary line of at most 500 characters
- A question's answer instruction names the pool tool's `reply`, unless the opener's `answeringCall` gives another call for it

Facts:
- The agent factory reads coders' questions back out of orchestrator prompts with a regular expression over this wording (wave/orchestrator-session.ts), so a changed wording breaks that reading
- The members are asked as seen by the message's recipient; the `from` of a returned message is the address that never received the original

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
| [`AgentText`](#interface-AgentText) | type | ×1 | ×1 |  | `packages/harness-bridge/src/messagePools/agentText.ts:9` |
| [`AnsweringCall`](#interface-AnsweringCall) | type | ×1 | ×1 | The call that answers `question`; undefined: `reply` of the pools' own tool. | `packages/harness-bridge/src/messagePools/agentText.ts:7` |
| [`agentText`](#interface-agentText) | function | ×1 | ×1 | `text`: the whole message with sender, pool, data and how to answer. `summary`: one line of 1 to 500 characters for… | `packages/harness-bridge/src/messagePools/agentText.ts:12-18` |

<a id="interface-AgentText"></a>

**`AgentText`** · `packages/harness-bridge/src/messagePools/agentText.ts:9` · type · ×1 files · ×1 uses

```ts
export type AgentText
```

<a id="interface-AnsweringCall"></a>

**`AnsweringCall`** · `packages/harness-bridge/src/messagePools/agentText.ts:7` · type · ×1 files · ×1 uses

```ts
export type AnsweringCall
```

The call that answers `question`; undefined: `reply` of the pools' own tool.

<a id="interface-agentText"></a>

**`agentText`** · `packages/harness-bridge/src/messagePools/agentText.ts:12-18` · function · ×1 files · ×1 uses

```ts
export async function agentText(message: PoolMessage, options: { toolName: string; owner: PoolOwner; answeringCall?: AnsweringCall }): Promise<AgentText>
```

`text`: the whole message with sender, pool, data and how to answer. `summary`: one line of 1 to 500 characters for people.
