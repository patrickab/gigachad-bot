# `genai-host/extensions/user-memory.ts`

Pi extension that puts the user's long-term memory rules and topics into an agent thread's system prompt.

The model knows from its first turn what is remembered about the user and how to use it, without a tool call. roles/coding.role.md loads it together with the memory tools.

Consumes:
- The ready-made prompt block of the memory-store package: memory rules, pinned topics and the topic index

Provides:
- The memory block appended after the system prompt of every turn

Invariants:
- The block is read once at each start of the thread's Pi process and stays the same text until the next start, so the prompt cache holds
- A failed read never stops the thread: it runs without the block and shows one warning
- It passes no root, so it follows MEMORY_STORE_ROOT like genai-host's memory tools

State:
- The session's prompt block, in memory, replaced at each session start

Facts:
- Memory changed while the thread's Pi process runs does not show in its prompt until that process is started again (the engine closes an idle one after 30 minutes); the memory tools do read the current state

## Directory

- [`genai-host/extensions/`](../extensions.md)

## Imports

- [`genai-host/src/json.ts`](../src/json.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `genai-host/extensions/user-memory.ts:9-26` |

<a id="interface-default"></a>

**`default`** · `genai-host/extensions/user-memory.ts:9-26` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI)
```
