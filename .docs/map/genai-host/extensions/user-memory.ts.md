# `genai-host/extensions/user-memory.ts`

Pi extension that puts the user's long-term memory rules and topics into an agent thread's system prompt.

Roles that carry the user memory tools load it, so the model knows from its first turn what is remembered about the user and how to use it, without a tool call.

Consumes:
- The ready-made prompt block of the memory-store package: memory rules, pinned topics and the topic index
- The library's default memory location, the same one genai-host's memory tools use

Provides:
- The memory block appended after the system prompt of every turn

Invariants:
- The block is read once per session and stays the same text, so the prompt cache holds
- A failed read never stops the thread: it runs without the block and shows one warning

State:
- The session's prompt block, in memory, replaced at each session start

Facts:
- Memory changed during a session does not show in its prompt; the memory tools do read the current state

## Directory

- [`genai-host/extensions/`](../extensions.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `genai-host/extensions/user-memory.ts:16-32` |

<a id="interface-default"></a>

**`default`** · `genai-host/extensions/user-memory.ts:16-32` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI)
```
