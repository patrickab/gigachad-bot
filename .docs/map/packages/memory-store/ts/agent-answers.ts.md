# `packages/memory-store/ts/agent-answers.ts`

Reads an agent's answer against its contract and words the request for agents that answer in a JSON block.

A contract is the description and JSON Schema of what an agent must hand back. The answer is the typed value the factory delivered, else the last fenced `json` block of the agent's report.

Consumes:
- `agent-definitions/contracts`: the contract type and `readStored`, which validates a value against it

Provides:
- The validated answer, or an Error naming what is missing, broken or unfitting
- The request lines that ask for the JSON block, with the contract's description and schema

Facts:
- A typed answer that is present but unfitting does not fall back to the report's block
- Only the block opened by the last ```json line is read: if it is unclosed or invalid, an earlier good block is not tried

## Directory

- [`packages/memory-store/ts/`](../ts.md)

## Imported by

- [`packages/memory-store/ts/plugin-kit.ts`](plugin-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentAnswer`](#interface-AgentAnswer) | interface | ×7 | ×5 | What an agent left. `answer`: null when none was asked for or the agent left no typed answer. | `packages/memory-store/ts/agent-answers.ts:8-11` |
| [`readAnswer`](#interface-readAnswer) | function | ×5 | ×4 | Drops unknown fields; throws an Error naming the fault of a missing, broken or unfitting answer. | `packages/memory-store/ts/agent-answers.ts:17-19` |
| [`jsonBlockRules`](#interface-jsonBlockRules) | function | ×2 | ×1 | Lines appended to a request whose answer has to come as a JSON block. | `packages/memory-store/ts/agent-answers.ts:22-39` |

<a id="interface-AgentAnswer"></a>

**`AgentAnswer`** · `packages/memory-store/ts/agent-answers.ts:8-11` · interface · ×7 files · ×5 uses

```ts
export interface AgentAnswer
```

What an agent left. `answer`: null when none was asked for or the agent left no typed answer.

<a id="interface-readAnswer"></a>

**`readAnswer`** · `packages/memory-store/ts/agent-answers.ts:17-19` · function · ×5 files · ×4 uses

```ts
export function readAnswer<T>(contract: AgentContract<T>, { report, answer }: AgentAnswer): T
```

Drops unknown fields; throws an Error naming the fault of a missing, broken or unfitting answer.

<a id="interface-jsonBlockRules"></a>

**`jsonBlockRules`** · `packages/memory-store/ts/agent-answers.ts:22-39` · function · ×2 files · ×1 uses

```ts
export function jsonBlockRules(contract: AgentContract<unknown>): string[]
```

Lines appended to a request whose answer has to come as a JSON block.
