# `packages/memory-store/ts/agent-answers.ts`

Reads what an agent answered by its contract: the typed value of the factory, else the last fenced `json` block of the…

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
