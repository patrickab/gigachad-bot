# `packages/harness-bridge/src/subagents/report.ts`

What a parent reads of an ended subagent.

## Directory

- [`packages/harness-bridge/src/subagents/`](../subagents.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/subagents/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/subagents/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reportMessage`](#interface-reportMessage) | function | ×1 | ×2 | The text for the parent's agent, with a line for its user. | `packages/harness-bridge/src/subagents/report.ts:9-19` |

<a id="interface-reportMessage"></a>

**`reportMessage`** · `packages/harness-bridge/src/subagents/report.ts:9-19` · function · ×1 files · ×2 uses

```ts
export function reportMessage(subagent: Subagent, report: string): Pick<InjectedContext, "text" | "summary" | "outcome">
```

The text for the parent's agent, with a line for its user.
