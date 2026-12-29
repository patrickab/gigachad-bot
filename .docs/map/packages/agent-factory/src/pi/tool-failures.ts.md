# `packages/agent-factory/src/pi/tool-failures.ts`

Records the failed tool calls of a Pi session in the factory's failure log.

Consumes:
- Pi's tool execution start and end events
- The failure log of `agents/tool-failures.ts`
- From the caller, the role and plan a failure counts for

Provides:
- A log entry per failed tool call with its arguments, result and session id

Facts:
- Arguments are kept from the start event until the call ends
- The role and plan are asked for after the failure; null records nothing

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/agents/tool-failures.ts`](../agents/tool-failures.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`recordToolFailures`](#interface-recordToolFailures) | function | ×1 | ×1 | Records every failed tool call of `pi`, attributed to the role and plan `attribute` names at its end (null: nothing is… | `packages/agent-factory/src/pi/tool-failures.ts:6-20` |

<a id="interface-recordToolFailures"></a>

**`recordToolFailures`** · `packages/agent-factory/src/pi/tool-failures.ts:6-20` · function · ×1 files · ×1 uses

```ts
export function recordToolFailures(
  pi: ExtensionAPI,
  attribute: (ctx: ExtensionContext) => Promise<{ role: string; plan: string | null } | null>,
): void
```

Records every failed tool call of `pi`, attributed to the role and plan `attribute` names at its end (null: nothing is recorded).
