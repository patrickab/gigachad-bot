# `packages/agent-factory/src/pi/read-only-bash.ts`

The read-only guard of `bash` for the roles that never write (reviewers, orchestrator, architect, scout): a command…

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/pi/git-tool.ts`](git-tool.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](reviewer-tool.ts.md)
- [`packages/agent-factory/src/pi/scout-map-write.ts`](scout-map-write.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`guardReadOnlyBash`](#interface-guardReadOnlyBash) | function | ×2 | ×2 | Refuses a `bash` call whose command writes, before it runs. | `packages/agent-factory/src/pi/read-only-bash.ts:122-129` |
| [`READ_ONLY_BASH_TOOL`](#interface-READ_ONLY_BASH_TOOL) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pi/read-only-bash.ts:136-151` |
| [`bashRefusal`](#interface-bashRefusal) | function | ×0 | ×0 | Why `command` is refused for a read-only role, or null when it only reads or checks. | `packages/agent-factory/src/pi/read-only-bash.ts:48-58` |

<a id="interface-guardReadOnlyBash"></a>

**`guardReadOnlyBash`** · `packages/agent-factory/src/pi/read-only-bash.ts:122-129` · function · ×2 files · ×2 uses

```ts
export function guardReadOnlyBash(pi: ExtensionAPI): void
```

Refuses a `bash` call whose command writes, before it runs.

<a id="interface-READ_ONLY_BASH_TOOL"></a>

**`READ_ONLY_BASH_TOOL`** · `packages/agent-factory/src/pi/read-only-bash.ts:136-151` · constant · ×1 files · ×1 uses

```ts
export const READ_ONLY_BASH_TOOL: AgentTool
```

<a id="interface-bashRefusal"></a>

**`bashRefusal`** · `packages/agent-factory/src/pi/read-only-bash.ts:48-58` · function · ×0 files · ×0 uses

```ts
export function bashRefusal(command: string): string | null
```

Why `command` is refused for a read-only role, or null when it only reads or checks.
