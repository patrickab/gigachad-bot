# `packages/agent-factory/src/pi/git-tool.ts`

A scout's read-only `git` tool: runs `git <args>` without a shell, for the history the read tools cannot see.

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/read-only-bash.ts`](read-only-bash.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GIT_TOOL`](#interface-GIT_TOOL) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pi/git-tool.ts:77-92` |
| [`gitRefusal`](#interface-gitRefusal) | function | ×1 | ×1 | Why `git &lt;args>` is refused, or null when it is a read-only command. | `packages/agent-factory/src/pi/git-tool.ts:55-66` |
| [`limitedOutput`](#interface-limitedOutput) | function | ×1 | ×1 | A command's output for the model: `(no output)` when empty, cut at `MAX_OUTPUT_CHARACTERS`. | `packages/agent-factory/src/pi/git-tool.ts:69-73` |

<a id="interface-GIT_TOOL"></a>

**`GIT_TOOL`** · `packages/agent-factory/src/pi/git-tool.ts:77-92` · constant · ×1 files · ×1 uses

```ts
export const GIT_TOOL: AgentTool
```

<a id="interface-gitRefusal"></a>

**`gitRefusal`** · `packages/agent-factory/src/pi/git-tool.ts:55-66` · function · ×1 files · ×1 uses

```ts
export function gitRefusal(args: readonly string[]): string | null
```

Why `git <args>` is refused, or null when it is a read-only command.

<a id="interface-limitedOutput"></a>

**`limitedOutput`** · `packages/agent-factory/src/pi/git-tool.ts:69-73` · function · ×1 files · ×1 uses

```ts
export function limitedOutput(output: string): string
```

A command's output for the model: `(no output)` when empty, cut at `MAX_OUTPUT_CHARACTERS`.
