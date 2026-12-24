# `packages/agent-factory/src/pi/read-only-bash.ts`

Keeps the shell of agents that must not change files read-only, by refusing commands that write

Reviewers, orchestrators, architects and scouts need a shell to search, test and type check, but must not edit the work they look at. A command line is checked before it runs and refused with the rule it breaks. On Pi this guards the built-in shell; a thread gets its own shell tool with the same check.

Consumes:
- The command line as text, and the read-only git rule of the git tool

Provides:
- The reason a command line is refused, or none when it only reads or checks
- The guard on Pi's `bash`, and a `bash` tool for threads that have none

Invariants:
- The simple commands of a line are checked by name, also behind the listed wrappers such as `env`, `timeout`, `xargs` and `bash -c`, and behind the first `-exec` of a `find`; a later `-exec`, a command given by its path (`/bin/rm`) and one behind an unlisted wrapper (`eval`) pass

Facts:
- It guards against a slip and is no sandbox: scripts and tests it lets through can still write; the check of the worktree after a reviewer's or orchestrator's run is what holds the rule
- Quotes are not understood: a `>` or a separator inside a quoted argument counts as shell syntax, so an innocent search can be refused
- A wrapper option that takes a value must be listed with its wrapper, else its value is taken for the command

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
