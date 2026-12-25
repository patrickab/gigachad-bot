# `packages/agent-factory/src/pi/read-only-bash.ts`

Keeps the shell of agents that must not change files read-only, by refusing commands that write

Reviewers, orchestrators, architects and scouts need a shell to search, test and type check, but must not edit the work they look at. A command line is checked before it runs and refused with the rule it breaks. The guard blocks Pi's own `bash`, in a factory Pi process and in a reading thread's Pi.

Consumes:
- The command line of a `bash` tool call

Provides:
- The reason a command line or a `git` call is refused, or none when it only reads or checks
- The guard on Pi's `bash`

Invariants:
- The simple commands of a line are checked by name, also behind the listed wrappers such as `env`, `timeout`, `xargs` and `bash -c`, and behind the first `-exec` of a `find`; a later `-exec`, a command given by its path (`/bin/rm`) and one behind an unlisted wrapper (`eval`) pass
- Only listed git subcommands pass; `branch`, `tag`, `remote` and `worktree` only in their listing forms
- The git options `--output`, `--open-files-in-pager`, `--upload-pack` and `--exec`, which write a file or start a program, are refused, also when abbreviated
- It imports nothing at run time, because a thread's Pi loads it at its start

Facts:
- It guards against a slip and is no sandbox: scripts and tests it lets through can still write; the check of the worktree after a reviewer's or orchestrator's run is what holds the rule
- Quotes are not understood: a `>` or a separator inside a quoted argument counts as shell syntax, so an innocent search can be refused
- A wrapper option that takes a value must be listed with its wrapper, else its value is taken for the command
- Git arguments with shell metacharacters are refused although no shell runs them, so a search pattern holding `|`, `<` or `;` is refused
- A git argument starting with `-O` is refused under every subcommand; an `O` inside a cluster of short options (`-nO<pager>`) passes and starts the pager

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imported by

- [`packages/agent-factory/src/pi/git-tool.ts`](git-tool.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](reviewer-tool.ts.md)
- [`packages/agent-factory/src/pi/scout-map-write.ts`](scout-map-write.ts.md)
- [`packages/agent-factory/src/pi/thread-shell.ts`](thread-shell.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`guardReadOnlyBash`](#interface-guardReadOnlyBash) | function | ×3 | ×3 | Refuses a `bash` call whose command writes, before it runs. | `packages/agent-factory/src/pi/read-only-bash.ts:175-182` |
| [`ALLOWED_GIT_TEXT`](#interface-ALLOWED_GIT_TEXT) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pi/read-only-bash.ts:75` |
| [`gitRefusal`](#interface-gitRefusal) | function | ×1 | ×1 | Why `git &lt;args>` is refused, or null when it is a read-only command. | `packages/agent-factory/src/pi/read-only-bash.ts:86-97` |
| [`bashRefusal`](#interface-bashRefusal) | function | ×0 | ×0 | Why `command` is refused for a read-only role, or null when it only reads or checks. | `packages/agent-factory/src/pi/read-only-bash.ts:100-110` |

<a id="interface-guardReadOnlyBash"></a>

**`guardReadOnlyBash`** · `packages/agent-factory/src/pi/read-only-bash.ts:175-182` · function · ×3 files · ×3 uses

```ts
export function guardReadOnlyBash(pi: ExtensionAPI): void
```

Refuses a `bash` call whose command writes, before it runs.

<a id="interface-ALLOWED_GIT_TEXT"></a>

**`ALLOWED_GIT_TEXT`** · `packages/agent-factory/src/pi/read-only-bash.ts:75` · constant · ×1 files · ×1 uses

```ts
export const ALLOWED_GIT_TEXT
```

<a id="interface-gitRefusal"></a>

**`gitRefusal`** · `packages/agent-factory/src/pi/read-only-bash.ts:86-97` · function · ×1 files · ×1 uses

```ts
export function gitRefusal(args: readonly string[]): string | null
```

Why `git <args>` is refused, or null when it is a read-only command.

<a id="interface-bashRefusal"></a>

**`bashRefusal`** · `packages/agent-factory/src/pi/read-only-bash.ts:100-110` · function · ×0 files · ×0 uses

```ts
export function bashRefusal(command: string): string | null
```

Why `command` is refused for a read-only role, or null when it only reads or checks.
