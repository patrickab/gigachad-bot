# `packages/agent-factory/src/pi/git-tool.ts`

A read-only git tool for agents that explore code, and the rule deciding which git commands only read

Scouts, the agents that explore a repository without changing it, need its history but must not alter it. The tool runs one git command without a shell after checking it against a list of reading commands. The same check guards git inside the read-only shell.

Consumes:
- The git arguments as a list, run in the call's working directory

Provides:
- The reason a git command is refused, or none when it only reads
- The output limit for command output shown to a model, shared with the read-only shell

Invariants:
- Only listed subcommands run; `branch`, `tag`, `remote` and `worktree` only in their listing forms
- The options `--output`, `--open-files-in-pager`, `--upload-pack` and `--exec`, which write a file or start a program, are refused, also when abbreviated, since git accepts any unambiguous prefix of a long option

Facts:
- Shell metacharacters are refused although no shell runs: a model writing them expects chaining it would not get. This also refuses a search pattern that holds `|`, `<` or `;`
- Every option starting with `-O` is refused for grep's pager, whichever the subcommand; an `O` inside a cluster of short options (`-nO<pager>`) passes and starts the pager
- Optional locks are switched off so that `git status` does not refresh the index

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
