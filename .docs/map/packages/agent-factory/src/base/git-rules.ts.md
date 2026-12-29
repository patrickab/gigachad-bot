# `packages/agent-factory/src/base/git-rules.ts`

Decides which git commands an agent's git tool may run: read-only ones, with no option that writes or starts a program.

Provides:
- For a list of git arguments, the reason it is refused or null
- The text naming the allowed subcommands

Invariants:
- `branch`, `tag`, `remote` and `worktree` pass only in their listing forms
- Writing or program-starting long options are refused also as an abbreviated prefix, which git accepts

Facts:
- An argument holding `;`, `&`, `|`, `<`, `>`, a backtick, a newline or `$(` is refused, also a search pattern or format string
- Every argument starting with `-O` is refused, whatever the subcommand
- A bare `git branch`, or one with only `-v`, is refused: a listing flag is needed

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imported by

- [`packages/agent-factory/src/actions/git-tool.ts`](../actions/git-tool.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ALLOWED_GIT_TEXT`](#interface-ALLOWED_GIT_TEXT) | constant | ×1 | ×1 |  | `packages/agent-factory/src/base/git-rules.ts:37` |
| [`gitRefusal`](#interface-gitRefusal) | function | ×1 | ×1 | Why `git &lt;args>` is refused, or null when it is a read-only command. | `packages/agent-factory/src/base/git-rules.ts:48-59` |

<a id="interface-ALLOWED_GIT_TEXT"></a>

**`ALLOWED_GIT_TEXT`** · `packages/agent-factory/src/base/git-rules.ts:37` · constant · ×1 files · ×1 uses

```ts
export const ALLOWED_GIT_TEXT
```

<a id="interface-gitRefusal"></a>

**`gitRefusal`** · `packages/agent-factory/src/base/git-rules.ts:48-59` · function · ×1 files · ×1 uses

```ts
export function gitRefusal(args: readonly string[]): string | null
```

Why `git <args>` is refused, or null when it is a read-only command.
