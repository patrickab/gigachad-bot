# `packages/agent-factory/src/base/git-rules.ts`

Which `git` calls the `git` tool (`actions/git-tool.ts`) runs: read-only subcommands alone, with no argument that…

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
