# `packages/agent-factory/src/base/read-only-bash.ts`

The read-only guard of the roles that never write (reviewers, orchestrator, architect, scout): a command of `bash` that…

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imported by

- [`packages/agent-factory/src/actions/git-tool.ts`](../actions/git-tool.ts.md)
- [`packages/agent-factory/src/pi/thread-shell.ts`](../pi/thread-shell.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ALLOWED_GIT_TEXT`](#interface-ALLOWED_GIT_TEXT) | constant | ×1 | ×1 |  | `packages/agent-factory/src/base/read-only-bash.ts:74` |
| [`bashRefusal`](#interface-bashRefusal) | function | ×1 | ×1 | Why `command` is refused for a read-only role, or null when it only reads or checks. | `packages/agent-factory/src/base/read-only-bash.ts:99-109` |
| [`gitRefusal`](#interface-gitRefusal) | function | ×1 | ×1 | Why `git &lt;args>` is refused, or null when it is a read-only command. | `packages/agent-factory/src/base/read-only-bash.ts:85-96` |
| [`refusalText`](#interface-refusalText) | constant | ×1 | ×1 | The reason a refused `bash` call is told. | `packages/agent-factory/src/base/read-only-bash.ts:174-175` |

<a id="interface-ALLOWED_GIT_TEXT"></a>

**`ALLOWED_GIT_TEXT`** · `packages/agent-factory/src/base/read-only-bash.ts:74` · constant · ×1 files · ×1 uses

```ts
export const ALLOWED_GIT_TEXT
```

<a id="interface-bashRefusal"></a>

**`bashRefusal`** · `packages/agent-factory/src/base/read-only-bash.ts:99-109` · function · ×1 files · ×1 uses

```ts
export function bashRefusal(command: string): string | null
```

Why `command` is refused for a read-only role, or null when it only reads or checks.

<a id="interface-gitRefusal"></a>

**`gitRefusal`** · `packages/agent-factory/src/base/read-only-bash.ts:85-96` · function · ×1 files · ×1 uses

```ts
export function gitRefusal(args: readonly string[]): string | null
```

Why `git <args>` is refused, or null when it is a read-only command.

<a id="interface-refusalText"></a>

**`refusalText`** · `packages/agent-factory/src/base/read-only-bash.ts:174-175` · constant · ×1 files · ×1 uses

```ts
export const refusalText
```

The reason a refused `bash` call is told.
