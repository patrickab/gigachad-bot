# `packages/agent-factory/src/workspace/config-form.ts`

The setup form of a repository's `factory.yaml`: what it shows (`readForm`) and what saving does (`saveForm`).

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/draft.ts`](../base/draft.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`committedText`](#interface-committedText) | function | ×1 | ×1 | The `factory.yaml` committed on `repo`'s default branch, null without one: a save with another branch checked out… | `packages/agent-factory/src/workspace/config-form.ts:254-257` |
| [`readForm`](#interface-readForm) | function | ×1 | ×1 | The form of `repo`, a primary checkout. Reads only. | `packages/agent-factory/src/workspace/config-form.ts:260-267` |
| [`saveForm`](#interface-saveForm) | function | ×1 | ×1 | Commits `changes` to the file `text`, the one the form showed, and registers the repository. | `packages/agent-factory/src/workspace/config-form.ts:293-302` |
| [`changedText`](#interface-changedText) | function | ×0 | ×0 | `text` with `changes` made to it, everything else kept. Throws `invalid` naming the field whose YAML does not parse or… | `packages/agent-factory/src/workspace/config-form.ts:93-137` |

<a id="interface-committedText"></a>

**`committedText`** · `packages/agent-factory/src/workspace/config-form.ts:254-257` · function · ×1 files · ×1 uses

```ts
export async function committedText(repo: string): Promise<string | null>
```

The `factory.yaml` committed on `repo`'s default branch, null without one: a save with another branch checked out writes only there.

<a id="interface-readForm"></a>

**`readForm`** · `packages/agent-factory/src/workspace/config-form.ts:260-267` · function · ×1 files · ×1 uses

```ts
export async function readForm(repo: string): Promise<ConfigForm>
```

The form of `repo`, a primary checkout. Reads only.

<a id="interface-saveForm"></a>

**`saveForm`** · `packages/agent-factory/src/workspace/config-form.ts:293-302` · function · ×1 files · ×1 uses

```ts
export async function saveForm(repo: string, text: string, changes: readonly FormChange[]): Promise<{ repo: string; branch: string; commit: string }>
```

Commits `changes` to the file `text`, the one the form showed, and registers the repository.

<a id="interface-changedText"></a>

**`changedText`** · `packages/agent-factory/src/workspace/config-form.ts:93-137` · function · ×0 files · ×0 uses

```ts
export function changedText(text: string, changes: readonly FormChange[]): string
```

`text` with `changes` made to it, everything else kept. Throws `invalid` naming the field whose YAML does not parse or whose alias lost its anchor.
