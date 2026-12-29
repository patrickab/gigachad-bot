# `packages/agent-factory/src/workspace/config-form.ts`

The setup form of a repository's `factory.yaml`: what it shows and how saving commits it to the default branch.

The factory reads the file as committed on the default branch, so saving changes only the given values in the text (comments, order and other keys stay) and commits that file alone, without pushing. A repository without the file is shown a draft from a template and what the checkout reveals about its package manager and checks.

Consumes:
- The known keys and repository-scoped settings, which make up the form's fields
- The factory's own parser of the file, which refuses a save it would not read
- The merge lock under which landings move branches

Provides:
- Reading changes nothing in the repository
- A save refuses when the file changed since the form was opened, or when the default branch is checked out in another worktree, exists only on the remote or has no commit
- A branch moved during a save is retried a limited number of times, then refused
- Staged and unstaged work of other files stays as it is; a save registers the repository with the factory
- A YAML error or an alias without its anchor names the form field where it can

Invariants:
- The commit is built beside the index and the branch moves only from the commit that was read
- A changed text is validated before anything is written

Facts:
- With the default branch in the primary checkout the form shows and commits the working copy, uncommitted edits of the file included
- The index and working file are brought in line even when there is nothing to commit, because an earlier save may have failed there and the stale index would revert the file
- A failure after the branch moved is reported as an error although the commit stays
- The yaml parser gives a comment above the next key to the preceding block; the file re-attaches such comments, else editing that block would indent or drop them
- A drafted file turns `push` off while the default branch holds unpushed commits, and drops an empty `merge_gates` list, since a merge would then run no checks
- Section texts are cut from the file's own text, because printed alone an alias of an anchor elsewhere would not resolve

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
