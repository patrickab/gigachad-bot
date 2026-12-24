# `packages/memory-store/ts/repo_map/checks/records.ts`

What the map's store remembers about checks of its pages: the memory-store Log `checks.jsonl`, one item per checking…

## Directory

- [`packages/memory-store/ts/repo_map/checks/`](../checks.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/checks/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](check-pass.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isChecked`](#interface-isChecked) | function | ×1 | ×1 | Whether a settled check covers `page` with the text and source it has now. | `packages/memory-store/ts/repo_map/checks/records.ts:125-132` |
| [`readCheckLog`](#interface-readCheckLog) | function | ×1 | ×3 | The open and the settled checks, each in the order they were started. | `packages/memory-store/ts/repo_map/checks/records.ts:88-96` |
| [`readPageStates`](#interface-readPageStates) | function | ×1 | ×2 | Every stored page of `kind` whose file or directory is in the map of the working tree now, by path. | `packages/memory-store/ts/repo_map/checks/records.ts:46-59` |
| [`recordStartedCheck`](#interface-recordStartedCheck) | function | ×1 | ×1 | Remember a scout as open; throws when the log already holds a check of it. | `packages/memory-store/ts/repo_map/checks/records.ts:99-108` |
| [`settleCheck`](#interface-settleCheck) | function | ×1 | ×1 | Close the started check of the scout; throws when it has no open one. | `packages/memory-store/ts/repo_map/checks/records.ts:111-120` |

<a id="interface-isChecked"></a>

**`isChecked`** · `packages/memory-store/ts/repo_map/checks/records.ts:125-132` · function · ×1 files · ×1 uses

```ts
export function isChecked(page: PageState, settled: readonly SettledCheck[]): boolean
```

Whether a settled check covers `page` with the text and source it has now.

<a id="interface-readCheckLog"></a>

**`readCheckLog`** · `packages/memory-store/ts/repo_map/checks/records.ts:88-96` · function · ×1 files · ×3 uses

```ts
export async function readCheckLog(store: ResolvedStore): Promise<{ open: StartedCheck[]; settled: SettledCheck[] }>
```

The open and the settled checks, each in the order they were started.

<a id="interface-readPageStates"></a>

**`readPageStates`** · `packages/memory-store/ts/repo_map/checks/records.ts:46-59` · function · ×1 files · ×2 uses

```ts
export async function readPageStates(repositoryDir: string, kind: PageKind): Promise<Map<string, PageState>>
```

Every stored page of `kind` whose file or directory is in the map of the working tree now, by path.

<a id="interface-recordStartedCheck"></a>

**`recordStartedCheck`** · `packages/memory-store/ts/repo_map/checks/records.ts:99-108` · function · ×1 files · ×1 uses

```ts
export async function recordStartedCheck(store: ResolvedStore, { scoutId, pages, exploration }: StartedCheck): Promise<void>
```

Remember a scout as open; throws when the log already holds a check of it.

<a id="interface-settleCheck"></a>

**`settleCheck`** · `packages/memory-store/ts/repo_map/checks/records.ts:111-120` · function · ×1 files · ×1 uses

```ts
export async function settleCheck(store: ResolvedStore, { scoutId, checked, corrections, wrongDocumentation }: SettledCheck): Promise<void>
```

Close the started check of the scout; throws when it has no open one.
