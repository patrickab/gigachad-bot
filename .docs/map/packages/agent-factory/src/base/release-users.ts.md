# `packages/agent-factory/src/base/release-users.ts`

Tracks which running processes use which published release of the factory, so none in use is deleted

Publishing a new release removes old ones. A Pi session does not show in its command line which release it loaded, so it leaves a mark file here, and the publishing step keeps each release a living process has marked.

Consumes:
- Process start times from `/proc`

Provides:
- A mark that this process uses the release its code was loaded from
- The set of releases living processes have marked, after removing the marks of dead ones; a runner leaves no mark, the publishing step finds it by its command line

Invariants:
- Only a promotion, under its publish lock, removes marks
- A mark holds the pid with its start time, so a reused pid does not revive a dead process's mark

State:
- `<releases>/users/<commit>/<pid>`, one file per process

Facts:
- The code path is resolved before the first await: the `current` link may point to another release a moment later
- Code outside the releases folder, such as a development checkout, marks nothing
- Marking throws when the own start time cannot be read

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)

## Imported by

- [`packages/agent-factory/src/base/release-call.ts`](release-call.ts.md)
- [`packages/agent-factory/src/pi/index.ts`](../pi/index.ts.md)
- [`packages/agent-factory/src/release.ts`](../release.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RELEASE_NAME`](#interface-RELEASE_NAME) | constant | ×2 | ×2 | The folder name of a release: its full commit. | `packages/agent-factory/src/base/release-users.ts:16` |
| [`markReleaseUse`](#interface-markReleaseUse) | function | ×1 | ×1 | Marks the release holding `codeDir` as used by this process; code outside the releases marks nothing. | `packages/agent-factory/src/base/release-users.ts:23-30` |
| [`removeReleaseMarks`](#interface-removeReleaseMarks) | function | ×1 | ×1 | Removes the marks folder of a release that is being deleted. | `packages/agent-factory/src/base/release-users.ts:55-57` |
| [`sweepReleaseUsers`](#interface-sweepReleaseUsers) | function | ×1 | ×1 | The releases a living process marked, after deleting every mark of a dead one. | `packages/agent-factory/src/base/release-users.ts:46-52` |

<a id="interface-RELEASE_NAME"></a>

**`RELEASE_NAME`** · `packages/agent-factory/src/base/release-users.ts:16` · constant · ×2 files · ×2 uses

```ts
export const RELEASE_NAME
```

The folder name of a release: its full commit.

<a id="interface-markReleaseUse"></a>

**`markReleaseUse`** · `packages/agent-factory/src/base/release-users.ts:23-30` · function · ×1 files · ×1 uses

```ts
export async function markReleaseUse(codeDir: string): Promise<void>
```

Marks the release holding `codeDir` as used by this process; code outside the releases marks nothing.

<a id="interface-removeReleaseMarks"></a>

**`removeReleaseMarks`** · `packages/agent-factory/src/base/release-users.ts:55-57` · function · ×1 files · ×1 uses

```ts
export async function removeReleaseMarks(release: string): Promise<void>
```

Removes the marks folder of a release that is being deleted.

<a id="interface-sweepReleaseUsers"></a>

**`sweepReleaseUsers`** · `packages/agent-factory/src/base/release-users.ts:46-52` · function · ×1 files · ×1 uses

```ts
export async function sweepReleaseUsers(): Promise<Set<string>>
```

The releases a living process marked, after deleting every mark of a dead one.
