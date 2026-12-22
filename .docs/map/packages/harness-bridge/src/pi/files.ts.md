# `packages/harness-bridge/src/pi/files.ts`

File handling shared by the Pi engine's state files (in `stateDir`) and its readers of JSONL files.

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imported by

- [`packages/harness-bridge/src/pi/catalogue.ts`](catalogue.ts.md)
- [`packages/harness-bridge/src/pi/marks.ts`](marks.ts.md)
- [`packages/harness-bridge/src/pi/service/eventLog.ts`](service/eventLog.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](service/lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](service/search.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](service/toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/writerLock.ts`](service/writerLock.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`writeFileByRename`](#interface-writeFileByRename) | function | ×5 | ×5 |  | `packages/harness-bridge/src/pi/files.ts:15-25` |
| [`readFileUnlessMissing`](#interface-readFileUnlessMissing) | function | ×4 | ×4 | The file's text; `undefined` when it does not exist. | `packages/harness-bridge/src/pi/files.ts:36-43` |
| [`NEWLINE`](#interface-NEWLINE) | constant | ×3 | ×6 | The byte ending each line of a JSONL file. | `packages/harness-bridge/src/pi/files.ts:13` |
| [`readFileUnlessMissingSync`](#interface-readFileUnlessMissingSync) | function | ×3 | ×4 | As `readFileUnlessMissing`, synchronously. | `packages/harness-bridge/src/pi/files.ts:46-53` |
| [`writeFileByRenameSync`](#interface-writeFileByRenameSync) | function | ×2 | ×2 | As `writeFileByRename`, synchronously: the content is on disk when it returns. | `packages/harness-bridge/src/pi/files.ts:28-33` |

<a id="interface-writeFileByRename"></a>

**`writeFileByRename`** · `packages/harness-bridge/src/pi/files.ts:15-25` · function · ×5 files · ×5 uses

```ts
export async function writeFileByRename(file: string, content: string): Promise<void>
```

<a id="interface-readFileUnlessMissing"></a>

**`readFileUnlessMissing`** · `packages/harness-bridge/src/pi/files.ts:36-43` · function · ×4 files · ×4 uses

```ts
export async function readFileUnlessMissing(file: string): Promise<string | undefined>
```

The file's text; `undefined` when it does not exist.

<a id="interface-NEWLINE"></a>

**`NEWLINE`** · `packages/harness-bridge/src/pi/files.ts:13` · constant · ×3 files · ×6 uses

```ts
export const NEWLINE
```

The byte ending each line of a JSONL file.

<a id="interface-readFileUnlessMissingSync"></a>

**`readFileUnlessMissingSync`** · `packages/harness-bridge/src/pi/files.ts:46-53` · function · ×3 files · ×4 uses

```ts
export function readFileUnlessMissingSync(file: string): string | undefined
```

As `readFileUnlessMissing`, synchronously.

<a id="interface-writeFileByRenameSync"></a>

**`writeFileByRenameSync`** · `packages/harness-bridge/src/pi/files.ts:28-33` · function · ×2 files · ×2 uses

```ts
export function writeFileByRenameSync(file: string, content: string): void
```

As `writeFileByRename`, synchronously: the content is on disk when it returns.
