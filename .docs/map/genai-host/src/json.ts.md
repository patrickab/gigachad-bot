# `genai-host/src/json.ts`

Shared helpers of genai-host for checking JSON values and keeping small state files safely on disk.

genai-host keeps several small records on disk, such as tool grants and thread versions. This file gives them one safe way to be read and written, so a crash or a parallel write leaves no half-written file.

Provides:
- Whole-file writes through a temporary file and rename: a reader sees the old or the new content, never a part
- State records loaded on first use, written after each change, readable by their owner only
- Reads that treat only a missing file as absent and throw on every other failure

Invariants:
- `writeAtomically` writes its temporary file beside the target under a name unique per write, so concurrent writers never share one
- `jsonFileRecord` writes in the order of the changes

Facts:
- A state record is read from disk once per process: a change another process makes to the file is not seen and gets overwritten
- A failed first read is kept too: a malformed state file fails every use until genai-host restarts
- A change stays in memory even when writing it to disk fails
- Plain atomic writes use default file rights unless a mode is given; state records are owner-only by themselves

## Directory

- [`genai-host/src/`](../src.md)

## Imported by

- [`genai-host/src/engine/agents.ts`](engine/agents.ts.md)
- [`genai-host/src/engine/factoryGrants.ts`](engine/factoryGrants.ts.md)
- [`genai-host/src/engine/index.ts`](engine/index.ts.md)
- [`genai-host/src/engine/ownThreads.ts`](engine/ownThreads.ts.md)
- [`genai-host/src/engine/roleDefinition.ts`](engine/roleDefinition.ts.md)
- [`genai-host/src/engine/threadSetup.ts`](engine/threadSetup.ts.md)
- [`genai-host/src/engine/threadsStore.ts`](engine/threadsStore.ts.md)
- [`genai-host/src/factoryCli.ts`](factoryCli.ts.md)
- [`genai-host/src/gateway/cheapModel.ts`](gateway/cheapModel.ts.md)
- [`genai-host/src/gateway/index.ts`](gateway/index.ts.md)
- [`genai-host/src/gateway/previewModel.ts`](gateway/previewModel.ts.md)
- [`genai-host/src/library.ts`](library.ts.md)
- [`genai-host/src/logins.ts`](logins.ts.md)
- [`genai-host/src/memory/routes.ts`](memory/routes.ts.md)
- [`genai-host/src/tools/backend.ts`](tools/backend.ts.md)
- [`genai-host/src/tools/browserStream.ts`](tools/browserStream.ts.md)
- [`genai-host/src/tools/edits.ts`](tools/edits.ts.md)
- [`genai-host/src/tools/findings.ts`](tools/findings.ts.md)
- [`genai-host/src/tools/host.ts`](tools/host.ts.md)
- [`genai-host/src/tools/intercom.ts`](tools/intercom.ts.md)
- [`genai-host/src/tools/plot.ts`](tools/plot.ts.md)
- [`genai-host/src/tools/plugins.ts`](tools/plugins.ts.md)
- [`genai-host/src/tools/process.ts`](tools/process.ts.md)
- [`genai-host/src/tools/runners.ts`](tools/runners.ts.md)
- [`genai-host/src/tools/web.ts`](tools/web.ts.md)
- [`genai-host/src/tools/widget.ts`](tools/widget.ts.md)
- [`genai-host/src/tools/zettelkasten.ts`](tools/zettelkasten.ts.md)
- [`genai-host/src/zettelkasten/routes.ts`](zettelkasten/routes.ts.md)
- [`genai-host/src/zettelkasten/store.ts`](zettelkasten/store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isRecord`](#interface-isRecord) | function | ×16 | ×36 | True for a plain JSON object (not null, not an array). | `genai-host/src/json.ts:23-25` |
| [`asRecord`](#interface-asRecord) | function | ×7 | ×13 | `value` when it is a plain JSON object, else an empty one. | `genai-host/src/json.ts:28-30` |
| [`readIfPresent`](#interface-readIfPresent) | function | ×7 | ×16 | The file's text (or its bytes with `"bytes"`), undefined when it does not exist; any other failure throws. | `genai-host/src/json.ts:33` |
| [`jsonFileRecord`](#interface-jsonFileRecord) | function | ×6 | ×6 | A value kept in the JSON file `path`, read on first use and written after each change; in memory without `path`. | `genai-host/src/json.ts:70-86` |
| [`JsonFileFormat`](#interface-JsonFileFormat) | type | ×3 | ×3 | How a `jsonFileRecord` holds its value in memory and in its file. | `genai-host/src/json.ts:54-60` |
| [`writeAtomically`](#interface-writeAtomically) | function | ×3 | ×8 | Write `content` to `path` whole (directory created, temporary file, then rename), with `mode` when given. | `genai-host/src/json.ts:45-51` |
| [`JsonFileRecord`](#interface-JsonFileRecord) | type | ×2 | ×2 |  | `genai-host/src/json.ts:62-67` |

<a id="interface-isRecord"></a>

**`isRecord`** · `genai-host/src/json.ts:23-25` · function · ×16 files · ×36 uses

```ts
export function isRecord(value: unknown): value is Record<string, unknown>
```

True for a plain JSON object (not null, not an array).

<a id="interface-asRecord"></a>

**`asRecord`** · `genai-host/src/json.ts:28-30` · function · ×7 files · ×13 uses

```ts
export function asRecord(value: unknown): Record<string, unknown>
```

`value` when it is a plain JSON object, else an empty one.

<a id="interface-readIfPresent"></a>

**`readIfPresent`** · `genai-host/src/json.ts:33` · function · ×7 files · ×16 uses

```ts
export async function readIfPresent(path: string): Promise<string | undefined>
```

The file's text (or its bytes with `"bytes"`), undefined when it does not exist; any other failure throws.

<a id="interface-jsonFileRecord"></a>

**`jsonFileRecord`** · `genai-host/src/json.ts:70-86` · function · ×6 files · ×6 uses

```ts
export function jsonFileRecord<T>(path: string | undefined, format: JsonFileFormat<T>): JsonFileRecord<T>
```

A value kept in the JSON file `path`, read on first use and written after each change; in memory without `path`.

<a id="interface-JsonFileFormat"></a>

**`JsonFileFormat`** · `genai-host/src/json.ts:54-60` · type · ×3 files · ×3 uses

```ts
export type JsonFileFormat<T>
```

How a `jsonFileRecord` holds its value in memory and in its file.

<a id="interface-writeAtomically"></a>

**`writeAtomically`** · `genai-host/src/json.ts:45-51` · function · ×3 files · ×8 uses

```ts
export async function writeAtomically(path: string, content: string | Uint8Array, mode?: number): Promise<void>
```

Write `content` to `path` whole (directory created, temporary file, then rename), with `mode` when given.

<a id="interface-JsonFileRecord"></a>

**`JsonFileRecord`** · `genai-host/src/json.ts:62-67` · type · ×2 files · ×2 uses

```ts
export type JsonFileRecord<T>
```
