# `genai-host/src/json.ts`

Shared helpers of genai-host for checking JSON values, naming caught errors and safely keeping small state files.

genai-host keeps several small records on disk, such as tool grants and thread versions. This file gives them one safe way to be read and written, so a crash or a parallel write leaves no half-written file.

Provides:
- Whole-file writes of text through a temporary file and rename: a reader sees the old or the new content, never a part
- State records loaded on first use, written after each change, readable by their owner only
- Reads that treat only a missing file as absent and throw on every other failure
- The message text of a caught error, whatever was thrown

Invariants:
- Pi's Node process loads this file too, through an extension: nothing here may need Bun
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

- [`genai-host/extensions/user-memory.ts`](../extensions/user-memory.ts.md)
- [`genai-host/src/engine/agents.ts`](engine/agents.ts.md)
- [`genai-host/src/engine/factoryGrants.ts`](engine/factoryGrants.ts.md)
- [`genai-host/src/engine/index.ts`](engine/index.ts.md)
- [`genai-host/src/engine/ownThreads.ts`](engine/ownThreads.ts.md)
- [`genai-host/src/engine/piService.ts`](engine/piService.ts.md)
- [`genai-host/src/engine/roleDefinition.ts`](engine/roleDefinition.ts.md)
- [`genai-host/src/engine/threadSetup.ts`](engine/threadSetup.ts.md)
- [`genai-host/src/engine/threadsStore.ts`](engine/threadsStore.ts.md)
- [`genai-host/src/explorations.ts`](explorations.ts.md)
- [`genai-host/src/factoryCli.ts`](factoryCli.ts.md)
- [`genai-host/src/gateway/cheapModel.ts`](gateway/cheapModel.ts.md)
- [`genai-host/src/gateway/index.ts`](gateway/index.ts.md)
- [`genai-host/src/gateway/previewModel.ts`](gateway/previewModel.ts.md)
- [`genai-host/src/library.ts`](library.ts.md)
- [`genai-host/src/logins.ts`](logins.ts.md)
- [`genai-host/src/memory/routes.ts`](memory/routes.ts.md)
- [`genai-host/src/server.ts`](server.ts.md)
- [`genai-host/src/tools/backend.ts`](tools/backend.ts.md)
- [`genai-host/src/tools/browser.ts`](tools/browser.ts.md)
- [`genai-host/src/tools/browserSessions.ts`](tools/browserSessions.ts.md)
- [`genai-host/src/tools/browserStream.ts`](tools/browserStream.ts.md)
- [`genai-host/src/tools/edits.ts`](tools/edits.ts.md)
- [`genai-host/src/tools/findings.ts`](tools/findings.ts.md)
- [`genai-host/src/tools/host.ts`](tools/host.ts.md)
- [`genai-host/src/tools/intercom.ts`](tools/intercom.ts.md)
- [`genai-host/src/tools/passkeyAuthenticator.ts`](tools/passkeyAuthenticator.ts.md)
- [`genai-host/src/tools/passkeys.ts`](tools/passkeys.ts.md)
- [`genai-host/src/tools/plot.ts`](tools/plot.ts.md)
- [`genai-host/src/tools/plugins.ts`](tools/plugins.ts.md)
- [`genai-host/src/tools/process.ts`](tools/process.ts.md)
- [`genai-host/src/tools/runners.ts`](tools/runners.ts.md)
- [`genai-host/src/tools/secrets.ts`](tools/secrets.ts.md)
- [`genai-host/src/tools/sessionLog.ts`](tools/sessionLog.ts.md)
- [`genai-host/src/tools/web.ts`](tools/web.ts.md)
- [`genai-host/src/tools/widget.ts`](tools/widget.ts.md)
- [`genai-host/src/tools/zettelkasten.ts`](tools/zettelkasten.ts.md)
- [`genai-host/src/zettelkasten/routes.ts`](zettelkasten/routes.ts.md)
- [`genai-host/src/zettelkasten/sortNote.ts`](zettelkasten/sortNote.ts.md)
- [`genai-host/src/zettelkasten/store.ts`](zettelkasten/store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isRecord`](#interface-isRecord) | function | ×18 | ×39 | False for null and arrays. | `genai-host/src/json.ts:11-13` |
| [`errorMessage`](#interface-errorMessage) | function | ×17 | ×33 |  | `genai-host/src/json.ts:20-22` |
| [`asRecord`](#interface-asRecord) | function | ×8 | ×15 | `value` when `isRecord` holds for it, else an empty object. | `genai-host/src/json.ts:16-18` |
| [`readIfPresent`](#interface-readIfPresent) | function | ×7 | ×18 |  | `genai-host/src/json.ts:24-31` |
| [`jsonFileRecord`](#interface-jsonFileRecord) | function | ×6 | ×6 | A value kept in the JSON file `path`, readable by its owner only; in memory without `path`. | `genai-host/src/json.ts:56-72` |
| [`writeAtomically`](#interface-writeAtomically) | function | ×4 | ×7 |  | `genai-host/src/json.ts:33-39` |
| [`JsonFileFormat`](#interface-JsonFileFormat) | type | ×3 | ×3 |  | `genai-host/src/json.ts:41-46` |
| [`JsonFileRecord`](#interface-JsonFileRecord) | type | ×2 | ×2 |  | `genai-host/src/json.ts:48-53` |

<a id="interface-isRecord"></a>

**`isRecord`** · `genai-host/src/json.ts:11-13` · function · ×18 files · ×39 uses

```ts
export function isRecord(value: unknown): value is Record<string, unknown>
```

False for null and arrays.

<a id="interface-errorMessage"></a>

**`errorMessage`** · `genai-host/src/json.ts:20-22` · function · ×17 files · ×33 uses

```ts
export function errorMessage(error: unknown): string
```

<a id="interface-asRecord"></a>

**`asRecord`** · `genai-host/src/json.ts:16-18` · function · ×8 files · ×15 uses

```ts
export function asRecord(value: unknown): Record<string, unknown>
```

`value` when `isRecord` holds for it, else an empty object.

<a id="interface-readIfPresent"></a>

**`readIfPresent`** · `genai-host/src/json.ts:24-31` · function · ×7 files · ×18 uses

```ts
export async function readIfPresent(path: string): Promise<string | undefined>
```

<a id="interface-jsonFileRecord"></a>

**`jsonFileRecord`** · `genai-host/src/json.ts:56-72` · function · ×6 files · ×6 uses

```ts
export function jsonFileRecord<T>(path: string | undefined, format: JsonFileFormat<T>): JsonFileRecord<T>
```

A value kept in the JSON file `path`, readable by its owner only; in memory without `path`.

<a id="interface-writeAtomically"></a>

**`writeAtomically`** · `genai-host/src/json.ts:33-39` · function · ×4 files · ×7 uses

```ts
export async function writeAtomically(path: string, content: string, mode?: number): Promise<void>
```

<a id="interface-JsonFileFormat"></a>

**`JsonFileFormat`** · `genai-host/src/json.ts:41-46` · type · ×3 files · ×3 uses

```ts
export type JsonFileFormat<T>
```

<a id="interface-JsonFileRecord"></a>

**`JsonFileRecord`** · `genai-host/src/json.ts:48-53` · type · ×2 files · ×2 uses

```ts
export type JsonFileRecord<T>
```
