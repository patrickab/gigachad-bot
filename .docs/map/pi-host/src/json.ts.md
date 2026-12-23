# `pi-host/src/json.ts`

JSON value checks and the file handling of pi-host's small state files, shared by every pi-host module.

## Directory

- [`pi-host/src/`](../src.md)

## Imported by

- [`pi-host/src/engine/factoryGrants.ts`](engine/factoryGrants.ts.md)
- [`pi-host/src/engine/index.ts`](engine/index.ts.md)
- [`pi-host/src/engine/ownThreads.ts`](engine/ownThreads.ts.md)
- [`pi-host/src/engine/roleDefinition.ts`](engine/roleDefinition.ts.md)
- [`pi-host/src/engine/threadSetup.ts`](engine/threadSetup.ts.md)
- [`pi-host/src/engine/threadsStore.ts`](engine/threadsStore.ts.md)
- [`pi-host/src/memory/routes.ts`](memory/routes.ts.md)
- [`pi-host/src/tools/backend.ts`](tools/backend.ts.md)
- [`pi-host/src/tools/browserStream.ts`](tools/browserStream.ts.md)
- [`pi-host/src/tools/host.ts`](tools/host.ts.md)
- [`pi-host/src/tools/plugins.ts`](tools/plugins.ts.md)
- [`pi-host/src/tools/process.ts`](tools/process.ts.md)
- [`pi-host/src/tools/web.ts`](tools/web.ts.md)
- [`pi-host/src/tools/widget.ts`](tools/widget.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isRecord`](#interface-isRecord) | function | ×9 | ×29 | True for a plain JSON object (not null, not an array). | `pi-host/src/json.ts:23-25` |
| [`readIfPresent`](#interface-readIfPresent) | function | ×6 | ×14 | The file's text (or its bytes with `"bytes"`), undefined when it does not exist; any other failure throws. | `pi-host/src/json.ts:33` |
| [`jsonFileRecord`](#interface-jsonFileRecord) | function | ×2 | ×2 | A value kept in the JSON file `path`, read on first use and written after each change; in memory without `path`. | `pi-host/src/json.ts:69-85` |
| [`writeAtomically`](#interface-writeAtomically) | function | ×2 | ×5 | Write `content` to `path` whole (directory created, temporary file, then rename), with `mode` when given. | `pi-host/src/json.ts:45-50` |
| [`JsonFileRecord`](#interface-JsonFileRecord) | type | ×1 | ×1 |  | `pi-host/src/json.ts:61-66` |
| [`asRecord`](#interface-asRecord) | function | ×1 | ×1 | `value` when it is a plain JSON object, else an empty one. | `pi-host/src/json.ts:28-30` |
| [`JsonFileFormat`](#interface-JsonFileFormat) | type | ×0 | ×0 | How a `jsonFileRecord` holds its value in memory and in its file. | `pi-host/src/json.ts:53-59` |

<a id="interface-isRecord"></a>

**`isRecord`** · `pi-host/src/json.ts:23-25` · function · ×9 files · ×29 uses

```ts
export function isRecord(value: unknown): value is Record<string, unknown>
```

True for a plain JSON object (not null, not an array).

<a id="interface-readIfPresent"></a>

**`readIfPresent`** · `pi-host/src/json.ts:33` · function · ×6 files · ×14 uses

```ts
export async function readIfPresent(path: string): Promise<string | undefined>
```

The file's text (or its bytes with `"bytes"`), undefined when it does not exist; any other failure throws.

<a id="interface-jsonFileRecord"></a>

**`jsonFileRecord`** · `pi-host/src/json.ts:69-85` · function · ×2 files · ×2 uses

```ts
export function jsonFileRecord<T>(path: string | undefined, format: JsonFileFormat<T>): JsonFileRecord<T>
```

A value kept in the JSON file `path`, read on first use and written after each change; in memory without `path`.

<a id="interface-writeAtomically"></a>

**`writeAtomically`** · `pi-host/src/json.ts:45-50` · function · ×2 files · ×5 uses

```ts
export async function writeAtomically(path: string, content: string | Uint8Array, mode?: number): Promise<void>
```

Write `content` to `path` whole (directory created, temporary file, then rename), with `mode` when given.

<a id="interface-JsonFileRecord"></a>

**`JsonFileRecord`** · `pi-host/src/json.ts:61-66` · type · ×1 files · ×1 uses

```ts
export type JsonFileRecord<T>
```

<a id="interface-asRecord"></a>

**`asRecord`** · `pi-host/src/json.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function asRecord(value: unknown): Record<string, unknown>
```

`value` when it is a plain JSON object, else an empty one.

<a id="interface-JsonFileFormat"></a>

**`JsonFileFormat`** · `pi-host/src/json.ts:53-59` · type · ×0 files · ×0 uses

```ts
export type JsonFileFormat<T>
```

How a `jsonFileRecord` holds its value in memory and in its file.
