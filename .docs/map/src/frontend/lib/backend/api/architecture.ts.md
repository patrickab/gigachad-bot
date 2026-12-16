# `src/frontend/lib/backend/api/architecture.ts`

Architecture model routes under /architecture.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/architecture.ts`](../../domain/architecture.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`writeArchitectureSource`](#interface-writeArchitectureSource) | function | ×3 | ×3 | Replaces `path` with `content`; rejected unless the model then parses without errors. | `src/frontend/lib/backend/api/architecture.ts:23-25` |
| [`applyArchitectureOperations`](#interface-applyArchitectureOperations) | function | ×2 | ×3 | `file` is the editing window's source, where top-level elements drawn there are written; null for ops that name their… | `src/frontend/lib/backend/api/architecture.ts:18-20` |
| [`createArchitectureSource`](#interface-createArchitectureSource) | function | ×1 | ×1 | Adds a source file exactly as named, empty: for writing `.c4` by hand. | `src/frontend/lib/backend/api/architecture.ts:28-30` |
| [`deleteArchitectureSources`](#interface-deleteArchitectureSources) | function | ×1 | ×1 | Deletes the files together, rejected while the remaining files still use what they declare. | `src/frontend/lib/backend/api/architecture.ts:33-35` |
| [`readArchitecture`](#interface-readArchitecture) | function | ×1 | ×1 | The whole model: every view, with saved positions applied; empty for a project without an architecture. | `src/frontend/lib/backend/api/architecture.ts:13-15` |

<a id="interface-writeArchitectureSource"></a>

**`writeArchitectureSource`** · `src/frontend/lib/backend/api/architecture.ts:23-25` · function · ×3 files · ×3 uses

```ts
export function writeArchitectureSource(slug: string, path: string, content: string): Promise<ArchitectureWorkspace>
```

Replaces `path` with `content`; rejected unless the model then parses without errors.

<a id="interface-applyArchitectureOperations"></a>

**`applyArchitectureOperations`** · `src/frontend/lib/backend/api/architecture.ts:18-20` · function · ×2 files · ×3 uses

```ts
export function applyArchitectureOperations(slug: string, ops: ArchitectureOperation[], file: string | null): Promise<ArchitectureWorkspace>
```

`file` is the editing window's source, where top-level elements drawn there are written; null for ops that name their own file, e.g. creating a system.

<a id="interface-createArchitectureSource"></a>

**`createArchitectureSource`** · `src/frontend/lib/backend/api/architecture.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function createArchitectureSource(slug: string, path: string): Promise<ArchitectureWorkspace>
```

Adds a source file exactly as named, empty: for writing `.c4` by hand.

<a id="interface-deleteArchitectureSources"></a>

**`deleteArchitectureSources`** · `src/frontend/lib/backend/api/architecture.ts:33-35` · function · ×1 files · ×1 uses

```ts
export function deleteArchitectureSources(slug: string, paths: string[]): Promise<ArchitectureWorkspace>
```

Deletes the files together, rejected while the remaining files still use what they declare.

<a id="interface-readArchitecture"></a>

**`readArchitecture`** · `src/frontend/lib/backend/api/architecture.ts:13-15` · function · ×1 files · ×1 uses

```ts
export function readArchitecture(slug: string): Promise<ArchitectureWorkspace>
```

The whole model: every view, with saved positions applied; empty for a project without an architecture.
