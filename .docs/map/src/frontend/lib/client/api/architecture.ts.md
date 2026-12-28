# `src/frontend/lib/client/api/architecture.ts`

Backend calls that read and edit a project's architecture model (C4 diagrams and their source files).

Consumes:
- Backend routes under `/api/architecture`, which pass the C4 service's model through

Provides:
- Every read and write answers the project's whole workspace, so a caller can replace its state with the answer
- A source save that, given the text it was made from, merges with what the source got since, or rejects with 409

Invariants:
- The domain type `ArchitectureWorkspace` mirrors the C4 service by hand: the schema types the model loosely and the answer is only cast

Facts:
- Operations carry no revision: one that no longer fits the current model is rejected with 400
- A source save without a base overwrites whatever the file held meanwhile
- A source save or deletion is rejected when the remaining model would not parse; connections and view entries that name a removed element are dropped with it instead of causing a rejection

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/architecture.ts`](../../domain/architecture.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`writeArchitectureSource`](#interface-writeArchitectureSource) | function | ×3 | ×3 | Replaces `path` with `content`; rejected unless the model then parses without errors. | `src/frontend/lib/client/api/architecture.ts:32-35` |
| [`applyArchitectureOperations`](#interface-applyArchitectureOperations) | function | ×2 | ×3 | Apply `ops` to the current model; rejects with ApiError 400 and a reason when one no longer fits it. `file` is where… | `src/frontend/lib/client/api/architecture.ts:22-24` |
| [`readArchitecture`](#interface-readArchitecture) | function | ×2 | ×2 | The whole model: every view, with saved positions applied; empty for a project without an architecture. | `src/frontend/lib/client/api/architecture.ts:14-16` |
| [`createArchitectureSource`](#interface-createArchitectureSource) | function | ×1 | ×1 | Adds a source file exactly as named, empty: for writing `.c4` by hand. | `src/frontend/lib/client/api/architecture.ts:38-41` |
| [`deleteArchitectureSources`](#interface-deleteArchitectureSources) | function | ×1 | ×1 | Deletes the files together, rejected while the remaining files still use what they declare. | `src/frontend/lib/client/api/architecture.ts:44-48` |

<a id="interface-writeArchitectureSource"></a>

**`writeArchitectureSource`** · `src/frontend/lib/client/api/architecture.ts:32-35` · function · ×3 files · ×3 uses

```ts
export function writeArchitectureSource(slug: string, path: string, content: string, base?: string): Promise<ArchitectureWorkspace>
```

Replaces `path` with `content`; rejected unless the model then parses without errors.
- With `base`, the text `content` was made from, changes the file got since are merged in; rejects with ApiError 409,
  without writing, when they touch the same lines
- Without `base` the file is overwritten whatever it holds

<a id="interface-applyArchitectureOperations"></a>

**`applyArchitectureOperations`** · `src/frontend/lib/client/api/architecture.ts:22-24` · function · ×2 files · ×3 uses

```ts
export function applyArchitectureOperations(slug: string, ops: ArchitectureOperation[], file: string | null): Promise<ArchitectureWorkspace>
```

Apply `ops` to the current model; rejects with ApiError 400 and a reason when one no longer fits it.
`file` is where new top-level elements are written, null for operations that name their own file.

<a id="interface-readArchitecture"></a>

**`readArchitecture`** · `src/frontend/lib/client/api/architecture.ts:14-16` · function · ×2 files · ×2 uses

```ts
export function readArchitecture(slug: string): Promise<ArchitectureWorkspace>
```

The whole model: every view, with saved positions applied; empty for a project without an architecture.

<a id="interface-createArchitectureSource"></a>

**`createArchitectureSource`** · `src/frontend/lib/client/api/architecture.ts:38-41` · function · ×1 files · ×1 uses

```ts
export function createArchitectureSource(slug: string, path: string): Promise<ArchitectureWorkspace>
```

Adds a source file exactly as named, empty: for writing `.c4` by hand.

<a id="interface-deleteArchitectureSources"></a>

**`deleteArchitectureSources`** · `src/frontend/lib/client/api/architecture.ts:44-48` · function · ×1 files · ×1 uses

```ts
export function deleteArchitectureSources(slug: string, paths: string[]): Promise<ArchitectureWorkspace>
```

Deletes the files together, rejected while the remaining files still use what they declare.
