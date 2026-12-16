# `src/frontend/lib/retryImport.ts`

Lazy chunk loading that survives a rebuild: while the dev server recompiles (or a deploy swaps chunks) a chunk request…

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/editor/NeovimEditor.tsx`](../features/editor/NeovimEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`retryImport`](#interface-retryImport) | function | ×1 | ×1 | `load()`, called again with backoff when it rejects, up to `ATTEMPTS` times. Rejects with the last error. | `src/frontend/lib/retryImport.ts:8-17` |

<a id="interface-retryImport"></a>

**`retryImport`** · `src/frontend/lib/retryImport.ts:8-17` · function · ×1 files · ×1 uses

```ts
export async function retryImport<T>(load: () => Promise<T>): Promise<T>
```

`load()`, called again with backoff when it rejects, up to `ATTEMPTS` times. Rejects with the last error.
