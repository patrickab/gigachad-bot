# `src/frontend/lib/retryImport.ts`

Retries loading a lazy code chunk, so a rebuild or deploy does not break a page that is open.

While the dev server recompiles or a deploy swaps files, a chunk request can fail once and succeed moments later.

Consumes:
- Turbopack's behaviour of forgetting a failed chunk, so calling the import again fetches it anew

Provides:
- The loaded module, or the last error after five attempts with doubling pauses from 300 ms

Facts:
- The load must be passed as a function that starts the import, not as an import already running

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/features/editor/ShellTerminal.tsx`](../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/editor/neovimDisplay.ts`](../features/editor/neovimDisplay.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`retryImport`](#interface-retryImport) | function | ×2 | ×2 | Calls `load` with backoff up to `ATTEMPTS` times, then rejects with the last error. | `src/frontend/lib/retryImport.ts:7-17` |

<a id="interface-retryImport"></a>

**`retryImport`** · `src/frontend/lib/retryImport.ts:7-17` · function · ×2 files · ×2 uses

```ts
export async function retryImport<T>(load: () => Promise<T>): Promise<T>
```

Calls `load` with backoff up to `ATTEMPTS` times, then rejects with the last error.
