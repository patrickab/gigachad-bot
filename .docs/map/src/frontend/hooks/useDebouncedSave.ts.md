# `src/frontend/hooks/useDebouncedSave.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/notebook/useNotebookFile.ts`](../features/notebook/useNotebookFile.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDebouncedCall`](#interface-useDebouncedCall) | function | ×1 | ×1 | Run the latest scheduled action once `delayMs` passed without another `schedule`, for sources that change outside React… | `src/frontend/hooks/useDebouncedSave.ts:12-37` |
| [`useDebouncedSave`](#interface-useDebouncedSave) | function | ×1 | ×1 | Autosave `value` once it has been quiet for `delayMs`, and once more on unmount. | `src/frontend/hooks/useDebouncedSave.ts:45-62` |

<a id="interface-useDebouncedCall"></a>

**`useDebouncedCall`** · `src/frontend/hooks/useDebouncedSave.ts:12-37` · function · ×1 files · ×1 uses

```ts
export function useDebouncedCall(delayMs: number, maxWaitMs?: number): { schedule: (action: () => void) => void; flush: () => void; cancel: () => void }
```

Run the latest scheduled action once `delayMs` passed without another `schedule`, for sources that change outside React state.

- With `maxWaitMs`, a source that never goes quiet still runs once that long after its first unrun `schedule`
- `flush()` runs a pending action now, `cancel()` drops it, both do nothing when none is pending
- Nothing is dropped on unmount, the owner cancels or flushes in its own cleanup (a cleanup here would run first and drop what the owner flushes)

<a id="interface-useDebouncedSave"></a>

**`useDebouncedSave`** · `src/frontend/hooks/useDebouncedSave.ts:45-62` · function · ×1 files · ×1 uses

```ts
export function useDebouncedSave<T>(value: T | null, save: (value: T, force: boolean) => void, delayMs: number): (force?: boolean) => void
```

Autosave `value` once it has been quiet for `delayMs`, and once more on unmount.

- `save(value, force)` runs with `force` false for the autosave and the unmount flush; the debounce cleanup alone would drop the last edits
- Returns `flush(force)` for explicit saves such as a shortcut
