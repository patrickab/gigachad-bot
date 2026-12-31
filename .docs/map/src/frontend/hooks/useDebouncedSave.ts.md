# `src/frontend/hooks/useDebouncedSave.ts`

React hooks that delay an action until input goes quiet, and autosave a value on that basis

One hook debounces any action for sources that change outside React state. The other builds on it to autosave a React value after a pause and once more when the component unmounts.

Provides:
- The debounced call can be flushed or cancelled by its owner and tells whether an action is waiting; an optional maximum wait makes a never-quiet source still run
- Autosave writes the last value on unmount, so edits inside the debounce window are not lost

Invariants:
- The plain debounced call must not clean up on unmount: its cleanup would run before the owner's and drop what the owner wants to flush

Facts:
- The unmount save runs for any non-null value, even one already saved, so the save function has to tolerate unchanged values
- The save function gets a force flag that is false for autosaves and the unmount save
- An explicit autosave flush does not cancel the pending timer, so the same value can be saved again

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/notebook/useNotebookFile.ts`](../features/notebook/useNotebookFile.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDebouncedCall`](#interface-useDebouncedCall) | function | ×1 | ×1 | Run the latest scheduled action once `delayMs` passed without another `schedule`, at the latest `maxWaitMs` after the… | `src/frontend/hooks/useDebouncedSave.ts:12-40` |
| [`useDebouncedSave`](#interface-useDebouncedSave) | function | ×1 | ×1 | Autosave `value` once it has been quiet for `delayMs`, and once more on unmount, null saves nothing. The returned… | `src/frontend/hooks/useDebouncedSave.ts:46-63` |

<a id="interface-useDebouncedCall"></a>

**`useDebouncedCall`** · `src/frontend/hooks/useDebouncedSave.ts:12-40` · function · ×1 files · ×1 uses

```ts
export function useDebouncedCall(delayMs: number, maxWaitMs?: number): { schedule: (action: () => void) => void; flush: () => void; cancel: () => void; isPending: () => boolean }
```

Run the latest scheduled action once `delayMs` passed without another `schedule`, at the latest `maxWaitMs` after the first one waiting.

- `flush()` runs a pending action now, `cancel()` drops it, `isPending()` tells whether one waits
- A pending action still runs after unmount, unless the owner cancels or flushes it in its own cleanup

<a id="interface-useDebouncedSave"></a>

**`useDebouncedSave`** · `src/frontend/hooks/useDebouncedSave.ts:46-63` · function · ×1 files · ×1 uses

```ts
export function useDebouncedSave<T>(value: T | null, save: (value: T, force: boolean) => void, delayMs: number): (force?: boolean) => void
```

Autosave `value` once it has been quiet for `delayMs`, and once more on unmount, null saves nothing.
The returned `flush(force)` saves at once and hands `force` to `save`, which gets false from every autosave.
