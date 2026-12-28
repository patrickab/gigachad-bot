# `src/frontend/features/editor/architecture/useRemoveFromViewOffer.ts`

Removes elements from a saved architecture view, then offers to delete them from the model as well.

Taking an element out of a saved view leaves it in the project's architecture. This hook performs the removal, holds the open question and handles its keys.

Consumes:
- The window's function for running architecture operations
- The key scope around the window, which says whose a key press is
- The shared Escape layers

Provides:
- The elements the question is about, and the answer that settles it

Invariants:
- While the question is open, Enter in the window's key scope deletes and Escape keeps, whatever holds focus there
- A change of view drops the open question

State:
- The ids offered for deletion

Facts:
- The removal from the view is sent before the question is answered; only the deletion depends on the answer
- The keys follow the offered ids while the dialog follows the elements still in the model, so Enter stays captured if those elements vanish meanwhile
- Escape goes through the Escape layers, which skip a hidden tab and leave a terminal's keys alone; the Enter listener itself checks neither

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/contexts/KeyScope.tsx`](../../../contexts/KeyScope.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/domain/architecture.ts`](../../../lib/domain/architecture.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](ArchitectureWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useRemoveFromViewOffer`](#interface-useRemoveFromViewOffer) | function | ×1 | ×1 | Removing from a saved view leaves the element in the model; the user is then asked whether to delete it there too.… | `src/frontend/features/editor/architecture/useRemoveFromViewOffer.ts:13-41` |

<a id="interface-useRemoveFromViewOffer"></a>

**`useRemoveFromViewOffer`** · `src/frontend/features/editor/architecture/useRemoveFromViewOffer.ts:13-41` · function · ×1 files · ×1 uses

```ts
export function useRemoveFromViewOffer({ run, view, workspace }: {
  run: (ops: ArchitectureOperation[]) => void
  view: ArchitectureView | null
  workspace: ArchitectureWorkspace | null
})
```

Removing from a saved view leaves the element in the model; the user is then
asked whether to delete it there too. `offered` are the elements in question,
and `answer` settles it (Enter deletes, Escape keeps, whatever holds focus).
