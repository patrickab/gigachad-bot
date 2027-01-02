# `src/frontend/features/factory/NewTaskDialog.tsx`

Dialog that starts a single factory task from a title, a request, images and an optional model

The way a user gives the factory work from the board, outside any wave. After Start the dialog closes and the start appears on the board as a launching card, which also shows a refusal.

Consumes:
- The repository's resolved settings and the user's factory models list
- The factory's own check of commit titles, from the published answers module
- The shared launch list, which carries the start after the dialog is gone
- The desktop's text draft store for title and request, per repository

Provides:
- Typed title and request are kept across closing the dialog until the factory accepted the task; attached images are kept until Start
- Only a chosen big model that differs from the repository's settings is sent as an override
- A refused title is explained under the field: the required form, or for a title of that form its faults such as length or a factory ID

Invariants:
- Start stays off until the settings are loaded, while the factory models list is empty, while the trimmed title has a commit title fault, and while the request is blank

State:
- Title and request in browser storage per repository; images in memory, lost on a reload
- The chosen big model resets on every opening

Facts:
- A refused start leaves title and request in the dialog, but not the images
- On acceptance, also of a retry, each draft is dropped only if it still holds what was sent
- With images the dialog stays open until they are stored on the host; a failed store shows here, a refused start shows only on the board
- A lone task always runs in the fast lane, so the dialog offers no review or merge choice

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Field.tsx`](../../components/ui/Field.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/StyledSelect.tsx`](../../components/ui/StyledSelect.tsx.md)
- [`src/frontend/components/ui/controlClasses.ts`](../../components/ui/controlClasses.ts.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/requestImages.tsx`](requestImages.tsx.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](useFactoryTasks.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useLoadWhile.ts`](../../hooks/useLoadWhile.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/draftStore.ts`](../../lib/draftStore.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](FactoryBoard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NewTaskDialog`](#interface-NewTaskDialog) | function | ×1 | ×1 | Starts a task in the repo at path `repo`. Start closes the dialog at once; the board shows the start on its way or… | `src/frontend/features/factory/NewTaskDialog.tsx:26-131` |

<a id="interface-NewTaskDialog"></a>

**`NewTaskDialog`** · `src/frontend/features/factory/NewTaskDialog.tsx:26-131` · function · ×1 files · ×1 uses

```tsx
export function NewTaskDialog({ repo, open, onClose }: {
  repo: string
  open: boolean
  onClose: () => void
})
```

Starts a task in the repo at path `repo`. Start closes the dialog at once; the board shows the start on its way or refused.
