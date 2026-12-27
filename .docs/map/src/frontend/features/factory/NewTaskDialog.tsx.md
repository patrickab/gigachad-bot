# `src/frontend/features/factory/NewTaskDialog.tsx`

Dialog that starts a single factory task from a title, a request, images and an optional model choice

The way a user gives the factory work from the board, outside any wave. After Start the dialog closes and the start appears on the board as a launching card, which also shows a refusal.

Consumes:
- The repository's resolved settings and the user's factory models list
- The factory's own pattern for task titles, from the copied answers module
- The shared launch list, which carries the start after the dialog is gone

Provides:
- Only choices that differ from the repository's settings are sent as overrides
- A typed title of the wrong form is explained under the field

Invariants:
- Start stays off until the settings are loaded, while the factory models list is empty, and until the trimmed title is a conventional commit subject, because the factory refuses such a start
- Start stays off while the request is blank

State:
- The form is emptied on every opening, so a start the factory refuses loses the typed request from the form

Facts:
- With images the dialog stays open until they are stored on the host; a failed store shows here, a refused start shows only on the board
- A lone task runs without a reviewer and merges on its gates, so the dialog offers no review or merge choice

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
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](FactoryBoard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NewTaskDialog`](#interface-NewTaskDialog) | function | ×1 | ×1 | Modal that starts a factory task in the repo at path `repo` from a title and a request, in its own worktree. | `src/frontend/features/factory/NewTaskDialog.tsx:51-156` |
| [`changedOverrides`](#interface-changedOverrides) | function | ×0 | ×0 | The overrides of a new task: only the choices that differ from the repo's `settings`. | `src/frontend/features/factory/NewTaskDialog.tsx:35-40` |

<a id="interface-NewTaskDialog"></a>

**`NewTaskDialog`** · `src/frontend/features/factory/NewTaskDialog.tsx:51-156` · function · ×1 files · ×1 uses

```tsx
export function NewTaskDialog({ repo, open, onClose }: {
  repo: string
  open: boolean
  onClose: () => void
})
```

Modal that starts a factory task in the repo at path `repo` from a title and a request, in its own worktree.

- Images (picked or pasted into the request) are stored on the host when Start is pressed, their paths join the request
- Start closes the dialog at once: the start runs on as a launch on the board (`launchTask`), which shows a refusal
- Everything starts at the repo's settings. Only a choice that differs from them is sent as an override ("Repo
  default" names the setting)
- The big model select offers the factory models list; while it is empty the core refuses a start, so Start is off

<a id="interface-changedOverrides"></a>

**`changedOverrides`** · `src/frontend/features/factory/NewTaskDialog.tsx:35-40` · function · ×0 files · ×0 uses

```tsx
export function changedOverrides(settings: FactoryResolvedSettings, choices: TaskChoices): FactoryTaskOverrides
```

The overrides of a new task: only the choices that differ from the repo's `settings`.
