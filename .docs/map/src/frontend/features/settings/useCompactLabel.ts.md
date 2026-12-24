# `src/frontend/features/settings/useCompactLabel.ts`

Decides whether the model picker's name must collapse because it would cover the chat column.

Consumes:
- The chat column's element and an enclosing `main` element; without either the label never collapses

Provides:
- A collapse decision that follows every resize of the picker, its text, the chat column and the main area

Invariants:
- The check uses the width the label would have when expanded, not its current one: otherwise the collapse animation would flip the decision

Facts:
- The model picker uses this decision only outside a bar that provides its fit; the workspace surface always provides one
- `loading` re-runs the setup because the measured elements do not exist while the model catalog loads

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imported by

- [`src/frontend/features/settings/ModelDropdown.tsx`](ModelDropdown.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCompactLabel`](#interface-useCompactLabel) | function | ×1 | ×1 | Whether the expanded trigger label would cover `chatColumn`, measured on every resize of the trigger, label, column and… | `src/frontend/features/settings/useCompactLabel.ts:6-30` |

<a id="interface-useCompactLabel"></a>

**`useCompactLabel`** · `src/frontend/features/settings/useCompactLabel.ts:6-30` · function · ×1 files · ×1 uses

```ts
export function useCompactLabel(chatColumn: HTMLElement | null | undefined, loading: boolean)
```

Whether the expanded trigger label would cover `chatColumn`, measured on every resize of the trigger, label, column and main area.
