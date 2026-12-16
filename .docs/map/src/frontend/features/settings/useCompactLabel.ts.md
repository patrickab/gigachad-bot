# `src/frontend/features/settings/useCompactLabel.ts`

?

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
