# `src/frontend/components/ui/PageChrome.tsx`

The centered loading spinner of the memory and scheduled-task windows.

Provides:
- A spinner with an accessible label

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/features/memory/MemoryWindow.tsx`](../../features/memory/MemoryWindow.tsx.md)
- [`src/frontend/features/schedules/ScheduleWindow.tsx`](../../features/schedules/ScheduleWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Spinner`](#interface-Spinner) | function | ×2 | ×3 | Centered loading indicator of a window's content. | `src/frontend/components/ui/PageChrome.tsx:7-13` |

<a id="interface-Spinner"></a>

**`Spinner`** · `src/frontend/components/ui/PageChrome.tsx:7-13` · function · ×2 files · ×3 uses

```tsx
export function Spinner({ label }: { label: string })
```

Centered loading indicator of a window's content.
