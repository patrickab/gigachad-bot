# `src/frontend/components/ui/PageChrome.tsx`

The parts a window with a list and pages below it shares: the way back and the loading sign (memory, scheduled tasks).

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/features/memory/MemoryWindow.tsx`](../../features/memory/MemoryWindow.tsx.md)
- [`src/frontend/features/schedules/ScheduleWindow.tsx`](../../features/schedules/ScheduleWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PageHeader`](#interface-PageHeader) | function | ×2 | ×2 | Breadcrumb back link: the parent level to return to, then the current one. | `src/frontend/components/ui/PageChrome.tsx:16-26` |
| [`Spinner`](#interface-Spinner) | function | ×2 | ×3 | Centered loading indicator of a window's content. | `src/frontend/components/ui/PageChrome.tsx:7-13` |

<a id="interface-PageHeader"></a>

**`PageHeader`** · `src/frontend/components/ui/PageChrome.tsx:16-26` · function · ×2 files · ×2 uses

```tsx
export function PageHeader({ parent, current, onBack }: { parent: string; current: string; onBack: () => void })
```

Breadcrumb back link: the parent level to return to, then the current one.

<a id="interface-Spinner"></a>

**`Spinner`** · `src/frontend/components/ui/PageChrome.tsx:7-13` · function · ×2 files · ×3 uses

```tsx
export function Spinner({ label }: { label: string })
```

Centered loading indicator of a window's content.
