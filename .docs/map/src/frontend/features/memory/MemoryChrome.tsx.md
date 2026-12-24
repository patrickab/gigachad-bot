# `src/frontend/features/memory/MemoryChrome.tsx`

Small shared pieces of the Memory window: its loading indicator and the header that leads back to the topic list.

Provides:
- Consistent loading and back navigation for the Memory window's views

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imported by

- [`src/frontend/features/memory/MemoryWindow.tsx`](MemoryWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PageHeader`](#interface-PageHeader) | function | ×1 | ×1 | Breadcrumb back link: the parent level to return to, then the current one. | `src/frontend/features/memory/MemoryChrome.tsx:15-25` |
| [`Spinner`](#interface-Spinner) | function | ×1 | ×2 | Centered loading indicator of a memory view. | `src/frontend/features/memory/MemoryChrome.tsx:6-12` |

<a id="interface-PageHeader"></a>

**`PageHeader`** · `src/frontend/features/memory/MemoryChrome.tsx:15-25` · function · ×1 files · ×1 uses

```tsx
export function PageHeader({ parent, current, onBack }: { parent: string; current: string; onBack: () => void })
```

Breadcrumb back link: the parent level to return to, then the current one.

<a id="interface-Spinner"></a>

**`Spinner`** · `src/frontend/features/memory/MemoryChrome.tsx:6-12` · function · ×1 files · ×2 uses

```tsx
export function Spinner({ label }: { label: string })
```

Centered loading indicator of a memory view.
