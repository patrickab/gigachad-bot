# `src/frontend/components/ui/EditorPage.tsx`

Layout of a page for editing one entry in place: title, properties, sections and a notice.

Consumes:
- The library box style

Provides:
- Page, property line and section layouts and field styles; the caller supplies and saves the fields

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/Library.tsx`](Library.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/memory/MemoryLibrary.tsx`](../../features/memory/MemoryLibrary.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../../features/schedules/TaskForm.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EditorPage`](#interface-EditorPage) | function | ×3 | ×6 |  | `src/frontend/components/ui/EditorPage.tsx:12-34` |
| [`EditorProperty`](#interface-EditorProperty) | function | ×3 | ×26 |  | `src/frontend/components/ui/EditorPage.tsx:36-43` |
| [`EditorSection`](#interface-EditorSection) | function | ×2 | ×4 |  | `src/frontend/components/ui/EditorPage.tsx:45-52` |
| [`EDITOR_INPUT_CLASS`](#interface-EDITOR_INPUT_CLASS) | constant | ×1 | ×4 |  | `src/frontend/components/ui/EditorPage.tsx:9` |
| [`EDITOR_TITLE_CLASS`](#interface-EDITOR_TITLE_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/EditorPage.tsx:10` |

<a id="interface-EditorPage"></a>

**`EditorPage`** · `src/frontend/components/ui/EditorPage.tsx:12-34` · function · ×3 files · ×6 uses

```tsx
export function EditorPage({ actions, title, properties, children, notice }: {
  actions?: ReactNode
  /** The title's text or field; absent while the entry loads. */
  title?: ReactNode
  /** `EditorProperty` lines. */
  properties?: ReactNode
  children: ReactNode
  /** Stays in sight at the bottom, e.g. why a change was refused. */
  notice?: ReactNode
})
```

<a id="interface-EditorProperty"></a>

**`EditorProperty`** · `src/frontend/components/ui/EditorPage.tsx:36-43` · function · ×3 files · ×26 uses

```tsx
export function EditorProperty({ label, children }: { label: string; children: ReactNode })
```

<a id="interface-EditorSection"></a>

**`EditorSection`** · `src/frontend/components/ui/EditorPage.tsx:45-52` · function · ×2 files · ×4 uses

```tsx
export function EditorSection({ name, actions, children }: { name: string; actions?: ReactNode; children: ReactNode })
```

<a id="interface-EDITOR_INPUT_CLASS"></a>

**`EDITOR_INPUT_CLASS`** · `src/frontend/components/ui/EditorPage.tsx:9` · constant · ×1 files · ×4 uses

```tsx
export const EDITOR_INPUT_CLASS
```

<a id="interface-EDITOR_TITLE_CLASS"></a>

**`EDITOR_TITLE_CLASS`** · `src/frontend/components/ui/EditorPage.tsx:10` · constant · ×1 files · ×1 uses

```tsx
export const EDITOR_TITLE_CLASS
```
