# `src/frontend/features/navigation/ArchiveSelector.tsx`

Sidebar header popover that lists all projects and directories and restores archived ones.

Archived entries have no row in the sidebar tree, so this list is where the user sees them and brings them back. It is presentational: the sidebar gives it the entries and performs the restore.

Consumes:
- Entries that already carry their archive state; the caller mixes projects and code directories and tells them apart by key

Provides:
- Restore requests by entry key, only for archived entries; picking an active entry does nothing

Facts:
- The trigger is invisible until the surrounding `group/row` element is hovered or focused, so it needs a parent with that class

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/PopoverSelector.tsx`](../../components/ui/PopoverSelector.tsx.md)

## Imported by

- [`src/frontend/features/navigation/SidebarBody.tsx`](SidebarBody.tsx.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchiveEntry`](#interface-ArchiveEntry) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/ArchiveSelector.tsx:4-8` |
| [`ArchiveSelector`](#interface-ArchiveSelector) | function | ×1 | ×1 | Header popover of every entry of a section, selecting an archived one restores it. | `src/frontend/features/navigation/ArchiveSelector.tsx:11-26` |

<a id="interface-ArchiveEntry"></a>

**`ArchiveEntry`** · `src/frontend/features/navigation/ArchiveSelector.tsx:4-8` · interface · ×1 files · ×1 uses

```tsx
export interface ArchiveEntry
```

<a id="interface-ArchiveSelector"></a>

**`ArchiveSelector`** · `src/frontend/features/navigation/ArchiveSelector.tsx:11-26` · function · ×1 files · ×1 uses

```tsx
export function ArchiveSelector({ noun, entries, onRestore }: { noun: string; entries: ArchiveEntry[]; onRestore: (key: string) => void })
```

Header popover of every entry of a section, selecting an archived one restores it.
