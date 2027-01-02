# `src/frontend/features/mobile/files/DiskFileScreen.tsx`

The phone page for one file of a mounted folder: shows it, edits text files and starts an agent session beside it.

Consumes:
- The file readers and source editor of the phone UI
- The mounts' whole file tree, to find the mount that holds the file
- Whether the backend config refused this login host access

Provides:
- A read and an edit view of one file on disk
- A button that starts an agent session on a file on disk, absent for a login without host access

Facts:
- Each mount of this screen reads the whole tree of every mount again

## Directory

- [`src/frontend/features/mobile/files/`](../files.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../MobileScreen.tsx.md)
- [`src/frontend/features/mobile/files/FileReader.tsx`](FileReader.tsx.md)
- [`src/frontend/features/mobile/files/SourceEditor.tsx`](SourceEditor.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](../routes.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/m/file/page.tsx`](../../../app/m/file/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiskFileScreen`](#interface-DiskFileScreen) | function | ×1 | ×1 |  | `src/frontend/features/mobile/files/DiskFileScreen.tsx:20-41` |

<a id="interface-DiskFileScreen"></a>

**`DiskFileScreen`** · `src/frontend/features/mobile/files/DiskFileScreen.tsx:20-41` · function · ×1 files · ×1 uses

```tsx
export function DiskFileScreen({ path }: { path: string })
```
