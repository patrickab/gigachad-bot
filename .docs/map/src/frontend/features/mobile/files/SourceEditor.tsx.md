# `src/frontend/features/mobile/files/SourceEditor.tsx`

Plain text editor for a disk file at phone width, saved by a button.

Consumes:
- The shared file document hook for load, follow and save
- The root file write API, given the text the edit was made from
- Browser storage of an unsaved edit

Provides:
- An unsaved edit kept on the device and restored, with its original base, on the next opening
- A note when the file changed on disk while an edit is open

Facts:
- A restored edit keeps the text it began from as base, so a change made meanwhile is merged or refused instead of overwritten

## Directory

- [`src/frontend/features/mobile/files/`](../files.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/files/DiskFileScreen.tsx`](DiskFileScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](../workbench/DocumentScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SourceEditor`](#interface-SourceEditor) | function | ×2 | ×2 |  | `src/frontend/features/mobile/files/SourceEditor.tsx:29-121` |

<a id="interface-SourceEditor"></a>

**`SourceEditor`** · `src/frontend/features/mobile/files/SourceEditor.tsx:29-121` · function · ×2 files · ×2 uses

```tsx
export function SourceEditor({ path }: { path: string })
```
