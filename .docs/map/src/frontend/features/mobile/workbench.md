# `src/frontend/features/mobile/workbench`

?

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`DocumentChatSheet.tsx`](workbench/DocumentChatSheet.tsx.md) | The chat of a workbench document as a bottom sheet over its view (`/m/document`): the file's thread as the desktop's… |
| [`DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md)       | The phone's view of one workbench document (`/m/document`): prepared like the desktop's workbench (`prepareWorkbench`),… |
| [`WorkbenchList.tsx`](workbench/WorkbenchList.tsx.md)         | The phone's workbench channel list (`/m/workbench`): each project's workbench documents (Markdown and LaTeX), grouped… |

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/files/`](files.md)
- [`src/frontend/features/mobile/thread/`](thread.md)
- [`src/frontend/features/threads/`](../threads.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

## Imported by

- [`src/frontend/app/m/document/`](../../app/m/document.md)
- [`src/frontend/app/m/workbench/`](../../app/m/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentScreen`](workbench/DocumentScreen.tsx.md#interface-DocumentScreen) | function | ×1 | ×1 | One workbench document by its listed path (stored key or disk path). | `src/frontend/features/mobile/workbench/DocumentScreen.tsx:37-79` |
| [`WorkbenchList`](workbench/WorkbenchList.tsx.md#interface-WorkbenchList) | function | ×1 | ×1 | Every active project's workbench documents, grouped by project. | `src/frontend/features/mobile/workbench/WorkbenchList.tsx:45-56` |

**`DocumentScreen`** · `src/frontend/features/mobile/workbench/DocumentScreen.tsx:37-79` · function · ×1 files · ×1 uses

```tsx
export function DocumentScreen({ listedPath }: { listedPath: string })
```

One workbench document by its listed path (stored key or disk path).

**`WorkbenchList`** · `src/frontend/features/mobile/workbench/WorkbenchList.tsx:45-56` · function · ×1 files · ×1 uses

```tsx
export function WorkbenchList()
```

Every active project's workbench documents, grouped by project.
