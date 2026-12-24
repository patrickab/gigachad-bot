# `src/frontend/features/mobile/workbench`

?

## Parent

- [`src/frontend/features/mobile/`](../mobile.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`DocumentChatSheet.tsx`](workbench/DocumentChatSheet.tsx.md) | The chat about a workbench document on the phone, as a sheet that slides over the document. |
| [`DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md)       | The phone's page for one workbench document: Markdown or the built LaTeX PDF, read-only, with its chat. |
| [`WorkbenchList.tsx`](workbench/WorkbenchList.tsx.md)         | The phone's list of workbench documents, Markdown and LaTeX, grouped by project. |

## Entry points

- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md) — Phone page of a workbench document

## Imports from

- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/features/mobile/`](../mobile.md)
- [`src/frontend/features/mobile/files/`](files.md)
- [`src/frontend/features/mobile/thread/`](thread.md)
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
