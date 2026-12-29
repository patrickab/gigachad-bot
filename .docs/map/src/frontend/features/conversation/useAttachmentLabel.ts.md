# `src/frontend/features/conversation/useAttachmentLabel.ts`

Chooses the name an attachment is shown under on chips, message tiles and previews.

Consumes:
- The display names of files and the project of the enclosing tab, if there is one

Provides:
- The project's display name of a referenced file, else the attachment's own name

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/conversation/MessageAttachments.tsx`](MessageAttachments.tsx.md)
- [`src/frontend/features/conversation/composer/AttachmentChip.tsx`](composer/AttachmentChip.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](preview/AttachmentPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useAttachmentLabel`](#interface-useAttachmentLabel) | function | ×3 | ×4 | The display name the tab's project gives a referenced file, else the attachment's name. | `src/frontend/features/conversation/useAttachmentLabel.ts:9-13` |

<a id="interface-useAttachmentLabel"></a>

**`useAttachmentLabel`** · `src/frontend/features/conversation/useAttachmentLabel.ts:9-13` · function · ×3 files · ×4 uses

```ts
export function useAttachmentLabel(attachment: Attachment): string
```

The display name the tab's project gives a referenced file, else the attachment's name.
