# `src/frontend/features/chat/useAttachmentLabel.ts`

Decides the name shown for a chat attachment, preferring the display name its project gave the file.

Consumes:
- The tab's project and the project list's display names

Provides:
- One consistent attachment label for chips, messages and previews

Facts:
- Only references to files on disk can have a display name; uploads show their own name

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/chat/composer/AttachmentChip.tsx`](composer/AttachmentChip.tsx.md)
- [`src/frontend/features/chat/messages/MessageAttachments.tsx`](messages/MessageAttachments.tsx.md)
- [`src/frontend/features/chat/preview/AttachmentPreview.tsx`](preview/AttachmentPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useAttachmentLabel`](#interface-useAttachmentLabel) | function | ×3 | ×4 | The label of a chat attachment: the display name the tab's project gives a referenced file, else the attachment's name. | `src/frontend/features/chat/useAttachmentLabel.ts:8-12` |

<a id="interface-useAttachmentLabel"></a>

**`useAttachmentLabel`** · `src/frontend/features/chat/useAttachmentLabel.ts:8-12` · function · ×3 files · ×4 uses

```ts
export function useAttachmentLabel(attachment: Attachment): string
```

The label of a chat attachment: the display name the tab's project gives a referenced file, else the attachment's name.
