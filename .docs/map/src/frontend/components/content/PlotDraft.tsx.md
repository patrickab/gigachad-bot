# `src/frontend/components/content/PlotDraft.tsx`

Small image of a plot draft as the model saw it; a click opens it in full in a new tab.

Consumes:
- The image's address and name

Provides:
- A lazily loaded thumbnail that handles a missing file through the shared file image

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/MissingFile.tsx`](MissingFile.tsx.md)

## Imported by

- [`src/frontend/features/chat/toolRenderers.tsx`](../../features/chat/toolRenderers.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../features/pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlotDraft`](#interface-PlotDraft) | function | ×2 | ×2 |  | `src/frontend/components/content/PlotDraft.tsx:6-12` |

<a id="interface-PlotDraft"></a>

**`PlotDraft`** · `src/frontend/components/content/PlotDraft.tsx:6-12` · function · ×2 files · ×2 uses

```tsx
export function PlotDraft({ url, name }: { url: string; name: string })
```
