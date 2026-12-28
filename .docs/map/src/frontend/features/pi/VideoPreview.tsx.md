# `src/frontend/features/pi/VideoPreview.tsx`

Shows the video frames a model was given for a pasted video, with their times and the file's metadata

A Pi extension outside this repository turns a pasted video into still frames and stores them in the transcript as a `video-preview` message. This file draws such a message as a grid of frames, so the reader sees what the model saw.

Consumes:
- `video-preview` custom messages with `details.videos`, written by the user's Pi extension `~/.pi/agent/extensions/video-paste.ts`

Provides:
- The transcript renderer of `video-preview` messages, registered when the module is imported
- A reusable card for one previewed video

Invariants:
- If any video of a message is malformed the whole message falls through to the next renderer

Facts:
- Two stored formats are read: timed frames, and the single 4x3 grid image of older sessions, which has no time
- Images are inline base64 data URLs from the session, so they bypass next/image

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewedVideo`](#interface-PreviewedVideo) | interface | ×0 | ×0 | `path` is the one the prompt mentions. | `src/frontend/features/pi/VideoPreview.tsx:17-24` |
| [`VideoPreviewCard`](#interface-VideoPreviewCard) | function | ×0 | ×0 |  | `src/frontend/features/pi/VideoPreview.tsx:63-82` |
| [`previewedVideos`](#interface-previewedVideos) | function | ×0 | ×0 | Null when `message` does not hold a `video-preview`'s details. | `src/frontend/features/pi/VideoPreview.tsx:41-46` |

<a id="interface-PreviewedVideo"></a>

**`PreviewedVideo`** · `src/frontend/features/pi/VideoPreview.tsx:17-24` · interface · ×0 files · ×0 uses

```tsx
export interface PreviewedVideo
```

`path` is the one the prompt mentions.

<a id="interface-VideoPreviewCard"></a>

**`VideoPreviewCard`** · `src/frontend/features/pi/VideoPreview.tsx:63-82` · function · ×0 files · ×0 uses

```tsx
export function VideoPreviewCard({ video }: { video: PreviewedVideo })
```

<a id="interface-previewedVideos"></a>

**`previewedVideos`** · `src/frontend/features/pi/VideoPreview.tsx:41-46` · function · ×0 files · ×0 uses

```tsx
export function previewedVideos(message: CustomMessage): PreviewedVideo[] | null
```

Null when `message` does not hold a `video-preview`'s details.
