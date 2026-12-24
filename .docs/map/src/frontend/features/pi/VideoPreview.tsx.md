# `src/frontend/features/pi/VideoPreview.tsx`

Shows the video frames a model was given for a pasted video, with their times and the file's metadata

A Pi extension outside this repository turns a pasted video into still frames and stores them in the transcript as a `video-preview` message. This file draws such a message as a grid of frames, so the reader sees what the model saw.

Consumes:
- `video-preview` custom messages with `details.videos`, written by the user's video-paste Pi extension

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
| [`PreviewedVideo`](#interface-PreviewedVideo) | interface | ×0 | ×0 | One video of a `video-preview` message (`~/.pi/agent/extensions/video-paste.ts`, from `~/.os`): its mention path,… | `src/frontend/features/pi/VideoPreview.tsx:15-22` |
| [`VideoPreviewCard`](#interface-VideoPreviewCard) | function | ×0 | ×0 | The frames the model saw, each with its time, the file name and metadata below. | `src/frontend/features/pi/VideoPreview.tsx:62-81` |
| [`previewedVideos`](#interface-previewedVideos) | function | ×0 | ×0 | The videos of `message`'s details, null when they are not a `video-preview`'s. | `src/frontend/features/pi/VideoPreview.tsx:39-44` |

<a id="interface-PreviewedVideo"></a>

**`PreviewedVideo`** · `src/frontend/features/pi/VideoPreview.tsx:15-22` · interface · ×0 files · ×0 uses

```tsx
export interface PreviewedVideo
```

One video of a `video-preview` message (`~/.pi/agent/extensions/video-paste.ts`, from `~/.os`): its mention path, metadata and frames.

<a id="interface-VideoPreviewCard"></a>

**`VideoPreviewCard`** · `src/frontend/features/pi/VideoPreview.tsx:62-81` · function · ×0 files · ×0 uses

```tsx
export function VideoPreviewCard({ video }: { video: PreviewedVideo })
```

The frames the model saw, each with its time, the file name and metadata below.

<a id="interface-previewedVideos"></a>

**`previewedVideos`** · `src/frontend/features/pi/VideoPreview.tsx:39-44` · function · ×0 files · ×0 uses

```tsx
export function previewedVideos(message: CustomMessage): PreviewedVideo[] | null
```

The videos of `message`'s details, null when they are not a `video-preview`'s.
