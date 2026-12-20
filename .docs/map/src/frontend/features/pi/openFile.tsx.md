# `src/frontend/features/pi/openFile.tsx`

Pi's `/files` in a thread (`pi-extensions/files.ts`): its `open-file` custom message, a `custom/open-file` harness item…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/threads/liveThread.ts`](../threads/liveThread.ts.md)
- [`src/frontend/features/threads/renderers.ts`](../threads/renderers.ts.md)
- [`src/frontend/features/threads/types.ts`](../threads/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OpenFileContext`](#interface-OpenFileContext) | constant | ×1 | ×2 | The transcript's file links: where the row's file opens and the folder its name is shown relative to. | `src/frontend/features/pi/openFile.tsx:20` |
| [`useLiveOpenFileRequests`](#interface-useLiveOpenFileRequests) | function | ×1 | ×1 | Open each `open-file` item of `threadId` that arrives while mounted in `openFile`, once; loaded ones never. | `src/frontend/features/pi/openFile.tsx:43-70` |

<a id="interface-OpenFileContext"></a>

**`OpenFileContext`** · `src/frontend/features/pi/openFile.tsx:20` · constant · ×1 files · ×2 uses

```tsx
export const OpenFileContext
```

The transcript's file links: where the row's file opens and the folder its name is shown relative to.

<a id="interface-useLiveOpenFileRequests"></a>

**`useLiveOpenFileRequests`** · `src/frontend/features/pi/openFile.tsx:43-70` · function · ×1 files · ×1 uses

```tsx
export function useLiveOpenFileRequests(threadId: string, openFile: (path: string) => void): void
```

Open each `open-file` item of `threadId` that arrives while mounted in `openFile`, once; loaded ones never.
