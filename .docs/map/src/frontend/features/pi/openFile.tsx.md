# `src/frontend/features/pi/openFile.tsx`

Opens the file an agent thread's `/files` command picked, and shows it as a transcript row.

In a thread, `/files` does not open the picked file itself but leaves a message naming it. This file opens the file once when the message arrives live, and draws a row that opens it again.

Consumes:
- Pi `custom/open-file` transcript items with a path in `details.path`
- The live store of a thread and the file links the transcript provides

Provides:
- A hook that opens newly arrived files
- The transcript renderer of open-file items, registered when the module is imported

Invariants:
- Items present when a thread is loaded or reloaded, or arriving with a page of older items, never open a file; each live item opens at most once

State:
- The handled item ids are kept per mounted view and reset whenever the thread becomes unloaded

Facts:
- Without provided file links the row stays visible but disabled

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/threads/renderers.ts`](../threads/renderers.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OpenFileContext`](#interface-OpenFileContext) | constant | ×1 | ×2 | Where a row's file opens and the folder its name is shown relative to. | `src/frontend/features/pi/openFile.tsx:15` |
| [`useLiveOpenFileRequests`](#interface-useLiveOpenFileRequests) | function | ×1 | ×1 | Opens each file picked in `threadId` while mounted, once; picks already in the loaded transcript never. | `src/frontend/features/pi/openFile.tsx:37-68` |

<a id="interface-OpenFileContext"></a>

**`OpenFileContext`** · `src/frontend/features/pi/openFile.tsx:15` · constant · ×1 files · ×2 uses

```tsx
export const OpenFileContext
```

Where a row's file opens and the folder its name is shown relative to.

<a id="interface-useLiveOpenFileRequests"></a>

**`useLiveOpenFileRequests`** · `src/frontend/features/pi/openFile.tsx:37-68` · function · ×1 files · ×1 uses

```tsx
export function useLiveOpenFileRequests(threadId: string, openFile: (path: string) => void): void
```

Opens each file picked in `threadId` while mounted, once; picks already in the loaded transcript never.
