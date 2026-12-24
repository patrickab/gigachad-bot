# `src/frontend/features/pi/openFile.tsx`

Opens the file an agent thread's `/files` command picked in the tab's file panel, and shows it as a transcript row

In a thread the repository's `/files` Pi extension does not open the picked file itself but writes a message naming it. This file reacts to that message: it opens the file once when the message arrives live, and leaves a small row in the transcript that opens the file again.

Consumes:
- Pi `custom/open-file` transcript items with an absolute path in `details.path`, written by `pi-extensions/files.ts`
- The live store of a thread and the file links the transcript provides

Provides:
- A hook that opens newly arrived files, used by the thread view
- The transcript renderer of open-file items, registered when the module is imported

Invariants:
- Items present when a thread is loaded or reloaded never open a file; each live item opens at most once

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
| [`OpenFileContext`](#interface-OpenFileContext) | constant | ×1 | ×2 | The transcript's file links: where the row's file opens and the folder its name is shown relative to. | `src/frontend/features/pi/openFile.tsx:19` |
| [`useLiveOpenFileRequests`](#interface-useLiveOpenFileRequests) | function | ×1 | ×1 | Open each `open-file` item of `threadId` that arrives while mounted in `openFile`, once; loaded ones never. | `src/frontend/features/pi/openFile.tsx:42-69` |

<a id="interface-OpenFileContext"></a>

**`OpenFileContext`** · `src/frontend/features/pi/openFile.tsx:19` · constant · ×1 files · ×2 uses

```tsx
export const OpenFileContext
```

The transcript's file links: where the row's file opens and the folder its name is shown relative to.

<a id="interface-useLiveOpenFileRequests"></a>

**`useLiveOpenFileRequests`** · `src/frontend/features/pi/openFile.tsx:42-69` · function · ×1 files · ×1 uses

```tsx
export function useLiveOpenFileRequests(threadId: string, openFile: (path: string) => void): void
```

Open each `open-file` item of `threadId` that arrives while mounted in `openFile`, once; loaded ones never.
