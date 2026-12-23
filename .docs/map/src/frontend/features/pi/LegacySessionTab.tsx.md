# `src/frontend/features/pi/LegacySessionTab.tsx`

Tab view for a Pi tab naming a pre-thread Pi session: opens its listed thread or shows a read-only transcript.

Covers tabs persisted before agent threads and a factory board's open-session for a session that is no thread. The one place that reads a Pi session id from a tab. It resolves through `threadOfSession`, which only looks the id up among listed threads and never imports; a session that is no listed thread shows the read-only legacy transcript.

Consumes:
- threadOfSession and fetchLegacySessionItems from @/lib/client
- ThreadTranscript for the read-only branch
- threadItem and WorkspaceItem from TabContext

Provides:
- LegacySessionTab component
- legacySessionItem and piSessionTabItem tab-item builders (used by FactorySurface)

Invariants:
- A session that is a listed thread calls onOpened once so PiTab rewrites the tab to the thread
- A session that is no listed thread (e.g. a factory agent's) stays read-only and never calls onOpened

Facts:
- Defines its own NO_FILE_LINKS constant, identical to those in features/factory/TaskSession.tsx and features/pi/PiSessionPicker.tsx
- Builds the read-only Transcript literal {items, streaming:null, status:'idle', dialog:null} inline, as does features/factory/useTaskSession.ts

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/FactorySurface.tsx`](../factory/FactorySurface.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LegacySessionTab`](#interface-LegacySessionTab) | function | ×1 | ×1 | The tab's top bar (`topBar`, without a thread) over the session's resolution: opening, its read-only transcript or the… | `src/frontend/features/pi/LegacySessionTab.tsx:45-85` |
| [`legacySessionItem`](#interface-legacySessionItem) | function | ×1 | ×1 | The Pi tab item naming session `sessionId` of folder `repo`, shown by `LegacySessionTab`. | `src/frontend/features/pi/LegacySessionTab.tsx:27-29` |
| [`piSessionTabItem`](#interface-piSessionTabItem) | function | ×1 | ×1 | The tab item opening Pi session `sessionId` of folder `repo`: its thread's, else the read-only transcript… | `src/frontend/features/pi/LegacySessionTab.tsx:32-35` |

<a id="interface-LegacySessionTab"></a>

**`LegacySessionTab`** · `src/frontend/features/pi/LegacySessionTab.tsx:45-85` · function · ×1 files · ×1 uses

```tsx
export function LegacySessionTab({ sessionId, topBar, onOpened }: {
  sessionId: string
  topBar: ReactNode
  onOpened?: (threadId: string) => void
})
```

The tab's top bar (`topBar`, without a thread) over the session's resolution: opening, its read-only transcript or the error.

<a id="interface-legacySessionItem"></a>

**`legacySessionItem`** · `src/frontend/features/pi/LegacySessionTab.tsx:27-29` · function · ×1 files · ×1 uses

```tsx
export function legacySessionItem(sessionId: string, repo: string, projectSlug: string | null): WorkspaceItem
```

The Pi tab item naming session `sessionId` of folder `repo`, shown by `LegacySessionTab`.

<a id="interface-piSessionTabItem"></a>

**`piSessionTabItem`** · `src/frontend/features/pi/LegacySessionTab.tsx:32-35` · function · ×1 files · ×1 uses

```tsx
export async function piSessionTabItem(sessionId: string, repo: string, projectSlug: string | null): Promise<WorkspaceItem>
```

The tab item opening Pi session `sessionId` of folder `repo`: its thread's, else the read-only transcript (`LegacySessionTab`).
