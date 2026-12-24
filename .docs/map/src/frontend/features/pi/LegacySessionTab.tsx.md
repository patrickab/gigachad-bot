# `src/frontend/features/pi/LegacySessionTab.tsx`

Opens tabs that still point to an old Pi session: moves them to the matching thread or shows a read-only transcript

Conversations with agents are stored as threads, but saved tabs and the factory board can still name a session of Pi, the coding agent. Tabs are resolved from such an id here; the factory's task and agent views read session transcripts by id on their own.

Consumes:
- The list of the user's threads, searched in the browser for the one with that session id or imported from that session's file
- The stored items of a session that is no listed thread

Provides:
- A tab that reports the matching thread so its owner can rewrite the tab
- The right tab item for a session id: its thread's tab, else the legacy one

Invariants:
- The thread is reported only when one was found; a read-only session never reports
- An answer that arrives after the session changed or the tab closed is dropped

State:
- The resolution of the current session id: resolving, opened, read-only or failed

Facts:
- The report callback is held in a ref, so a new callback from the owner does not start the lookup again
- File links in the read-only transcript open nothing
- A session that belongs to a factory agent is a typical one without a listed thread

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
