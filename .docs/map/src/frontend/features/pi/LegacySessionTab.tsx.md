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
| [`LegacySessionTab`](#interface-LegacySessionTab) | function | ×1 | ×1 | `onOpened` hears the session's thread id; it is not called for a session without one. | `src/frontend/features/pi/LegacySessionTab.tsx:39-79` |
| [`legacySessionItem`](#interface-legacySessionItem) | function | ×1 | ×1 |  | `src/frontend/features/pi/LegacySessionTab.tsx:21-23` |
| [`piSessionTabItem`](#interface-piSessionTabItem) | function | ×1 | ×1 | The session's thread tab, else the tab of its read-only transcript. | `src/frontend/features/pi/LegacySessionTab.tsx:26-29` |

<a id="interface-LegacySessionTab"></a>

**`LegacySessionTab`** · `src/frontend/features/pi/LegacySessionTab.tsx:39-79` · function · ×1 files · ×1 uses

```tsx
export function LegacySessionTab({ sessionId, topBar, onOpened }: {
  sessionId: string
  topBar: ReactNode
  onOpened?: (threadId: string) => void
})
```

`onOpened` hears the session's thread id; it is not called for a session without one.

<a id="interface-legacySessionItem"></a>

**`legacySessionItem`** · `src/frontend/features/pi/LegacySessionTab.tsx:21-23` · function · ×1 files · ×1 uses

```tsx
export function legacySessionItem(sessionId: string, repo: string, projectSlug: string | null): WorkspaceItem
```

<a id="interface-piSessionTabItem"></a>

**`piSessionTabItem`** · `src/frontend/features/pi/LegacySessionTab.tsx:26-29` · function · ×1 files · ×1 uses

```tsx
export async function piSessionTabItem(sessionId: string, repo: string, projectSlug: string | null): Promise<WorkspaceItem>
```

The session's thread tab, else the tab of its read-only transcript.
