# `src/frontend/features/threads/SessionHistory.tsx`

A session's reports as the user reads them: the news in full, and what they have seen as short lists by topic that…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/threads/sessionHistory.ts`](sessionHistory.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadBriefing.tsx`](../mobile/thread/ThreadBriefing.tsx.md)
- [`src/frontend/features/pi/session-page/NewsCard.tsx`](../pi/session-page/NewsCard.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../pi/session-page/SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](../pi/session-page/SessionOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionHistory`](#interface-SessionHistory) | function | ×3 | ×3 |  | `src/frontend/features/threads/SessionHistory.tsx:29-33` |
| [`SessionNews`](#interface-SessionNews) | function | ×3 | ×3 | The newest of the `reports` in full, the others folded below it. | `src/frontend/features/threads/SessionHistory.tsx:15-27` |

<a id="interface-SessionHistory"></a>

**`SessionHistory`** · `src/frontend/features/threads/SessionHistory.tsx:29-33` · function · ×3 files · ×3 uses

```tsx
export function SessionHistory({ log, className }: { log: SessionLog; className?: string })
```

<a id="interface-SessionNews"></a>

**`SessionNews`** · `src/frontend/features/threads/SessionHistory.tsx:15-27` · function · ×3 files · ×3 uses

```tsx
export function SessionNews({ reports: [latest, ...others], action }: { reports: SessionLogEntry[]; action?: ReactNode })
```

The newest of the `reports` in full, the others folded below it.
