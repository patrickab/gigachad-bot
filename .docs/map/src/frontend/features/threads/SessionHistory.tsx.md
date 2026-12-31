# `src/frontend/features/threads/SessionHistory.tsx`

A session's reports as the user reads them: the news one line each, and what they have seen as short lists by topic…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/threads/BulletLine.tsx`](BulletLine.tsx.md)
- [`src/frontend/features/threads/sessionHistory.ts`](sessionHistory.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadBriefing.tsx`](../mobile/thread/ThreadBriefing.tsx.md)
- [`src/frontend/features/pi/session-page/News.tsx`](../pi/session-page/News.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../pi/session-page/SessionLog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionHistory`](#interface-SessionHistory) | function | ×2 | ×2 | The history by topic since the session's last landing, at `landedAt`: what came before belongs to its landing. | `src/frontend/features/threads/SessionHistory.tsx:36-40` |
| [`SessionNews`](#interface-SessionNews) | function | ×2 | ×2 | The unread `reports`, one line each. | `src/frontend/features/threads/SessionHistory.tsx:16-33` |
| [`HandledItems`](#interface-HandledItems) | function | ×1 | ×1 | Reports and answered decisions, folded behind their count. Nothing without any. | `src/frontend/features/threads/SessionHistory.tsx:43-52` |

<a id="interface-SessionHistory"></a>

**`SessionHistory`** · `src/frontend/features/threads/SessionHistory.tsx:36-40` · function · ×2 files · ×2 uses

```tsx
export function SessionHistory({ log, landedAt, className }: { log: SessionLog; landedAt?: string; className?: string })
```

The history by topic since the session's last landing, at `landedAt`: what came before belongs to its landing.

<a id="interface-SessionNews"></a>

**`SessionNews`** · `src/frontend/features/threads/SessionHistory.tsx:16-33` · function · ×2 files · ×2 uses

```tsx
export function SessionNews({ reports, action, touch = false }: { reports: SessionLogEntry[]; action?: ReactNode; touch?: boolean })
```

The unread `reports`, one line each.

<a id="interface-HandledItems"></a>

**`HandledItems`** · `src/frontend/features/threads/SessionHistory.tsx:43-52` · function · ×1 files · ×1 uses

```tsx
export function HandledItems({ handled: { reports, decisions } }: { handled: Handled })
```

Reports and answered decisions, folded behind their count. Nothing without any.
