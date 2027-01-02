# `src/frontend/features/threads/FactoryNoticeRows.tsx`

The row of factory notices that arrived together: one line, opening to each notice's facts, reason and text. A merged…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/threads/holdInPlace.ts`](holdInPlace.ts.md)
- [`src/frontend/lib/domain/factoryNotices.ts`](../../lib/domain/factoryNotices.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../mobile/thread/transcriptParts.tsx.md)
- [`src/frontend/features/pi/FactoryCard.tsx`](../pi/FactoryCard.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveSummary`](#interface-WaveSummary) | function | ×2 | ×2 | `title` names the wave where no row above does. | `src/frontend/features/threads/FactoryNoticeRows.tsx:14-21` |
| [`FactoryNoticeBody`](#interface-FactoryNoticeBody) | function | ×1 | ×1 | What a notice says beyond its title and a merged wave's summary. | `src/frontend/features/threads/FactoryNoticeRows.tsx:30-41` |
| [`FactoryNoticeRows`](#interface-FactoryNoticeRows) | function | ×1 | ×1 |  | `src/frontend/features/threads/FactoryNoticeRows.tsx:66-88` |
| [`WaveSummaries`](#interface-WaveSummaries) | function | ×1 | ×1 | The merged waves' summaries among `notices`, for below their row. | `src/frontend/features/threads/FactoryNoticeRows.tsx:24-27` |

<a id="interface-WaveSummary"></a>

**`WaveSummary`** · `src/frontend/features/threads/FactoryNoticeRows.tsx:14-21` · function · ×2 files · ×2 uses

```tsx
export function WaveSummary({ title, text }: { title?: string; text: string })
```

`title` names the wave where no row above does.

<a id="interface-FactoryNoticeBody"></a>

**`FactoryNoticeBody`** · `src/frontend/features/threads/FactoryNoticeRows.tsx:30-41` · function · ×1 files · ×1 uses

```tsx
export function FactoryNoticeBody({ notice }: { notice: FactoryNotice })
```

What a notice says beyond its title and a merged wave's summary.

<a id="interface-FactoryNoticeRows"></a>

**`FactoryNoticeRows`** · `src/frontend/features/threads/FactoryNoticeRows.tsx:66-88` · function · ×1 files · ×1 uses

```tsx
export function FactoryNoticeRows({ notices }: { notices: readonly FactoryNotice[] })
```

<a id="interface-WaveSummaries"></a>

**`WaveSummaries`** · `src/frontend/features/threads/FactoryNoticeRows.tsx:24-27` · function · ×1 files · ×1 uses

```tsx
export function WaveSummaries({ notices }: { notices: readonly FactoryNotice[] })
```

The merged waves' summaries among `notices`, for below their row.
