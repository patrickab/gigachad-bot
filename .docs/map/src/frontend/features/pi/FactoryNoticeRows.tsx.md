# `src/frontend/features/pi/FactoryNoticeRows.tsx`

The one transcript row for factory notices that arrived together, opening to what each of them says.

Consumes:
- Factory notices already parsed into title, facts, rows and body
- Holding the row's place on screen, shared with the pruned-context rows

Provides:
- A merged wave's summary shows below the row without a click

State:
- Whether a row of one notice was opened, so its first notice stays open

Facts:
- One notice and several share the outer `Disclosure`, so a notice being read stays open when the next one joins

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)
- [`src/frontend/lib/domain/factoryNotices.ts`](../../lib/domain/factoryNotices.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../mobile/thread/transcriptParts.tsx.md)
- [`src/frontend/features/pi/FactoryCard.tsx`](FactoryCard.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveSummary`](#interface-WaveSummary) | function | ×2 | ×2 | A merged wave's summary, whole; `title` names the wave where no row above does. | `src/frontend/features/pi/FactoryNoticeRows.tsx:19-26` |
| [`FactoryNoticeBody`](#interface-FactoryNoticeBody) | function | ×1 | ×1 | What a notice says beyond its title and a merged wave's summary. | `src/frontend/features/pi/FactoryNoticeRows.tsx:35-46` |
| [`FactoryNoticeRows`](#interface-FactoryNoticeRows) | function | ×1 | ×1 |  | `src/frontend/features/pi/FactoryNoticeRows.tsx:71-93` |
| [`WaveSummaries`](#interface-WaveSummaries) | function | ×1 | ×1 | The summaries among `notices`, for below their row. | `src/frontend/features/pi/FactoryNoticeRows.tsx:29-32` |

<a id="interface-WaveSummary"></a>

**`WaveSummary`** · `src/frontend/features/pi/FactoryNoticeRows.tsx:19-26` · function · ×2 files · ×2 uses

```tsx
export function WaveSummary({ title, text }: { title?: string; text: string })
```

A merged wave's summary, whole; `title` names the wave where no row above does.

<a id="interface-FactoryNoticeBody"></a>

**`FactoryNoticeBody`** · `src/frontend/features/pi/FactoryNoticeRows.tsx:35-46` · function · ×1 files · ×1 uses

```tsx
export function FactoryNoticeBody({ notice }: { notice: FactoryNotice })
```

What a notice says beyond its title and a merged wave's summary.

<a id="interface-FactoryNoticeRows"></a>

**`FactoryNoticeRows`** · `src/frontend/features/pi/FactoryNoticeRows.tsx:71-93` · function · ×1 files · ×1 uses

```tsx
export function FactoryNoticeRows({ notices }: { notices: readonly FactoryNotice[] })
```

<a id="interface-WaveSummaries"></a>

**`WaveSummaries`** · `src/frontend/features/pi/FactoryNoticeRows.tsx:29-32` · function · ×1 files · ×1 uses

```tsx
export function WaveSummaries({ notices }: { notices: readonly FactoryNotice[] })
```

The summaries among `notices`, for below their row.
