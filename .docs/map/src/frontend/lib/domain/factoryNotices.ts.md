# `src/frontend/lib/domain/factoryNotices.ts`

Reads the factory's notices out of the text that woke a thread, so people can read them.

The factory tells a supervising thread its news as plain text, and transcripts store only that text. This file takes it apart into title, facts and body for the thread views, leaving out the lines meant for the agent.

Consumes:
- The notice format of `packages/agent-factory` (`src/notify/`), which builds the titles and fact labels

Provides:
- The notices of a transcript item, each with whether it needs attention

Invariants:
- Only a line's place tells the parts apart, since a verbatim text may hold the same words
- A title not listed as merely informing needs attention, so a title the factory adds later is shown, never hidden

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/threads.ts`](threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../../features/mobile/thread/transcriptParts.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../features/pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/threads/FactoryNoticeRows.tsx`](../../features/threads/FactoryNoticeRows.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryNotice`](#interface-FactoryNotice) | interface | ×2 | ×6 |  | `src/frontend/lib/domain/factoryNotices.ts:12-23` |
| [`factoryNoticesLabel`](#interface-factoryNoticesLabel) | function | ×2 | ×2 | The one line of `notices` closed: a single one's title, else their number and the newest that needs attention, or the… | `src/frontend/lib/domain/factoryNotices.ts:133-136` |
| [`factoryNoticesOf`](#interface-factoryNoticesOf) | function | ×2 | ×3 | The notices of an injection by the factory's tool server; null for any other injection. | `src/frontend/lib/domain/factoryNotices.ts:122-125` |
| [`hasWaveSummary`](#interface-hasWaveSummary) | function | ×2 | ×3 | Whether the notice's body is a merged wave's summary, written for the user. | `src/frontend/lib/domain/factoryNotices.ts:128-130` |

<a id="interface-FactoryNotice"></a>

**`FactoryNotice`** · `src/frontend/lib/domain/factoryNotices.ts:12-23` · interface · ×2 files · ×6 uses

```ts
export interface FactoryNotice
```

<a id="interface-factoryNoticesLabel"></a>

**`factoryNoticesLabel`** · `src/frontend/lib/domain/factoryNotices.ts:133-136` · function · ×2 files · ×2 uses

```ts
export function factoryNoticesLabel(notices: readonly FactoryNotice[]): string
```

The one line of `notices` closed: a single one's title, else their number and the newest that needs attention, or the newest.

<a id="interface-factoryNoticesOf"></a>

**`factoryNoticesOf`** · `src/frontend/lib/domain/factoryNotices.ts:122-125` · function · ×2 files · ×3 uses

```ts
export function factoryNoticesOf({ source, text }: Pick<InjectedContextItem, "source" | "text">): FactoryNotice[] | null
```

The notices of an injection by the factory's tool server; null for any other injection.

<a id="interface-hasWaveSummary"></a>

**`hasWaveSummary`** · `src/frontend/lib/domain/factoryNotices.ts:128-130` · function · ×2 files · ×3 uses

```ts
export function hasWaveSummary(notice: FactoryNotice): boolean
```

Whether the notice's body is a merged wave's summary, written for the user.
