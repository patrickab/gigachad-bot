# `src/frontend/lib/domain/factoryNotices.ts`

Reads the factory's notices out of the text its tool server wakes a thread with, which is written for the agent.

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/threads.ts`](threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../../features/mobile/thread/transcriptParts.tsx.md)
- [`src/frontend/features/pi/FactoryNoticeRows.tsx`](../../features/pi/FactoryNoticeRows.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../features/pi/ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryNotice`](#interface-FactoryNotice) | interface | ×2 | ×5 |  | `src/frontend/lib/domain/factoryNotices.ts:14-25` |
| [`factoryNoticesLabel`](#interface-factoryNoticesLabel) | function | ×2 | ×2 | The one line of `notices` closed: a single one's title, else their number and the newest that needs attention, or the… | `src/frontend/lib/domain/factoryNotices.ts:129-132` |
| [`factoryNoticesOf`](#interface-factoryNoticesOf) | function | ×2 | ×2 | The notices of an injection by the factory's tool server; null for any other injection. | `src/frontend/lib/domain/factoryNotices.ts:123-126` |

<a id="interface-FactoryNotice"></a>

**`FactoryNotice`** · `src/frontend/lib/domain/factoryNotices.ts:14-25` · interface · ×2 files · ×5 uses

```ts
export interface FactoryNotice
```

<a id="interface-factoryNoticesLabel"></a>

**`factoryNoticesLabel`** · `src/frontend/lib/domain/factoryNotices.ts:129-132` · function · ×2 files · ×2 uses

```ts
export function factoryNoticesLabel(notices: readonly FactoryNotice[]): string
```

The one line of `notices` closed: a single one's title, else their number and the newest that needs attention, or the newest.

<a id="interface-factoryNoticesOf"></a>

**`factoryNoticesOf`** · `src/frontend/lib/domain/factoryNotices.ts:123-126` · function · ×2 files · ×2 uses

```ts
export function factoryNoticesOf({ source, text }: Pick<InjectedContextItem, "source" | "text">): FactoryNotice[] | null
```

The notices of an injection by the factory's tool server; null for any other injection.
