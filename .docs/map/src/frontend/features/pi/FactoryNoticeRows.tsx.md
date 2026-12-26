# `src/frontend/features/pi/FactoryNoticeRows.tsx`

The factory's notices that woke a thread (`contextInjected` items of its tool server, read by…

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
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryNoticeBody`](#interface-FactoryNoticeBody) | function | ×1 | ×1 | What a notice says beyond its title. | `src/frontend/features/pi/FactoryNoticeRows.tsx:17-28` |
| [`FactoryNoticeRows`](#interface-FactoryNoticeRows) | function | ×1 | ×1 |  | `src/frontend/features/pi/FactoryNoticeRows.tsx:53-72` |

<a id="interface-FactoryNoticeBody"></a>

**`FactoryNoticeBody`** · `src/frontend/features/pi/FactoryNoticeRows.tsx:17-28` · function · ×1 files · ×1 uses

```tsx
export function FactoryNoticeBody({ notice }: { notice: FactoryNotice })
```

What a notice says beyond its title.

<a id="interface-FactoryNoticeRows"></a>

**`FactoryNoticeRows`** · `src/frontend/features/pi/FactoryNoticeRows.tsx:53-72` · function · ×1 files · ×1 uses

```tsx
export function FactoryNoticeRows({ notices }: { notices: readonly FactoryNotice[] })
```
