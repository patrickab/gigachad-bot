# `learnharness-overlay/embed/mode.tsx`

?

## Directory

- [`learnharness-overlay/embed/`](../embed.md)

## Imports

- [`learnharness-overlay/embed/theme.ts`](theme.ts.md)

## Imported by

- [`learnharness-overlay/embed/bridge.tsx`](bridge.tsx.md)
- [`learnharness-overlay/embed/chrome.tsx`](chrome.tsx.md)
- [`learnharness-overlay/embed/model.tsx`](model.tsx.md)
- [`learnharness-overlay/overrides/components/ai-elements/message.tsx`](../overrides/components/ai-elements/message.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isEmbedded`](#interface-isEmbedded) | function | ×4 | ×11 | True inside a frame, i.e. inside gigachad-bot's shell. | `learnharness-overlay/embed/mode.tsx:9-11` |
| [`EMBED_CLASS`](#interface-EMBED_CLASS) | constant | ×0 | ×0 | Class on &lt;html> while LearnHarness runs inside a frame, the hook for every embed-only rule in `custom/theme/`. | `learnharness-overlay/embed/mode.tsx:4` |
| [`EmbedMode`](#interface-EmbedMode) | function | ×0 | ×0 | Mark &lt;html> as embedded during parsing, before the page content and hydration, so upstream's look never flashes. | `learnharness-overlay/embed/mode.tsx:14-16` |

<a id="interface-isEmbedded"></a>

**`isEmbedded`** · `learnharness-overlay/embed/mode.tsx:9-11` · function · ×4 files · ×11 uses

```tsx
export function isEmbedded(): boolean
```

True inside a frame, i.e. inside gigachad-bot's shell.

<a id="interface-EMBED_CLASS"></a>

**`EMBED_CLASS`** · `learnharness-overlay/embed/mode.tsx:4` · constant · ×0 files · ×0 uses

```tsx
export const EMBED_CLASS
```

Class on <html> while LearnHarness runs inside a frame, the hook for every embed-only rule in `custom/theme/`.

<a id="interface-EmbedMode"></a>

**`EmbedMode`** · `learnharness-overlay/embed/mode.tsx:14-16` · function · ×0 files · ×0 uses

```tsx
export function EmbedMode()
```

Mark <html> as embedded during parsing, before the page content and hydration, so upstream's look never flashes.
