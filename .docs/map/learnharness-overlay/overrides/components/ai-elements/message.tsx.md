# `learnharness-overlay/overrides/components/ai-elements/message.tsx`

?

## Directory

- [`learnharness-overlay/overrides/components/ai-elements/`](../ai-elements.md)

## Imports

- [`learnharness-overlay/embed/mode.tsx`](../../../embed/mode.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MessageResponse`](#interface-MessageResponse) | function | ×0 | ×0 | Upstream's `MessageResponse` (Streamdown with LearnHarness's plugins, mermaid, callouts and math repair), in… | `learnharness-overlay/overrides/components/ai-elements/message.tsx:38-44` |
| [`ToolContentResponse`](#interface-ToolContentResponse) | function | ×0 | ×0 | Upstream's `ToolContentResponse` in the same root: upstream's own calls `MessageResponse` inside its module, past this… | `learnharness-overlay/overrides/components/ai-elements/message.tsx:47-53` |

<a id="interface-MessageResponse"></a>

**`MessageResponse`** · `learnharness-overlay/overrides/components/ai-elements/message.tsx:38-44` · function · ×0 files · ×0 uses

```tsx
export function MessageResponse(props: ComponentProps<typeof UpstreamMessageResponse>)
```

Upstream's `MessageResponse` (Streamdown with LearnHarness's plugins, mermaid, callouts and math repair), in
gigachad-bot's markdown root while embedded. The look is `custom/theme/prose.css`.

<a id="interface-ToolContentResponse"></a>

**`ToolContentResponse`** · `learnharness-overlay/overrides/components/ai-elements/message.tsx:47-53` · function · ×0 files · ×0 uses

```tsx
export function ToolContentResponse(props: ComponentProps<typeof UpstreamToolContentResponse>)
```

Upstream's `ToolContentResponse` in the same root: upstream's own calls `MessageResponse` inside its module, past this file.
