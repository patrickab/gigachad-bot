# `learnharness-overlay/overrides/components/model-picker.tsx`

?

## Directory

- [`learnharness-overlay/overrides/components/`](../components.md)

## Imports

- [`learnharness-overlay/embed/drive.ts`](../../embed/drive.ts.md)
- [`learnharness-overlay/embed/model.tsx`](../../embed/model.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelControl`](#interface-ModelControl) | function | ×0 | ×0 | Upstream's model control, read-only inside a learn session (`custom/embed/freeze.ts` has the why and the keyboard half). | `learnharness-overlay/overrides/components/model-picker.tsx:18-33` |

<a id="interface-ModelControl"></a>

**`ModelControl`** · `learnharness-overlay/overrides/components/model-picker.tsx:18-33` · function · ×0 files · ×0 uses

```tsx
export function ModelControl(props: ComponentProps<typeof UpstreamModelControl>)
```

Upstream's model control, read-only inside a learn session (`custom/embed/freeze.ts` has the why and the keyboard half).

- With a `chatId` (the session's stats bar) a disabled fieldset turns its pills and menus inert, upstream still renders them
- Without one (home, `/chat/new`) it is upstream's control: the pick sets the strong tier, which stamps the next session
- While the shell drives the frame its model selector stands in: the control stays mounted (its `onModelChange` feeds
  the send guard) inside a hidden, inert `data-cf-model-host`, and `custom/embed/model.tsx` posts what it shows
