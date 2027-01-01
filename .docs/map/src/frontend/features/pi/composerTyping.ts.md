# `src/frontend/features/pi/composerTyping.ts`

Whether the user is writing a message right now: he typed a moment ago and the message is not sent yet.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imported by

- [`src/frontend/features/pi/notifications.ts`](notifications.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`watchComposerTyping`](#interface-watchComposerTyping) | function | ×1 | ×1 |  | `src/frontend/features/pi/composerTyping.ts:6-22` |

<a id="interface-watchComposerTyping"></a>

**`watchComposerTyping`** · `src/frontend/features/pi/composerTyping.ts:6-22` · function · ×1 files · ×1 uses

```ts
export function watchComposerTyping(): { isTyping: () => boolean; stop: () => void }
```
