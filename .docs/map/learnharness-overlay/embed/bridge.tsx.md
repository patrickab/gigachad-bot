# `learnharness-overlay/embed/bridge.tsx`

?

## Directory

- [`learnharness-overlay/embed/`](../embed.md)

## Imports

- [`learnharness-overlay/embed/channel.ts`](channel.ts.md)
- [`learnharness-overlay/embed/drive.ts`](drive.ts.md)
- [`learnharness-overlay/embed/mode.tsx`](mode.tsx.md)
- [`learnharness-overlay/embed/routes.ts`](routes.ts.md)
- [`learnharness-overlay/embed/settings.ts`](settings.ts.md)
- [`learnharness-overlay/embed/theme.ts`](theme.ts.md)

## Imported by

- [`learnharness-overlay/embed/chrome.tsx`](chrome.tsx.md)
- [`learnharness-overlay/embed/model.tsx`](model.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`onShellMessage`](#interface-onShellMessage) | constant | ×2 | ×5 | Handle one shell message type, returns the unsubscribe. Register in an effect: handlers run while embedded only, and… | `learnharness-overlay/embed/bridge.tsx:26` |
| [`postToFrameShell`](#interface-postToFrameShell) | function | ×2 | ×9 | Post a frame message to the shell. No-op outside a frame. State messages (`IS_STATE`) are replayed on every `hello`. | `learnharness-overlay/embed/bridge.tsx:29-32` |
| [`EmbedBridge`](#interface-EmbedBridge) | function | ×0 | ×0 | The frame's side of the learn embed protocol (`@gigachad/chat-ui/learn-protocol`), mounted once at the app root. | `learnharness-overlay/embed/bridge.tsx:44-80` |

<a id="interface-onShellMessage"></a>

**`onShellMessage`** · `learnharness-overlay/embed/bridge.tsx:26` · constant · ×2 files · ×5 uses

```tsx
export const onShellMessage
```

Handle one shell message type, returns the unsubscribe. Register in an effect: handlers run while embedded only, and
drive messages (`ANY_VERSION_SHELL_MESSAGE` false) reach them only from a shell at this frame's protocol version.

<a id="interface-postToFrameShell"></a>

**`postToFrameShell`** · `learnharness-overlay/embed/bridge.tsx:29-32` · function · ×2 files · ×9 uses

```tsx
export function postToFrameShell(message: LearnFrameMessage): void
```

Post a frame message to the shell. No-op outside a frame. State messages (`IS_STATE`) are replayed on every `hello`.

<a id="interface-EmbedBridge"></a>

**`EmbedBridge`** · `learnharness-overlay/embed/bridge.tsx:44-80` · function · ×0 files · ×0 uses

```tsx
export function EmbedBridge()
```

The frame's side of the learn embed protocol (`@gigachad/chat-ui/learn-protocol`), mounted once at the app root.

- Embedded only: standalone LearnHarness opens no channel
- Only a shell at one of the configured frame ancestors is answered (`./channel`)
- Every `hello` sets drive mode (`./drive`): on only when the shell speaks `LEARN_PROTOCOL_VERSION`
- Theme from `hello`/`set-theme`, navigation from `open-session`/`new-session`/`open-home`, `view` on every page change.
  Every other shell message goes to the handlers the bridges below register with `onShellMessage`
- The settings dialog stays off the hidden Providers section, embedded or not (`./settings`)
