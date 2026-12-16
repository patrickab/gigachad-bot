# `learnharness-overlay/embed/channel.ts`

?

## Directory

- [`learnharness-overlay/embed/`](../embed.md)

## Imported by

- [`learnharness-overlay/embed/bridge.tsx`](bridge.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LearnChannel`](#interface-LearnChannel) | type | ×1 | ×2 |  | `learnharness-overlay/embed/channel.ts:35-42` |
| [`createShellDispatcher`](#interface-createShellDispatcher) | function | ×1 | ×1 |  | `learnharness-overlay/embed/channel.ts:93-107` |
| [`openLearnChannel`](#interface-openLearnChannel) | function | ×1 | ×1 | Open the frame's side of the learn embed protocol: listen for the shell and announce the frame with `ready` and its… | `learnharness-overlay/embed/channel.ts:127-169` |
| [`ChannelWindow`](#interface-ChannelWindow) | type | ×0 | ×0 | The parts of `window` the channel uses, so tests can drive it without a browser. | `learnharness-overlay/embed/channel.ts:21-25` |
| [`ShellDispatcher`](#interface-ShellDispatcher) | type | ×0 | ×0 | Shell message handlers by type, kept apart from the channel so components can register before it opens. | `learnharness-overlay/embed/channel.ts:28-33` |
| [`ShellHandler`](#interface-ShellHandler) | type | ×0 | ×0 |  | `learnharness-overlay/embed/channel.ts:18` |
| [`parseShellMessage`](#interface-parseShellMessage) | function | ×0 | ×0 | A shell message on the learn channel with the fields its type needs (and only those), null for anything else. | `learnharness-overlay/embed/channel.ts:86-91` |

<a id="interface-LearnChannel"></a>

**`LearnChannel`** · `learnharness-overlay/embed/channel.ts:35-42` · type · ×1 files · ×2 uses

```ts
export type LearnChannel
```

<a id="interface-createShellDispatcher"></a>

**`createShellDispatcher`** · `learnharness-overlay/embed/channel.ts:93-107` · function · ×1 files · ×1 uses

```ts
export function createShellDispatcher(): ShellDispatcher
```

<a id="interface-openLearnChannel"></a>

**`openLearnChannel`** · `learnharness-overlay/embed/channel.ts:127-169` · function · ×1 files · ×1 uses

```ts
export function openLearnChannel(
  win: ChannelWindow,
  shellOrigins: readonly string[],
  dispatcher: ShellDispatcher = createShellDispatcher(),
): LearnChannel
```

Open the frame's side of the learn embed protocol: listen for the shell and announce the frame with `ready` and its version.

- Accepts messages from `window.parent` on `LEARN_EMBED_CHANNEL` only: LearnHarness's demo iframes post messages too
- Drops malformed messages (`parseShellMessage`), handlers only see the protocol's shapes
- `hello` from one of `shellOrigins` (the configured frame ancestors) pins that origin, every later message must come
  from it and every frame message goes only to it. With no `shellOrigins` no shell is ever trusted
- A shell at another protocol version gets only `ANY_VERSION_SHELL_MESSAGE` through (theme, navigation), drive
  messages are dropped until a `hello` at `LEARN_PROTOCOL_VERSION` arrives

<a id="interface-ChannelWindow"></a>

**`ChannelWindow`** · `learnharness-overlay/embed/channel.ts:21-25` · type · ×0 files · ×0 uses

```ts
export type ChannelWindow
```

The parts of `window` the channel uses, so tests can drive it without a browser.

<a id="interface-ShellDispatcher"></a>

**`ShellDispatcher`** · `learnharness-overlay/embed/channel.ts:28-33` · type · ×0 files · ×0 uses

```ts
export type ShellDispatcher
```

Shell message handlers by type, kept apart from the channel so components can register before it opens.

<a id="interface-ShellHandler"></a>

**`ShellHandler`** · `learnharness-overlay/embed/channel.ts:18` · type · ×0 files · ×0 uses

```ts
export type ShellHandler<Type extends LearnShellMessageType>
```

<a id="interface-parseShellMessage"></a>

**`parseShellMessage`** · `learnharness-overlay/embed/channel.ts:86-91` · function · ×0 files · ×0 uses

```ts
export function parseShellMessage(data: unknown): LearnShellMessage | null
```

A shell message on the learn channel with the fields its type needs (and only those), null for anything else.
