# `src/frontend/packages/chat-ui/src/learn-protocol.ts`

postMessage protocol between gigachad-bot's shell (parent window) and LearnHarness's overlay (`learnharness-overlay/`)…

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/features/learn/LearnProvider.tsx`](../../../features/learn/LearnProvider.tsx.md)
- [`src/frontend/features/learn/LearnSidebar.tsx`](../../../features/learn/LearnSidebar.tsx.md)
- [`src/frontend/features/learn/bridge.ts`](../../../features/learn/bridge.ts.md)
- [`src/frontend/features/learn/model.ts`](../../../features/learn/model.ts.md)
- [`src/frontend/features/learn/useLearnPanels.ts`](../../../features/learn/useLearnPanels.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LearnFrameMessageOf`](#interface-LearnFrameMessageOf) | type | ×4 | ×9 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:120` |
| [`LearnEventType`](#interface-LearnEventType) | type | ×2 | ×4 | Frame messages delivered as events (everything but state and the `ready` handshake). | `src/frontend/packages/chat-ui/src/learn-protocol.ts:145` |
| [`LearnModelRef`](#interface-LearnModelRef) | type | ×2 | ×4 | A model as LearnHarness stores it (`ChatSettings.model` is `{provider, id}`). Gigachad's selector string is `modelId`,… | `src/frontend/packages/chat-ui/src/learn-protocol.ts:24` |
| [`LearnPanel`](#interface-LearnPanel) | type | ×2 | ×2 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:56` |
| [`LearnStateType`](#interface-LearnStateType) | type | ×2 | ×8 | Frame messages replayed as state. | `src/frontend/packages/chat-ui/src/learn-protocol.ts:143` |
| [`ANY_VERSION_SHELL_MESSAGE`](#interface-ANY_VERSION_SHELL_MESSAGE) | constant | ×1 | ×1 | Shell messages each side sends and honours whatever the other side's version, exhaustive like `IS_STATE`: the… | `src/frontend/packages/chat-ui/src/learn-protocol.ts:151-162` |
| [`IS_STATE`](#interface-IS_STATE) | constant | ×1 | ×4 | How each frame message is kept, exhaustive: a new frame message fails `tsc` until it is classified here. | `src/frontend/packages/chat-ui/src/learn-protocol.ts:129-140` |
| [`LEARN_EMBED_CHANNEL`](#interface-LEARN_EMBED_CHANNEL) | constant | ×1 | ×2 | postMessage protocol between gigachad-bot's shell (parent window) and LearnHarness's overlay (`learnharness-overlay/`)… | `src/frontend/packages/chat-ui/src/learn-protocol.ts:12` |
| [`LEARN_PROTOCOL_VERSION`](#interface-LEARN_PROTOCOL_VERSION) | constant | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:13` |
| [`LearnActivityItem`](#interface-LearnActivityItem) | type | ×1 | ×1 | One entry of LearnHarness's "Background agents" list. | `src/frontend/packages/chat-ui/src/learn-protocol.ts:27` |
| [`LearnChromeKey`](#interface-LearnChromeKey) | type | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:41` |
| [`LearnEnvelope`](#interface-LearnEnvelope) | type | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:167` |
| [`LearnFrameMessage`](#interface-LearnFrameMessage) | type | ×1 | ×5 | Frame → shell. | `src/frontend/packages/chat-ui/src/learn-protocol.ts:88-115` |
| [`LearnFrameMessageType`](#interface-LearnFrameMessageType) | type | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:118` |
| [`LearnSessionKind`](#interface-LearnSessionKind) | type | ×1 | ×1 | LearnHarness's two session kinds: a teaching session, or practice (upstream's Practice entry,… | `src/frontend/packages/chat-ui/src/learn-protocol.ts:18` |
| [`LearnSessionStatus`](#interface-LearnSessionStatus) | type | ×1 | ×3 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:34` |
| [`LearnShellMessage`](#interface-LearnShellMessage) | type | ×1 | ×4 | Shell → frame. | `src/frontend/packages/chat-ui/src/learn-protocol.ts:67-85` |
| [`LearnShellMessageType`](#interface-LearnShellMessageType) | type | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:117` |
| [`LearnTheme`](#interface-LearnTheme) | type | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:15` |
| [`UNVERSIONED_PROTOCOL`](#interface-UNVERSIONED_PROTOCOL) | constant | ×1 | ×1 | Version a `ready` or `hello` without one speaks: the first protocol carried none. | `src/frontend/packages/chat-ui/src/learn-protocol.ts:165` |
| [`isLearnChromeKey`](#interface-isLearnChromeKey) | constant | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:63` |
| [`isLearnSessionStatus`](#interface-isLearnSessionStatus) | constant | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:62` |
| [`LEARN_CHROME_KEYS`](#interface-LEARN_CHROME_KEYS) | constant | ×0 | ×0 | Upstream shortcuts (`KeyAction`) of the hidden sidebar and title bar. Pressed inside the frame they reach the shell as… | `src/frontend/packages/chat-ui/src/learn-protocol.ts:40` |
| [`LEARN_PANEL_SCOPE`](#interface-LEARN_PANEL_SCOPE) | constant | ×0 | ×0 | Upstream UI of the hidden chrome the shell opens inside the frame (`open-panel`), by what it needs: `"session"` panels… | `src/frontend/packages/chat-ui/src/learn-protocol.ts:51-55` |
| [`LEARN_SESSION_STATUSES`](#interface-LEARN_SESSION_STATUSES) | constant | ×0 | ×0 | What a session row of LearnHarness's hidden sidebar said besides its title (upstream's `sessionMeta`), most urgent… | `src/frontend/packages/chat-ui/src/learn-protocol.ts:33` |
| [`LearnShellMessageOf`](#interface-LearnShellMessageOf) | type | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:119` |
| [`isLearnPanel`](#interface-isLearnPanel) | constant | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:64` |

<a id="interface-LearnFrameMessageOf"></a>

**`LearnFrameMessageOf`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:120` · type · ×4 files · ×9 uses

```ts
export type LearnFrameMessageOf<Type extends LearnFrameMessageType>
```

<a id="interface-LearnEventType"></a>

**`LearnEventType`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:145` · type · ×2 files · ×4 uses

```ts
export type LearnEventType
```

Frame messages delivered as events (everything but state and the `ready` handshake).

<a id="interface-LearnModelRef"></a>

**`LearnModelRef`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:24` · type · ×2 files · ×4 uses

```ts
export type LearnModelRef
```

A model as LearnHarness stores it (`ChatSettings.model` is `{provider, id}`).
Gigachad's selector string is `modelId`, `provider` is "custom" for every served model.

<a id="interface-LearnPanel"></a>

**`LearnPanel`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:56` · type · ×2 files · ×2 uses

```ts
export type LearnPanel
```

<a id="interface-LearnStateType"></a>

**`LearnStateType`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:143` · type · ×2 files · ×8 uses

```ts
export type LearnStateType
```

Frame messages replayed as state.

<a id="interface-ANY_VERSION_SHELL_MESSAGE"></a>

**`ANY_VERSION_SHELL_MESSAGE`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:151-162` · constant · ×1 files · ×1 uses

```ts
export const ANY_VERSION_SHELL_MESSAGE
```

Shell messages each side sends and honours whatever the other side's version, exhaustive like `IS_STATE`: the
handshake, the theme and navigation (v1's set). Every other shell message needs drive mode and is dropped without it.

<a id="interface-IS_STATE"></a>

**`IS_STATE`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:129-140` · constant · ×1 files · ×4 uses

```ts
export const IS_STATE
```

How each frame message is kept, exhaustive: a new frame message fails `tsc` until it is classified here.

- `"latest"`: state, the frame keeps the latest one and replays it on every `hello`, the shell keeps the latest one
- `"per-session"`: state kept per `sessionId` (the latest for each session), replayed and kept the same way
- `false`: an event (or the `ready` handshake), delivered once and never kept

<a id="interface-LEARN_EMBED_CHANNEL"></a>

**`LEARN_EMBED_CHANNEL`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:12` · constant · ×1 files · ×2 uses

```ts
export const LEARN_EMBED_CHANNEL
```

postMessage protocol between gigachad-bot's shell (parent window) and LearnHarness's overlay (`learnharness-overlay/`) in its frame.

- The one definition both sides import: the shell from source (only `features/learn`), the overlay as `@gigachad/chat-ui/learn-protocol`
- Every message carries `channel: LEARN_EMBED_CHANNEL`, the frame accepts messages from `window.parent` only
  (LearnHarness's demo iframes post messages too) and pins the shell origin at `hello`
- Versioned: `ready` and `hello` carry `LEARN_PROTOCOL_VERSION`. Drive mode (the shell's model selector and chrome over
  upstream's hidden ones) runs only when both sides speak the same version. Otherwise the frame keeps upstream's UI
  visible and only the messages of `ANY_VERSION_SHELL_MESSAGE` flow. The frame's bundle changes only when LearnHarness
  restarts, so a mismatch means "LearnHarness needs a restart"

<a id="interface-LEARN_PROTOCOL_VERSION"></a>

**`LEARN_PROTOCOL_VERSION`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:13` · constant · ×1 files · ×2 uses

```ts
export const LEARN_PROTOCOL_VERSION
```

<a id="interface-LearnActivityItem"></a>

**`LearnActivityItem`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:27` · type · ×1 files · ×1 uses

```ts
export type LearnActivityItem
```

One entry of LearnHarness's "Background agents" list.

<a id="interface-LearnChromeKey"></a>

**`LearnChromeKey`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:41` · type · ×1 files · ×1 uses

```ts
export type LearnChromeKey
```

<a id="interface-LearnEnvelope"></a>

**`LearnEnvelope`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:167` · type · ×1 files · ×1 uses

```ts
export type LearnEnvelope<Message>
```

<a id="interface-LearnFrameMessage"></a>

**`LearnFrameMessage`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:88-115` · type · ×1 files · ×5 uses

```ts
export type LearnFrameMessage
```

Frame → shell.

<a id="interface-LearnFrameMessageType"></a>

**`LearnFrameMessageType`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:118` · type · ×1 files · ×2 uses

```ts
export type LearnFrameMessageType
```

<a id="interface-LearnSessionKind"></a>

**`LearnSessionKind`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:18` · type · ×1 files · ×1 uses

```ts
export type LearnSessionKind
```

LearnHarness's two session kinds: a teaching session, or practice (upstream's Practice entry, `/chat/new?mode=practice`).

<a id="interface-LearnSessionStatus"></a>

**`LearnSessionStatus`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:34` · type · ×1 files · ×3 uses

```ts
export type LearnSessionStatus
```

<a id="interface-LearnShellMessage"></a>

**`LearnShellMessage`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:67-85` · type · ×1 files · ×4 uses

```ts
export type LearnShellMessage
```

Shell → frame.

<a id="interface-LearnShellMessageType"></a>

**`LearnShellMessageType`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:117` · type · ×1 files · ×2 uses

```ts
export type LearnShellMessageType
```

<a id="interface-LearnTheme"></a>

**`LearnTheme`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:15` · type · ×1 files · ×2 uses

```ts
export type LearnTheme
```

<a id="interface-UNVERSIONED_PROTOCOL"></a>

**`UNVERSIONED_PROTOCOL`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:165` · constant · ×1 files · ×1 uses

```ts
export const UNVERSIONED_PROTOCOL
```

Version a `ready` or `hello` without one speaks: the first protocol carried none.

<a id="interface-isLearnChromeKey"></a>

**`isLearnChromeKey`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:63` · constant · ×1 files · ×1 uses

```ts
export const isLearnChromeKey
```

<a id="interface-isLearnSessionStatus"></a>

**`isLearnSessionStatus`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:62` · constant · ×1 files · ×1 uses

```ts
export const isLearnSessionStatus
```

<a id="interface-LEARN_CHROME_KEYS"></a>

**`LEARN_CHROME_KEYS`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:40` · constant · ×0 files · ×0 uses

```ts
export const LEARN_CHROME_KEYS
```

Upstream shortcuts (`KeyAction`) of the hidden sidebar and title bar. Pressed inside the frame they reach the shell as
`chrome-key`, whose chrome stands in: its sidebar (⌘B), its learn session filter (⌘⇧F), its rename of the open session (F2).

<a id="interface-LEARN_PANEL_SCOPE"></a>

**`LEARN_PANEL_SCOPE`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:51-55` · constant · ×0 files · ×0 uses

```ts
export const LEARN_PANEL_SCOPE
```

Upstream UI of the hidden chrome the shell opens inside the frame (`open-panel`), by what it needs:
`"session"` panels show for the open session `/chat/<sessionId>`, `"app"` panels anywhere.

- `plan`: the title bar's Plan chip, upstream's full-plan popup
- `coverage`: the title bar's coverage ring and the session menu's coverage block, with "Extract now"
- `activity`: the sidebar's "Background agents" section (per-agent detail, running cost, stop)

<a id="interface-LEARN_SESSION_STATUSES"></a>

**`LEARN_SESSION_STATUSES`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:33` · constant · ×0 files · ×0 uses

```ts
export const LEARN_SESSION_STATUSES
```

What a session row of LearnHarness's hidden sidebar said besides its title (upstream's `sessionMeta`), most urgent first:
a context compaction runs, a question waits for the learner, a practice problem waits, a turn runs. Null: idle.

<a id="interface-LearnShellMessageOf"></a>

**`LearnShellMessageOf`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:119` · type · ×0 files · ×0 uses

```ts
export type LearnShellMessageOf<Type extends LearnShellMessageType>
```

<a id="interface-isLearnPanel"></a>

**`isLearnPanel`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:64` · constant · ×0 files · ×0 uses

```ts
export const isLearnPanel
```
