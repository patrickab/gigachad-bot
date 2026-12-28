# `packages/agent-factory/src/pi/cards-tui.ts`

Draws factory notices and factory tool results as readable cards in the Pi terminal

The factory answers agents in compact text that is hard for a person to scan. This module draws the same information as a card that collapses and expands, and lets the user switch every card to the text the agent got, so both can be compared.

Consumes:
- The version 1 card in the details of a message, tool result or notice entry; the card is never derived from the agent's text
- The severity names, older ones included, from the agent contracts (`agent-definitions/contracts`)

Provides:
- The rendering of factory notices, brainstorm digests and `factory` tool calls and results
- The session's card switch, shared between notices and the `factory` tool

Invariants:
- No rendered line is wider than the width it is drawn at
- The switch is read at render time and is part of the render cache's key, so one toggle changes cards already on screen

State:
- The card switch: one object per session, in memory

Facts:
- A message without a card of a known version falls back to Pi's own rendering
- An older severity name (blocker, major, minor) is shown under today's; a finding whose name never was a severity is left off the card
- Notices have two renderers: one for today's transcript entries, one for old notices in stored sessions that were shown messages
- For a notice, the switch shows the brief, which is what the model received, not the whole notice text
- Setting the status on a toggle is what makes Pi redraw the cards
- A merged wave's summary (a string) is drawn whole also on a collapsed card, while a plan card's summary sections show only when expanded

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/pi/register-factory-tool.ts`](register-factory-tool.ts.md)
- [`packages/agent-factory/src/pi/session-messages.ts`](session-messages.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NOTICE_TYPE`](#interface-NOTICE_TYPE) | constant | ×2 | ×6 | The custom type of a factory notice: its hidden message to the model and its entry in the transcript. | `packages/agent-factory/src/pi/cards-tui.ts:271` |
| [`CardSwitch`](#interface-CardSwitch) | interface | ×1 | ×1 | The session's switch: `agentText` shows the agent's text in place of every card. | `packages/agent-factory/src/pi/cards-tui.ts:27-29` |
| [`factoryToolRenderers`](#interface-factoryToolRenderers) | function | ×1 | ×1 | The `factory` tool's `renderCall` and `renderResult`. | `packages/agent-factory/src/pi/cards-tui.ts:250-268` |
| [`registerCardRenderers`](#interface-registerCardRenderers) | function | ×1 | ×1 | The notice and `brainstorm-diff` renderers and the Alt+V switch; answers the switch the `factory` tool's renderers… | `packages/agent-factory/src/pi/cards-tui.ts:280-304` |
| [`CARD_SWITCH_KEY`](#interface-CARD_SWITCH_KEY) | constant | ×0 | ×0 | The key that toggles every card between readable and the agent's text. | `packages/agent-factory/src/pi/cards-tui.ts:18` |
| [`CardComponent`](#interface-CardComponent) | class | ×0 | ×0 | One card, readable or the agent's text as the switch says at render time; `pad` columns on both sides. | `packages/agent-factory/src/pi/cards-tui.ts:221-247` |
| [`CardRenderOptions`](#interface-CardRenderOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pi/cards-tui.ts:31-35` |
| [`CardTheme`](#interface-CardTheme) | type | ×0 | ×0 |  | `packages/agent-factory/src/pi/cards-tui.ts:24` |
| [`FACTORY_ICON`](#interface-FACTORY_ICON) | constant | ×0 | ×0 | The factory's icon, on every card and every `factory` tool call. | `packages/agent-factory/src/pi/cards-tui.ts:16` |
| [`agentTextLines`](#interface-agentTextLines) | function | ×0 | ×0 | The agent's text of a card, as the agent has it in context. | `packages/agent-factory/src/pi/cards-tui.ts:215-218` |
| [`asCard`](#interface-asCard) | function | ×0 | ×0 | A `FactoryCard` of version 1 in `value`, else undefined: a renderer ignores what it does not know, also a finding of an… | `packages/agent-factory/src/pi/cards-tui.ts:38-48` |
| [`cardLines`](#interface-cardLines) | function | ×0 | ×0 | The readable card as lines, none wider than `width`. | `packages/agent-factory/src/pi/cards-tui.ts:114-212` |
| [`contentText`](#interface-contentText) | function | ×0 | ×0 | The text of a message's or tool result's content. | `packages/agent-factory/src/pi/cards-tui.ts:56-63` |
| [`detailsCard`](#interface-detailsCard) | function | ×0 | ×0 | The card of a message's or tool result's `details` (`{key, card}` or `{result, card}`). | `packages/agent-factory/src/pi/cards-tui.ts:51-53` |

<a id="interface-NOTICE_TYPE"></a>

**`NOTICE_TYPE`** · `packages/agent-factory/src/pi/cards-tui.ts:271` · constant · ×2 files · ×6 uses

```ts
export const NOTICE_TYPE
```

The custom type of a factory notice: its hidden message to the model and its entry in the transcript.

<a id="interface-CardSwitch"></a>

**`CardSwitch`** · `packages/agent-factory/src/pi/cards-tui.ts:27-29` · interface · ×1 files · ×1 uses

```ts
export interface CardSwitch
```

The session's switch: `agentText` shows the agent's text in place of every card.

<a id="interface-factoryToolRenderers"></a>

**`factoryToolRenderers`** · `packages/agent-factory/src/pi/cards-tui.ts:250-268` · function · ×1 files · ×1 uses

```ts
export function factoryToolRenderers(view: CardSwitch)
```

The `factory` tool's `renderCall` and `renderResult`.

<a id="interface-registerCardRenderers"></a>

**`registerCardRenderers`** · `packages/agent-factory/src/pi/cards-tui.ts:280-304` · function · ×1 files · ×1 uses

```ts
export function registerCardRenderers(pi: ExtensionAPI, view: CardSwitch = { agentText: false }): CardSwitch
```

The notice and `brainstorm-diff` renderers and the Alt+V switch; answers the switch the `factory` tool's renderers share.
A notice's message renderer draws the notices from before their entries, which were shown messages.

<a id="interface-CARD_SWITCH_KEY"></a>

**`CARD_SWITCH_KEY`** · `packages/agent-factory/src/pi/cards-tui.ts:18` · constant · ×0 files · ×0 uses

```ts
export const CARD_SWITCH_KEY
```

The key that toggles every card between readable and the agent's text.

<a id="interface-CardComponent"></a>

**`CardComponent`** · `packages/agent-factory/src/pi/cards-tui.ts:221-247` · class · ×0 files · ×0 uses

```ts
export class CardComponent implements Component
```

One card, readable or the agent's text as the switch says at render time; `pad` columns on both sides.

<a id="interface-CardRenderOptions"></a>

**`CardRenderOptions`** · `packages/agent-factory/src/pi/cards-tui.ts:31-35` · interface · ×0 files · ×0 uses

```ts
export interface CardRenderOptions
```

<a id="interface-CardTheme"></a>

**`CardTheme`** · `packages/agent-factory/src/pi/cards-tui.ts:24` · type · ×0 files · ×0 uses

```ts
export type CardTheme
```

<a id="interface-FACTORY_ICON"></a>

**`FACTORY_ICON`** · `packages/agent-factory/src/pi/cards-tui.ts:16` · constant · ×0 files · ×0 uses

```ts
export const FACTORY_ICON
```

The factory's icon, on every card and every `factory` tool call.

<a id="interface-agentTextLines"></a>

**`agentTextLines`** · `packages/agent-factory/src/pi/cards-tui.ts:215-218` · function · ×0 files · ×0 uses

```ts
export function agentTextLines(text: string, theme: CardTheme, width: number): string[]
```

The agent's text of a card, as the agent has it in context.

<a id="interface-asCard"></a>

**`asCard`** · `packages/agent-factory/src/pi/cards-tui.ts:38-48` · function · ×0 files · ×0 uses

```ts
export function asCard(value: unknown): FactoryCard | undefined
```

A `FactoryCard` of version 1 in `value`, else undefined: a renderer ignores what it does not know, also a finding of an unknown severity.

<a id="interface-cardLines"></a>

**`cardLines`** · `packages/agent-factory/src/pi/cards-tui.ts:114-212` · function · ×0 files · ×0 uses

```ts
export function cardLines(card: FactoryCard, options: CardRenderOptions, theme: CardTheme, width: number): string[]
```

The readable card as lines, none wider than `width`.

<a id="interface-contentText"></a>

**`contentText`** · `packages/agent-factory/src/pi/cards-tui.ts:56-63` · function · ×0 files · ×0 uses

```ts
export function contentText(content: unknown): string
```

The text of a message's or tool result's content.

<a id="interface-detailsCard"></a>

**`detailsCard`** · `packages/agent-factory/src/pi/cards-tui.ts:51-53` · function · ×0 files · ×0 uses

```ts
export function detailsCard(details: unknown): FactoryCard | undefined
```

The card of a message's or tool result's `details` (`{key, card}` or `{result, card}`).
