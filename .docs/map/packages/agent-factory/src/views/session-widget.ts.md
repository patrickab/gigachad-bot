# `packages/agent-factory/src/views/session-widget.ts`

Lays out the factory panel above the Pi editor: tree of work, agents table, clicks, sorting and scrolling.

It turns the ready-made factory tree and agents table into painted text lines with click ranges, and computes the panel's next state after a click, wheel or drag. It also counts the notices in the session that still wait for the user's ruling. The Pi extension supplies the colours, the animation frame and the stored state.

Consumes:
- The factory tree and agents table as built by the shared view model: no row is built here
- The session branch's entries: `factory-notice` messages and `factory` tool results with their cards

Provides:
- Lines no wider than the canvas, each with what a click on a column does and whether it needs animation
- The number of cards to rule on: per subject the latest attention notice that no later notice replaced and no decision card answered
- State transitions for depth, open rows, sort, height and scroll

Invariants:
- Pure: no I/O, no colours, and the animation frame is passed in
- Width is counted per code point: every character the widget draws itself must be one column wide
- Overlapping click ranges: the first that holds the column wins, so a segment's own click precedes the line's

State:
- None here: the surface keeps one widget state per Pi session

Facts:
- A quiet contract, reviewer note or fix-task notice of a wave must not clear its open ruling: these side events are matched by the third part of the notice key
- The toggled set holds rows whose open state differs from the default, so it is emptied when the depth changes
- Pi sets no height for the panel, so the window over the lines is cut here; the header line always stays
- The panel draws nothing when tree and table are empty and no ruling waits

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](view-rows.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MIN_WIDGET_LINES`](#interface-MIN_WIDGET_LINES) | constant | ×1 | ×1 | The header line and one more. | `packages/agent-factory/src/views/session-widget.ts:522` |
| [`SPINNER_FRAME_MS`](#interface-SPINNER_FRAME_MS) | constant | ×1 | ×2 | Milliseconds a frame of `SPINNER` stays. | `packages/agent-factory/src/views/session-widget.ts:92` |
| [`WidgetCanvas`](#interface-WidgetCanvas) | interface | ×1 | ×1 |  | `packages/agent-factory/src/views/session-widget.ts:147-152` |
| [`WidgetLine`](#interface-WidgetLine) | interface | ×1 | ×1 |  | `packages/agent-factory/src/views/session-widget.ts:133-140` |
| [`WidgetState`](#interface-WidgetState) | interface | ×1 | ×1 | What the user set by mouse; the surface keeps one per Pi session. | `packages/agent-factory/src/views/session-widget.ts:110-119` |
| [`WidgetTone`](#interface-WidgetTone) | type | ×1 | ×1 |  | `packages/agent-factory/src/views/session-widget.ts:22` |
| [`WidgetView`](#interface-WidgetView) | interface | ×1 | ×2 |  | `packages/agent-factory/src/views/session-widget.ts:141-146` |
| [`cardsToRule`](#interface-cardsToRule) | function | ×1 | ×2 | The count of a session branch's cards waiting for a ruling: per subject the latest `factory-notice`, when its card's… | `packages/agent-factory/src/views/session-widget.ts:42-62` |
| [`clicked`](#interface-clicked) | function | ×1 | ×2 | The state after `click`; `detail` leaves it as it is. | `packages/agent-factory/src/views/session-widget.ts:157-173` |
| [`dragged`](#interface-dragged) | function | ×1 | ×1 | The state while the upper edge is dragged to the screen row `screenY`; `from` is where the button went down. | `packages/agent-factory/src/views/session-widget.ts:544-547` |
| [`initialWidgetState`](#interface-initialWidgetState) | function | ×1 | ×2 | Depth `default`, nothing toggled, sorted by `started` ascending, height null, scroll 0. | `packages/agent-factory/src/views/session-widget.ts:122-124` |
| [`scrolled`](#interface-scrolled) | function | ×1 | ×1 | The state after the wheel moved `delta` lines over `total` lines. | `packages/agent-factory/src/views/session-widget.ts:537-541` |
| [`widgetLines`](#interface-widgetLines) | function | ×1 | ×1 | Every line of the widget, top to bottom. None when every group and the table have no rows and `rulings` is 0. | `packages/agent-factory/src/views/session-widget.ts:361-433` |
| [`windowed`](#interface-windowed) | function | ×1 | ×1 | The lines drawn: all when `height` is null or holds them; else the first line, then `height - 1` lines from `1 +… | `packages/agent-factory/src/views/session-widget.ts:530-534` |
| [`AGENTS_ROW`](#interface-AGENTS_ROW) | constant | ×0 | ×0 | The id of the `Agents` section's row in `WidgetState.toggled`. | `packages/agent-factory/src/views/session-widget.ts:101` |
| [`AGENT_COLUMNS`](#interface-AGENT_COLUMNS) | constant | ×0 | ×0 | The agents table's columns in the order drawn. The one home of this enumeration. | `packages/agent-factory/src/views/session-widget.ts:98` |
| [`AgentColumn`](#interface-AgentColumn) | type | ×0 | ×0 |  | `packages/agent-factory/src/views/session-widget.ts:99` |
| [`WidgetClick`](#interface-WidgetClick) | type | ×0 | ×0 |  | `packages/agent-factory/src/views/session-widget.ts:126-131` |
| [`WidgetDepth`](#interface-WidgetDepth) | type | ×0 | ×0 |  | `packages/agent-factory/src/views/session-widget.ts:24` |
| [`columnTitle`](#interface-columnTitle) | constant | ×0 | ×0 | The head text of a column: `cacheHit` reads `cache`. | `packages/agent-factory/src/views/session-widget.ts:245` |

<a id="interface-MIN_WIDGET_LINES"></a>

**`MIN_WIDGET_LINES`** · `packages/agent-factory/src/views/session-widget.ts:522` · constant · ×1 files · ×1 uses

```ts
export const MIN_WIDGET_LINES
```

The header line and one more.

<a id="interface-SPINNER_FRAME_MS"></a>

**`SPINNER_FRAME_MS`** · `packages/agent-factory/src/views/session-widget.ts:92` · constant · ×1 files · ×2 uses

```ts
export const SPINNER_FRAME_MS
```

Milliseconds a frame of `SPINNER` stays.

<a id="interface-WidgetCanvas"></a>

**`WidgetCanvas`** · `packages/agent-factory/src/views/session-widget.ts:147-152` · interface · ×1 files · ×1 uses

```ts
export interface WidgetCanvas
```

<a id="interface-WidgetLine"></a>

**`WidgetLine`** · `packages/agent-factory/src/views/session-widget.ts:133-140` · interface · ×1 files · ×1 uses

```ts
export interface WidgetLine
```

<a id="interface-WidgetState"></a>

**`WidgetState`** · `packages/agent-factory/src/views/session-widget.ts:110-119` · interface · ×1 files · ×1 uses

```ts
export interface WidgetState
```

What the user set by mouse; the surface keeps one per Pi session.

<a id="interface-WidgetTone"></a>

**`WidgetTone`** · `packages/agent-factory/src/views/session-widget.ts:22` · type · ×1 files · ×1 uses

```ts
export type WidgetTone
```

<a id="interface-WidgetView"></a>

**`WidgetView`** · `packages/agent-factory/src/views/session-widget.ts:141-146` · interface · ×1 files · ×2 uses

```ts
export interface WidgetView
```

<a id="interface-cardsToRule"></a>

**`cardsToRule`** · `packages/agent-factory/src/views/session-widget.ts:42-62` · function · ×1 files · ×2 uses

```ts
export function cardsToRule(branch: Iterable<unknown>): number
```

The count of a session branch's cards waiting for a ruling: per subject the latest `factory-notice`, when its card's
tone is `attention` (a quiet contract, reviewer note or fix-task notice replaces none) and no `factory` tool result after it carries a decision card that answers that subject.

<a id="interface-clicked"></a>

**`clicked`** · `packages/agent-factory/src/views/session-widget.ts:157-173` · function · ×1 files · ×2 uses

```ts
export function clicked(state: WidgetState, click: WidgetClick): WidgetState
```

The state after `click`; `detail` leaves it as it is.

<a id="interface-dragged"></a>

**`dragged`** · `packages/agent-factory/src/views/session-widget.ts:544-547` · function · ×1 files · ×1 uses

```ts
export function dragged(state: WidgetState, from: { lines: number; screenY: number }, screenY: number, maxLines: number): WidgetState
```

The state while the upper edge is dragged to the screen row `screenY`; `from` is where the button went down.

<a id="interface-initialWidgetState"></a>

**`initialWidgetState`** · `packages/agent-factory/src/views/session-widget.ts:122-124` · function · ×1 files · ×2 uses

```ts
export function initialWidgetState(): WidgetState
```

Depth `default`, nothing toggled, sorted by `started` ascending, height null, scroll 0.

<a id="interface-scrolled"></a>

**`scrolled`** · `packages/agent-factory/src/views/session-widget.ts:537-541` · function · ×1 files · ×1 uses

```ts
export function scrolled(state: WidgetState, delta: number, total: number): WidgetState
```

The state after the wheel moved `delta` lines over `total` lines.

<a id="interface-widgetLines"></a>

**`widgetLines`** · `packages/agent-factory/src/views/session-widget.ts:361-433` · function · ×1 files · ×1 uses

```ts
export function widgetLines(view: WidgetView, state: WidgetState, canvas: WidgetCanvas): WidgetLine[]
```

Every line of the widget, top to bottom. None when every group and the table have no rows and `rulings` is 0.

<a id="interface-windowed"></a>

**`windowed`** · `packages/agent-factory/src/views/session-widget.ts:530-534` · function · ×1 files · ×1 uses

```ts
export function windowed(lines: readonly WidgetLine[], state: Pick<WidgetState, "height" | "scroll">): WidgetLine[]
```

The lines drawn: all when `height` is null or holds them; else the first line, then `height - 1` lines from `1 + scroll` on.

<a id="interface-AGENTS_ROW"></a>

**`AGENTS_ROW`** · `packages/agent-factory/src/views/session-widget.ts:101` · constant · ×0 files · ×0 uses

```ts
export const AGENTS_ROW
```

The id of the `Agents` section's row in `WidgetState.toggled`.

<a id="interface-AGENT_COLUMNS"></a>

**`AGENT_COLUMNS`** · `packages/agent-factory/src/views/session-widget.ts:98` · constant · ×0 files · ×0 uses

```ts
export const AGENT_COLUMNS
```

The agents table's columns in the order drawn. The one home of this enumeration.

<a id="interface-AgentColumn"></a>

**`AgentColumn`** · `packages/agent-factory/src/views/session-widget.ts:99` · type · ×0 files · ×0 uses

```ts
export type AgentColumn
```

<a id="interface-WidgetClick"></a>

**`WidgetClick`** · `packages/agent-factory/src/views/session-widget.ts:126-131` · type · ×0 files · ×0 uses

```ts
export type WidgetClick
```

<a id="interface-WidgetDepth"></a>

**`WidgetDepth`** · `packages/agent-factory/src/views/session-widget.ts:24` · type · ×0 files · ×0 uses

```ts
export type WidgetDepth
```

<a id="interface-columnTitle"></a>

**`columnTitle`** · `packages/agent-factory/src/views/session-widget.ts:245` · constant · ×0 files · ×0 uses

```ts
export const columnTitle
```

The head text of a column: `cacheHit` reads `cache`.
