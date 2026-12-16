# `src/frontend/features/pi/btw.ts`

The `/btw` side questions of the user's Pi extension `btw` (`~/.pi/agent/extensions/btw/`, README "Contract with…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imported by

- [`src/frontend/features/pi/BtwPanel.tsx`](BtwPanel.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BtwThread`](#interface-BtwThread) | interface | ×2 | ×3 |  | `src/frontend/features/pi/btw.ts:10-18` |
| [`isBtwCommand`](#interface-isBtwCommand) | function | ×2 | ×2 |  | `src/frontend/features/pi/btw.ts:25-27` |
| [`BTW_WIDGET_KEY`](#interface-BTW_WIDGET_KEY) | constant | ×1 | ×1 |  | `src/frontend/features/pi/btw.ts:20` |
| [`parseBtwWidget`](#interface-parseBtwWidget) | function | ×1 | ×1 | The threads a `setWidget` record for `btw_state` carries: none without `widgetLines` (widget cleared), null for an… | `src/frontend/features/pi/btw.ts:45-55` |
| [`BtwFollowUp`](#interface-BtwFollowUp) | interface | ×0 | ×0 |  | `src/frontend/features/pi/btw.ts:8` |
| [`BtwStatus`](#interface-BtwStatus) | type | ×0 | ×0 |  | `src/frontend/features/pi/btw.ts:6` |

<a id="interface-BtwThread"></a>

**`BtwThread`** · `src/frontend/features/pi/btw.ts:10-18` · interface · ×2 files · ×3 uses

```ts
export interface BtwThread
```

<a id="interface-isBtwCommand"></a>

**`isBtwCommand`** · `src/frontend/features/pi/btw.ts:25-27` · function · ×2 files · ×2 uses

```ts
export function isBtwCommand(text: string): boolean
```

<a id="interface-BTW_WIDGET_KEY"></a>

**`BTW_WIDGET_KEY`** · `src/frontend/features/pi/btw.ts:20` · constant · ×1 files · ×1 uses

```ts
export const BTW_WIDGET_KEY
```

<a id="interface-parseBtwWidget"></a>

**`parseBtwWidget`** · `src/frontend/features/pi/btw.ts:45-55` · function · ×1 files · ×1 uses

```ts
export function parseBtwWidget(record: { widgetLines?: unknown; [field: string]: unknown }): BtwThread[] | null
```

The threads a `setWidget` record for `btw_state` carries: none without `widgetLines` (widget cleared), null for an
unknown version or a malformed line (keep what is shown).

<a id="interface-BtwFollowUp"></a>

**`BtwFollowUp`** · `src/frontend/features/pi/btw.ts:8` · interface · ×0 files · ×0 uses

```ts
export interface BtwFollowUp
```

<a id="interface-BtwStatus"></a>

**`BtwStatus`** · `src/frontend/features/pi/btw.ts:6` · type · ×0 files · ×0 uses

```ts
export type BtwStatus
```
