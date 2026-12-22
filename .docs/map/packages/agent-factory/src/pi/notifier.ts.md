# `packages/agent-factory/src/pi/notifier.ts`

Delivery of notifications into the Pi session that started a task or declared a wave, and into every supervisor session…

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/thread-supervisors.ts`](thread-supervisors.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startNotifier`](#interface-startNotifier) | function | ×3 | ×3 |  | `packages/agent-factory/src/pi/notifier.ts:58-221` |
| [`Notifier`](#interface-Notifier) | interface | ×2 | ×2 |  | `packages/agent-factory/src/pi/notifier.ts:43-47` |
| [`NotifierOptions`](#interface-NotifierOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pi/notifier.ts:25-41` |

<a id="interface-startNotifier"></a>

**`startNotifier`** · `packages/agent-factory/src/pi/notifier.ts:58-221` · function · ×3 files · ×3 uses

```ts
export function startNotifier(options: NotifierOptions): Notifier
```

<a id="interface-Notifier"></a>

**`Notifier`** · `packages/agent-factory/src/pi/notifier.ts:43-47` · interface · ×2 files · ×2 uses

```ts
export interface Notifier
```

<a id="interface-NotifierOptions"></a>

**`NotifierOptions`** · `packages/agent-factory/src/pi/notifier.ts:25-41` · interface · ×0 files · ×0 uses

```ts
export interface NotifierOptions
```
