# `packages/agent-factory/src/actions/notifier.ts`

Delivery of notifications into the Pi session that started a task or declared a wave, and into every supervisor session…

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](factory-call.ts.md)
- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/scripts/measure-looks.ts`](../../scripts/measure-looks.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](thread-supervisors.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`startNotifier`](#interface-startNotifier) | function | ×3 | ×3 |  | `packages/agent-factory/src/actions/notifier.ts:92-332` |
| [`Notifier`](#interface-Notifier) | interface | ×2 | ×2 |  | `packages/agent-factory/src/actions/notifier.ts:67-75` |
| [`NotifierOptions`](#interface-NotifierOptions) | interface | ×1 | ×4 |  | `packages/agent-factory/src/actions/notifier.ts:40-65` |

<a id="interface-startNotifier"></a>

**`startNotifier`** · `packages/agent-factory/src/actions/notifier.ts:92-332` · function · ×3 files · ×3 uses

```ts
export function startNotifier(options: NotifierOptions): Notifier
```

<a id="interface-Notifier"></a>

**`Notifier`** · `packages/agent-factory/src/actions/notifier.ts:67-75` · interface · ×2 files · ×2 uses

```ts
export interface Notifier
```

<a id="interface-NotifierOptions"></a>

**`NotifierOptions`** · `packages/agent-factory/src/actions/notifier.ts:40-65` · interface · ×1 files · ×4 uses

```ts
export interface NotifierOptions
```
