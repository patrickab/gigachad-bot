# `packages/agent-factory/src/pi/task-detail-tui.ts`

The scrolling terminal window that shows one task, orchestrator, reviewer or architect in detail

The waves widget has room for one line per item. A click on a row, or `/factory show`, opens this window over the terminal with everything known about it, and lets the user step to the neighbouring rows.

Consumes:
- Existing read actions of the factory through the CLI child, and the architect's log

Provides:
- The detail window, resolved once the user closes it
- The reading of what `/factory show <text>` names

Facts:
- Scrolling is the reverse of vi: `j` goes up and `k` goes down
- The first item loads before the window opens, so its failure reaches the caller; a failure while stepping only notifies and keeps the current item
- Stepping works only when the opened item is among the rows passed in, so `/factory show` has none
- An orchestrator without a wave id is shown only when exactly one exists among the open waves

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/views/task-detail.ts`](../views/task-detail.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DetailTarget`](#interface-DetailTarget) | type | ×1 | ×1 | What a detail window shows. `name`: the name of the row that opened it, in full; absent when no row did (`/factory… | `packages/agent-factory/src/pi/task-detail-tui.ts:26` |
| [`detailTarget`](#interface-detailTarget) | function | ×0 | ×0 | The target `/factory show &lt;text>` names: `&lt;task id>`, `orchestrator [wave id]`, `reviewer &lt;wave id>`, `architect &lt;plan… | `packages/agent-factory/src/pi/task-detail-tui.ts:33-38` |
| [`showDetail`](#interface-showDetail) | function | ×0 | ×0 | Shows `target`; h and l step through `targets` (the rows the widget draws that have a detail, in their order). Resolves… | `packages/agent-factory/src/pi/task-detail-tui.ts:98-156` |

<a id="interface-DetailTarget"></a>

**`DetailTarget`** · `packages/agent-factory/src/pi/task-detail-tui.ts:26` · type · ×1 files · ×1 uses

```ts
export type DetailTarget
```

What a detail window shows. `name`: the name of the row that opened it, in full; absent when no row did (`/factory show`).

<a id="interface-detailTarget"></a>

**`detailTarget`** · `packages/agent-factory/src/pi/task-detail-tui.ts:33-38` · function · ×0 files · ×0 uses

```ts
export function detailTarget(text: string): DetailTarget
```

The target `/factory show <text>` names: `<task id>`, `orchestrator [wave id]`, `reviewer <wave id>`, `architect <plan store>`.

<a id="interface-showDetail"></a>

**`showDetail`** · `packages/agent-factory/src/pi/task-detail-tui.ts:98-156` · function · ×0 files · ×0 uses

```ts
export async function showDetail(ctx: ExtensionContext, target: DetailTarget, targets: readonly DetailTarget[] = []): Promise<void>
```

Shows `target`; h and l step through `targets` (the rows the widget draws that have a detail, in their order). Resolves once the window is closed.
