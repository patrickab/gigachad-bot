# `packages/agent-factory/src/pi/task-detail-tui.ts`

A detail over the terminal UI, in a framed window that scrolls: a task (`taskDetail`), a wave's orchestrator…

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/views/task-detail.ts`](../views/task-detail.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DetailTarget`](#interface-DetailTarget) | type | ×1 | ×1 | What a detail window shows. `name`: the name of the row that opened it, in full; absent when no row did (`/factory… | `packages/agent-factory/src/pi/task-detail-tui.ts:25` |
| [`detailTarget`](#interface-detailTarget) | function | ×1 | ×1 | The target `/factory show &lt;text>` names: `&lt;task id>`, `orchestrator [wave id]`, `reviewer &lt;wave id>`, `architect &lt;plan… | `packages/agent-factory/src/pi/task-detail-tui.ts:32-37` |
| [`showDetail`](#interface-showDetail) | function | ×1 | ×2 | Shows `target`; h and l step through `targets` (the rows the widget draws that have a detail, in their order). Resolves… | `packages/agent-factory/src/pi/task-detail-tui.ts:97-155` |

<a id="interface-DetailTarget"></a>

**`DetailTarget`** · `packages/agent-factory/src/pi/task-detail-tui.ts:25` · type · ×1 files · ×1 uses

```ts
export type DetailTarget
```

What a detail window shows. `name`: the name of the row that opened it, in full; absent when no row did (`/factory show`).

<a id="interface-detailTarget"></a>

**`detailTarget`** · `packages/agent-factory/src/pi/task-detail-tui.ts:32-37` · function · ×1 files · ×1 uses

```ts
export function detailTarget(text: string): DetailTarget
```

The target `/factory show <text>` names: `<task id>`, `orchestrator [wave id]`, `reviewer <wave id>`, `architect <plan store>`.

<a id="interface-showDetail"></a>

**`showDetail`** · `packages/agent-factory/src/pi/task-detail-tui.ts:97-155` · function · ×1 files · ×2 uses

```ts
export async function showDetail(ctx: ExtensionContext, target: DetailTarget, targets: readonly DetailTarget[] = []): Promise<void>
```

Shows `target`; h and l step through `targets` (the rows the widget draws that have a detail, in their order). Resolves once the window is closed.
