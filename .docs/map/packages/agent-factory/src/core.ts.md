# `packages/agent-factory/src/core.ts`

The factory's public programming interface: the package's main export, for running factory actions from code.

It holds no logic. It publishes the action table, the function that runs an action, the error type and some of the types callers read, so callers do not depend on where the factory keeps them.

Consumes:
- The action table and dispatcher, assembled by the action namespace modules

Provides:
- A stable import point for running any action with plain JSON in and out
- The coded error every failed action is reported with

Invariants:
- It only re-exports: behaviour changes belong in the modules behind it

Facts:
- Imports resolve from the checkout's `node_modules`, so the checkout needs its dependencies installed
- `factory --core-path` prints this file's path from a file name fixed in cli.ts, so moving it needs that line changed too

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](actions/action.ts.md)
- [`packages/agent-factory/src/actions/namespaces.ts`](actions/namespaces.ts.md)
- [`packages/agent-factory/src/answers.ts`](answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](base/util.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](task/task-views.ts.md)

## Imported by

- [`packages/agent-factory/scripts/waves-list-sample.ts`](../scripts/waves-list-sample.ts.md)
- [`packages/agent-factory/src/cli.ts`](cli.ts.md)
- [`packages/agent-factory/src/pi/notifier.ts`](pi/notifier.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](pi/tool.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](task/core-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](wave/wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callAction`](actions/namespaces.ts.md#interface-callAction) | re-export | ×4 | ×8 | from packages/agent-factory/src/actions/namespaces.ts | `packages/agent-factory/src/core.ts:6` |
| [`ActionResult`](actions/namespaces.ts.md#interface-ActionResult) | re-export | ×2 | ×3 | from packages/agent-factory/src/actions/namespaces.ts | `packages/agent-factory/src/core.ts:6` |
| [`FactoryError`](base/util.ts.md#interface-FactoryError) | re-export | ×2 | ×10 | from packages/agent-factory/src/base/util.ts | `packages/agent-factory/src/core.ts:7` |
| [`ACTIONS`](actions/namespaces.ts.md#interface-ACTIONS) | re-export | ×1 | ×6 | from packages/agent-factory/src/actions/namespaces.ts | `packages/agent-factory/src/core.ts:6` |
| [`ActionName`](actions/namespaces.ts.md#interface-ActionName) | re-export | ×1 | ×1 | from packages/agent-factory/src/actions/namespaces.ts | `packages/agent-factory/src/core.ts:6` |
| [`TaskView`](task/task-views.ts.md#interface-TaskView) | re-export | ×1 | ×2 | from packages/agent-factory/src/task/task-views.ts | `packages/agent-factory/src/core.ts:9` |
| [`ActionSpec`](actions/action.ts.md#interface-ActionSpec) | re-export | ×0 | ×0 | from packages/agent-factory/src/actions/action.ts | `packages/agent-factory/src/core.ts:8` |
| [`CallOptions`](actions/namespaces.ts.md#interface-CallOptions) | re-export | ×0 | ×0 | from packages/agent-factory/src/actions/namespaces.ts | `packages/agent-factory/src/core.ts:6` |
| [`FactoryErrorCode`](base/util.ts.md#interface-FactoryErrorCode) | re-export | ×0 | ×0 | from packages/agent-factory/src/base/util.ts | `packages/agent-factory/src/core.ts:7` |
| [`FactoryErrorDetail`](base/util.ts.md#interface-FactoryErrorDetail) | re-export | ×0 | ×0 | from packages/agent-factory/src/base/util.ts | `packages/agent-factory/src/core.ts:7` |
| [`OrchestratorView`](answers.ts.md#interface-OrchestratorView) | re-export | ×0 | ×0 | from packages/agent-factory/src/answers.ts | `packages/agent-factory/src/core.ts:10` |
| [`TaskActionName`](task/task-views.ts.md#interface-TaskActionName) | re-export | ×0 | ×0 | from packages/agent-factory/src/task/task-views.ts | `packages/agent-factory/src/core.ts:9` |
| [`TimelineEntry`](task/task-views.ts.md#interface-TimelineEntry) | re-export | ×0 | ×0 | from packages/agent-factory/src/task/task-views.ts | `packages/agent-factory/src/core.ts:9` |
| [`TimelineKind`](task/task-views.ts.md#interface-TimelineKind) | re-export | ×0 | ×0 | from packages/agent-factory/src/task/task-views.ts | `packages/agent-factory/src/core.ts:9` |

<a id="interface-callAction"></a>

**`callAction`** · `packages/agent-factory/src/core.ts:6` · re-export · ×4 files · ×8 uses

Defined in [`packages/agent-factory/src/actions/namespaces.ts`](actions/namespaces.ts.md#interface-callAction)

<a id="interface-ActionResult"></a>

**`ActionResult`** · `packages/agent-factory/src/core.ts:6` · re-export · ×2 files · ×3 uses

Defined in [`packages/agent-factory/src/actions/namespaces.ts`](actions/namespaces.ts.md#interface-ActionResult)

<a id="interface-FactoryError"></a>

**`FactoryError`** · `packages/agent-factory/src/core.ts:7` · re-export · ×2 files · ×10 uses

Defined in [`packages/agent-factory/src/base/util.ts`](base/util.ts.md#interface-FactoryError)

<a id="interface-ACTIONS"></a>

**`ACTIONS`** · `packages/agent-factory/src/core.ts:6` · re-export · ×1 files · ×6 uses

Defined in [`packages/agent-factory/src/actions/namespaces.ts`](actions/namespaces.ts.md#interface-ACTIONS)

<a id="interface-ActionName"></a>

**`ActionName`** · `packages/agent-factory/src/core.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/actions/namespaces.ts`](actions/namespaces.ts.md#interface-ActionName)

<a id="interface-TaskView"></a>

**`TaskView`** · `packages/agent-factory/src/core.ts:9` · re-export · ×1 files · ×2 uses

Defined in [`packages/agent-factory/src/task/task-views.ts`](task/task-views.ts.md#interface-TaskView)

<a id="interface-ActionSpec"></a>

**`ActionSpec`** · `packages/agent-factory/src/core.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/actions/action.ts`](actions/action.ts.md#interface-ActionSpec)

<a id="interface-CallOptions"></a>

**`CallOptions`** · `packages/agent-factory/src/core.ts:6` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/actions/namespaces.ts`](actions/namespaces.ts.md#interface-CallOptions)

<a id="interface-FactoryErrorCode"></a>

**`FactoryErrorCode`** · `packages/agent-factory/src/core.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/base/util.ts`](base/util.ts.md#interface-FactoryErrorCode)

<a id="interface-FactoryErrorDetail"></a>

**`FactoryErrorDetail`** · `packages/agent-factory/src/core.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/base/util.ts`](base/util.ts.md#interface-FactoryErrorDetail)

<a id="interface-OrchestratorView"></a>

**`OrchestratorView`** · `packages/agent-factory/src/core.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/answers.ts`](answers.ts.md#interface-OrchestratorView)

<a id="interface-TaskActionName"></a>

**`TaskActionName`** · `packages/agent-factory/src/core.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/task/task-views.ts`](task/task-views.ts.md#interface-TaskActionName)

<a id="interface-TimelineEntry"></a>

**`TimelineEntry`** · `packages/agent-factory/src/core.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/task/task-views.ts`](task/task-views.ts.md#interface-TimelineEntry)

<a id="interface-TimelineKind"></a>

**`TimelineKind`** · `packages/agent-factory/src/core.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/task/task-views.ts`](task/task-views.ts.md#interface-TimelineKind)
