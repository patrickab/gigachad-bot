# `packages/agent-factory/src/core.ts`

The factory core as one module: the package's main export, for running factory actions from code in the same process.

It holds no logic. It publishes the action table, the function that runs an action, the error type and some of the types callers read, so callers do not depend on where the factory keeps them. Other programs call the `factory` command instead and import only the published answers.

Consumes:
- The action table and dispatcher of `actions/namespaces.ts`

Provides:
- A stable import point for running any action with plain JSON in and out
- The coded error every failed action is reported with

Invariants:
- It only re-exports: behaviour changes belong in the modules behind it

Facts:
- Importing it loads every action module; the CLI takes `callAction` from `actions/action-loading.ts` instead, which loads the called action's namespace
- Imports resolve from the checkout's `node_modules`, so the checkout needs its dependencies installed
- `factory --core-path` prints this file's path from a file name fixed in cli.ts, so moving it needs that line changed too

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](actions/action.ts.md)
- [`packages/agent-factory/src/actions/namespaces.ts`](actions/namespaces.ts.md)
- [`packages/agent-factory/src/answers.ts`](answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-test-kit.ts`](actions/actions-test-kit.ts.md)
- [`packages/agent-factory/src/cli.ts`](cli.ts.md)
- [`packages/agent-factory/src/plan/plan-test-kit.ts`](plan/plan-test-kit.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](wave/in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](wave/wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callAction`](actions/namespaces.ts.md#interface-callAction) | re-export | ×5 | ×10 | from packages/agent-factory/src/actions/namespaces.ts | `packages/agent-factory/src/core.ts:8` |
| [`ACTIONS`](actions/namespaces.ts.md#interface-ACTIONS) | re-export | ×0 | ×0 | from packages/agent-factory/src/actions/namespaces.ts | `packages/agent-factory/src/core.ts:8` |
| [`ActionName`](actions/namespaces.ts.md#interface-ActionName) | re-export | ×0 | ×0 | from packages/agent-factory/src/actions/namespaces.ts | `packages/agent-factory/src/core.ts:8` |
| [`ActionResult`](actions/namespaces.ts.md#interface-ActionResult) | re-export | ×0 | ×0 | from packages/agent-factory/src/actions/namespaces.ts | `packages/agent-factory/src/core.ts:8` |
| [`ActionSpec`](actions/action.ts.md#interface-ActionSpec) | re-export | ×0 | ×0 | from packages/agent-factory/src/actions/action.ts | `packages/agent-factory/src/core.ts:10` |
| [`CallOptions`](actions/action-loading.ts.md#interface-CallOptions) | re-export | ×0 | ×0 | from packages/agent-factory/src/actions/action-loading.ts | `packages/agent-factory/src/core.ts:8` |
| [`FactoryError`](base/util.ts.md#interface-FactoryError) | re-export | ×0 | ×0 | from packages/agent-factory/src/base/util.ts | `packages/agent-factory/src/core.ts:9` |
| [`FactoryErrorCode`](base/util.ts.md#interface-FactoryErrorCode) | re-export | ×0 | ×0 | from packages/agent-factory/src/base/util.ts | `packages/agent-factory/src/core.ts:9` |
| [`FactoryErrorDetail`](base/util.ts.md#interface-FactoryErrorDetail) | re-export | ×0 | ×0 | from packages/agent-factory/src/base/util.ts | `packages/agent-factory/src/core.ts:9` |
| [`OrchestratorView`](answers.ts.md#interface-OrchestratorView) | re-export | ×0 | ×0 | from packages/agent-factory/src/answers.ts | `packages/agent-factory/src/core.ts:11` |
| [`TaskActionName`](answers.ts.md#interface-TaskActionName) | re-export | ×0 | ×0 | from packages/agent-factory/src/answers.ts | `packages/agent-factory/src/core.ts:11` |
| [`TaskView`](answers.ts.md#interface-TaskView) | re-export | ×0 | ×0 | from packages/agent-factory/src/answers.ts | `packages/agent-factory/src/core.ts:11` |
| [`TimelineEntry`](answers.ts.md#interface-TimelineEntry) | re-export | ×0 | ×0 | from packages/agent-factory/src/answers.ts | `packages/agent-factory/src/core.ts:11` |
| [`TimelineKind`](answers.ts.md#interface-TimelineKind) | re-export | ×0 | ×0 | from packages/agent-factory/src/answers.ts | `packages/agent-factory/src/core.ts:11` |

<a id="interface-callAction"></a>

**`callAction`** · `packages/agent-factory/src/core.ts:8` · re-export · ×5 files · ×10 uses

Defined in [`packages/agent-factory/src/actions/namespaces.ts`](actions/namespaces.ts.md#interface-callAction)

<a id="interface-ACTIONS"></a>

**`ACTIONS`** · `packages/agent-factory/src/core.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/actions/namespaces.ts`](actions/namespaces.ts.md#interface-ACTIONS)

<a id="interface-ActionName"></a>

**`ActionName`** · `packages/agent-factory/src/core.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/actions/namespaces.ts`](actions/namespaces.ts.md#interface-ActionName)

<a id="interface-ActionResult"></a>

**`ActionResult`** · `packages/agent-factory/src/core.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/actions/namespaces.ts`](actions/namespaces.ts.md#interface-ActionResult)

<a id="interface-ActionSpec"></a>

**`ActionSpec`** · `packages/agent-factory/src/core.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/actions/action.ts`](actions/action.ts.md#interface-ActionSpec)

<a id="interface-CallOptions"></a>

**`CallOptions`** · `packages/agent-factory/src/core.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/actions/action-loading.ts`](actions/action-loading.ts.md#interface-CallOptions)

<a id="interface-FactoryError"></a>

**`FactoryError`** · `packages/agent-factory/src/core.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/base/util.ts`](base/util.ts.md#interface-FactoryError)

<a id="interface-FactoryErrorCode"></a>

**`FactoryErrorCode`** · `packages/agent-factory/src/core.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/base/util.ts`](base/util.ts.md#interface-FactoryErrorCode)

<a id="interface-FactoryErrorDetail"></a>

**`FactoryErrorDetail`** · `packages/agent-factory/src/core.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/base/util.ts`](base/util.ts.md#interface-FactoryErrorDetail)

<a id="interface-OrchestratorView"></a>

**`OrchestratorView`** · `packages/agent-factory/src/core.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/answers.ts`](answers.ts.md#interface-OrchestratorView)

<a id="interface-TaskActionName"></a>

**`TaskActionName`** · `packages/agent-factory/src/core.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/answers.ts`](answers.ts.md#interface-TaskActionName)

<a id="interface-TaskView"></a>

**`TaskView`** · `packages/agent-factory/src/core.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/answers.ts`](answers.ts.md#interface-TaskView)

<a id="interface-TimelineEntry"></a>

**`TimelineEntry`** · `packages/agent-factory/src/core.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/answers.ts`](answers.ts.md#interface-TimelineEntry)

<a id="interface-TimelineKind"></a>

**`TimelineKind`** · `packages/agent-factory/src/core.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/answers.ts`](answers.ts.md#interface-TimelineKind)
