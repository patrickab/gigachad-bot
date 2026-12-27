/**
 * The factory core, the one module clients import: `ACTIONS` and `callAction`, plain JSON in and out. Both live with
 * the namespace modules (`actions/namespaces.ts`); this module publishes them and the types clients read.
 * - Importing it loads every action; `cli.ts` takes `callAction` from `actions/action-loading.ts`, which loads the called one's
 * - Imports resolve from the checkout's `node_modules`
 */
export { ACTIONS, callAction, type ActionName, type ActionResult, type CallOptions } from "./actions/namespaces.ts";
export { FactoryError, type FactoryErrorCode, type FactoryErrorDetail } from "./base/util.ts";
export type { ActionSpec } from "./actions/action.ts";
export type { OrchestratorView, TaskActionName, TaskView, TimelineEntry, TimelineKind } from "./answers.ts";
