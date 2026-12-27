/**
 * The complete action table `ACTIONS` with its types, and `callAction` typed by it, which `core.ts` publishes. It loads
 * every namespace of the one list (`action-loading.ts`) before it is ready, so whoever imports it reads the table at once.
 * - Only `action-loading.ts` and tests import an `actions-*.ts` module; no namespace imports this module on load
 */
import { callAction as callLoadedAction, NAMESPACE_LOADERS, type CallOptions } from "./action-loading.ts";
import type { AnyAction, Namespace } from "./action.ts";
import type { LookedItems, Notice } from "../notify/notify.ts";

export type { CallOptions } from "./action-loading.ts";

type LoadedNamespace = Awaited<ReturnType<(typeof NAMESPACE_LOADERS)[number]["load"]>>;

export const NAMESPACES: readonly LoadedNamespace[] = await Promise.all(NAMESPACE_LOADERS.map(({ load }) => load()));

/** The notices of each namespace's items in `looked` (by namespace name), in the namespaces' order. */
export function namespaceNotices(looked: LookedItems): Notice[] {
  const notices: Notice[] = [];
  for (const namespace of NAMESPACES) if (namespace.notices !== undefined) notices.push(...namespace.notices(looked[namespace.name] ?? []));
  return notices;
}

type ActionsOf<Item> = Item extends Namespace<infer Actions> ? Actions : never;
type NamespaceActions = ActionsOf<LoadedNamespace>;

/** The name of an action of a namespace in `NAMESPACES`. */
export type ActionName = NamespaceActions extends infer Actions ? (Actions extends unknown ? keyof Actions & string : never) : never;

type ActionNamed<N extends ActionName> = NamespaceActions extends infer Actions ? (Actions extends Record<N, infer Named> ? Named : never) : never;

/** What the action `N` answers. */
export type ActionResult<N extends ActionName> = Awaited<ReturnType<ActionNamed<N>["run"]>>;

/** Every namespace's actions, in the namespaces' order. Two namespaces naming one action fail on load. */
export const ACTIONS = Object.freeze(
  NAMESPACES.reduce<Record<string, AnyAction>>((actions, { actions: declared }) => {
    for (const [name, declaredAction] of Object.entries<AnyAction>(declared)) {
      if (Object.hasOwn(actions, name)) throw new Error(`two namespaces register the action ${name}`);
      actions[name] = declaredAction;
    }
    return actions;
  }, {}),
) as Readonly<Record<ActionName, AnyAction>>;

/** Runs the action `name` with `params` (`CallOptions`). Resolves with plain JSON, rejects with a `FactoryError`. */
export async function callAction<N extends ActionName>(name: N, params?: unknown, options?: CallOptions): Promise<ActionResult<N>>;
export async function callAction(name: string, params?: unknown, options?: CallOptions): Promise<unknown>;
export async function callAction(name: string, params: unknown, options?: CallOptions): Promise<unknown> {
  return callLoadedAction(name, params, options);
}
