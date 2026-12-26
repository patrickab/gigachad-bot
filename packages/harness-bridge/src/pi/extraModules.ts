// Loads the extra modules a launch names (`ServiceLaunch.extraModules`; only tests name any): the service registers what
// they hold, and the client counts the methods their operation groups declare as served.
// Used by `client.ts` and `service/main.ts`. Takes only types from `service/`, so a client that loads this file loads
// none of the service.
import type { ServiceModule } from "./service/server";
import type { OperationGroup } from "./service/sessionMethods";

/** The service modules and operation groups of a launch's extra modules. */
export type ExtraModules = { modules: ServiceModule[]; groups: OperationGroup[] };

/** Loads extra modules by absolute path: a default export function is a service module, an object an operation group. */
export async function loadExtraModules(paths: readonly string[]): Promise<ExtraModules> {
  const extras: ExtraModules = { modules: [], groups: [] };
  for (const path of paths) {
    const loaded = ((await import(path)) as { default?: unknown }).default;
    if (typeof loaded === "function") extras.modules.push(loaded as ServiceModule);
    else if (isOperationGroup(loaded)) extras.groups.push(loaded);
    else throw new Error(`Extra module ${path} exports neither a service module nor an operation group by default`);
  }
  return extras;
}

function isOperationGroup(value: unknown): value is OperationGroup {
  if (typeof value !== "object" || value === null) return false;
  const group = value as Partial<OperationGroup>;
  const hasMethods = typeof group.methods === "object" && group.methods !== null;
  return Array.isArray(group.capabilities) && hasMethods && typeof group.register === "function";
}
