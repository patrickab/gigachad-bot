// The service module of the Pi engine's sessions and the registry of its operation groups.
// - Registers the `SESSION_METHODS` of `protocol.ts`; their inputs and outputs are those of the `Engine` operation of
//   the same name, except: `harnesses` sends each harness's capabilities as an array (no `Set` crosses the wire) and
//   `createSession` takes no hooks (they are the client's, `runHooks.ts`). `currentCursor` is no `Engine` operation:
//   it answers the run hooks where the session's events stand now
// - Operation group: one module under `service/` whose default export is an `OperationGroup`; it names its methods,
//   registers their handlers and declares the capabilities `pi-bare` has because of it. `OPERATION_GROUPS` lists each
//   once. A group may name no method: its capabilities then cover what other operations serve
//   (`structuredOutput`, `contextEdits`)
// - A group registers exactly the methods it names (checked here): the client counts them as served
//   (`servedMethods`), and replaces a service lacking one once it is idle (contract `pi-engine-internals`)
// - `pi-bare` declares the union of the groups' capabilities: the built-in ones on the client (`PI_BARE_CAPABILITIES`),
//   those plus a launch's extra groups in the service's `harnesses`
// Registered by `main.ts`; the shared state behind the methods is `sessions.ts` and `turnControl.ts`.
import type { Capability, Cursor, Harness, SessionId } from "harness-bridge";

import { SessionCatalogue } from "../catalogue";
import { PI_BARE_HARNESS } from "../definition";
import { copyEngineExtensions } from "../launch";
import btw from "./btw";
import checkpoints from "./checkpoints";
import commands from "./commands";
import contextEdits from "./contextEdits";
import contextUsage from "./contextUsage";
import dialogs from "./dialogs";
import fork from "./fork";
import images from "./images";
import injectedContext from "./injectedContext";
import lifecycle from "./lifecycle";
import marks from "./marks";
import modelRequests from "./modelRequests";
import { ModelList } from "./models";
import liveProgress from "./liveProgress";
import modelSwitch from "./modelSwitch";
import { SESSION_METHODS } from "./protocol";
import moveSession from "./moveSession";
import rename from "./rename";
import resourceUsage from "./resourceUsage";
import runUsage from "./runUsage";
import search from "./search";
import type { ServiceApi, ServiceModule } from "./server";
import sessionDeletion from "./sessionDeletion";
import setAgent from "./setAgent";
import stepHooks from "./stepHooks";
import { Sessions, type CreateSessionInput, type ListOptions } from "./sessions";
import structuredOutput from "./structuredOutput";
import toolHooks from "./toolHooks";
import toolLimit from "./toolLimit";
import turnControl, { TurnControl } from "./turnControl";
import usageMeters from "./usageMeters";

/** What an operation group gets inside the service: the service and the state the groups share. */
export type GroupContext = {
  service: ServiceApi;
  sessions: Sessions;
  turnControl: TurnControl;
  models: ModelList;
};

export type OperationGroup = {
  /** What `pi-bare` declares because of this group. */
  capabilities: readonly Capability[];
  /** The service methods `register` registers, each exactly once. */
  methods: readonly string[];
  register(context: GroupContext): void | Promise<void>;
};

const OPERATION_GROUPS: readonly OperationGroup[] = [
  turnControl,
  liveProgress,
  dialogs,
  commands,
  modelSwitch,
  contextUsage,
  contextEdits,
  injectedContext,
  setAgent,
  moveSession,
  images,
  lifecycle,
  runUsage,
  marks,
  rename,
  search,
  checkpoints,
  fork,
  sessionDeletion,
  usageMeters,
  structuredOutput,
  btw,
  toolHooks,
  toolLimit,
  modelRequests,
  resourceUsage,
  stepHooks,
];

/** The capabilities of `pi-bare` as the built-in operation groups declare them. */
export const PI_BARE_CAPABILITIES: readonly Capability[] = capabilitiesOf(OPERATION_GROUPS);

/** A harness as it crosses the wire: its capabilities as an array. */
export type WireHarness = Omit<Harness, "capabilities"> & { capabilities: Capability[] };

/** The service modules and operation groups of a launch's extra modules. */
export type ExtraModules = { modules: ServiceModule[]; groups: OperationGroup[] };

/** Every method a service with the built-in groups and `extraGroups` answers, besides the core ones. */
export function servedMethods(extraGroups: readonly OperationGroup[] = []): string[] {
  const groupMethods = [...OPERATION_GROUPS, ...extraGroups].flatMap((group) => group.methods);
  return [...Object.values(SESSION_METHODS), ...groupMethods];
}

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

/** The service module of the sessions, with the built-in operation groups and `extraGroups`. */
export function sessionMethods(extraGroups: readonly OperationGroup[] = []): ServiceModule {
  const groups = [...OPERATION_GROUPS, ...extraGroups];
  const capabilities = capabilitiesOf(groups);
  return async (service) => {
    await copyEngineExtensions(service.stateDir);
    const catalogue = await SessionCatalogue.open({ agentDir: service.agentDir, stateDir: service.stateDir });
    const models = new ModelList(service);
    const sessions = new Sessions(service, catalogue, models);

    service.registerMethod(SESSION_METHODS.harnesses, async (): Promise<WireHarness[]> => [
      { id: PI_BARE_HARNESS, label: "Pi", capabilities, models: await models.list() },
    ]);
    service.registerMethod(SESSION_METHODS.createSession, (input: CreateSessionInput) => sessions.createSession(input));
    service.registerMethod(SESSION_METHODS.getSession, (input: { id: SessionId }) => sessions.getSession(input.id));
    service.registerMethod(SESSION_METHODS.list, (input: ListOptions) => sessions.list(input));
    service.registerMethod(
      SESSION_METHODS.transcript,
      (input: { id: SessionId; cursor?: Cursor; limit?: number }) => sessions.transcript(input.id, input),
    );
    service.registerMethod(SESSION_METHODS.currentCursor, (input: { id: SessionId }) => service.currentCursor(input.id));

    const context: GroupContext = { service, sessions, turnControl: new TurnControl(service, sessions), models };
    for (const group of groups) await registerGroup(group, context);
    // Registered last, so it takes in what the sessions and groups still change while they stop.
    service.onStop(() => catalogue.close());
  };
}

/** Registers `group`, refusing a method it does not name and one it names but leaves out. */
async function registerGroup(group: OperationGroup, context: GroupContext): Promise<void> {
  const registered: string[] = [];
  const service: ServiceApi = {
    ...context.service,
    registerMethod: (name, handler) => {
      if (!group.methods.includes(name)) throw new Error(`An operation group registers ${name}, which it does not name`);
      context.service.registerMethod(name, handler);
      registered.push(name);
    },
  };
  await group.register({ ...context, service });
  const unregistered = group.methods.filter((method) => !registered.includes(method));
  if (unregistered.length > 0) throw new Error(`An operation group names ${unregistered.join(", ")} but does not register them`);
}

function capabilitiesOf(groups: readonly OperationGroup[]): Capability[] {
  return [...new Set(groups.flatMap((group) => group.capabilities))];
}

function isOperationGroup(value: unknown): value is OperationGroup {
  if (typeof value !== "object" || value === null) return false;
  const group = value as Partial<OperationGroup>;
  return Array.isArray(group.capabilities) && Array.isArray(group.methods) && typeof group.register === "function";
}
