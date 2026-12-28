// The service module of the Pi engine's sessions and the registry of its operation groups.
// - Registers the `SESSION_METHODS` of `../wire/operations.ts`
// - Operation group: one module under `service/` whose default export is an `OperationGroup`: the group's declaration
//   from `../wire/operations.ts` with the handlers of its methods. `OPERATION_GROUPS` holds one per declaration, in the
//   order they register
// - A group registers exactly the methods it declares (checked here): the client counts them as served
//   (`servedMethods`), and replaces a service lacking one once it is idle (contract `pi-engine-internals`)
// - `pi-bare` declares the union of the groups' capabilities: the built-in ones on the client, those plus a launch's
//   extra groups in the service's `harnesses`
// Registered by `main.ts`; the shared state behind the methods is `sessions.ts` and `turnControl.ts`.
import { SessionCatalogue } from "../catalogue";
import { PI_BARE_HARNESS } from "../definition";
import { copyEngineExtensions } from "../launch";
import { OPERATIONS, piBareCapabilities, SESSION_METHODS, type OperationDeclaration } from "../wire/operations";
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
import moveSession from "./moveSession";
import rename from "./rename";
import resourceUsage from "./resourceUsage";
import runUsage from "./runUsage";
import search from "./search";
import sendOnce from "./sendOnce";
import type { ServiceApi, ServiceModule } from "./server";
import sessionDeletion from "./sessionDeletion";
import setAgent from "./setAgent";
import stepHooks from "./stepHooks";
import { Sessions } from "./sessions";
import structuredOutput from "./structuredOutput";
import toolHooks from "./toolHooks";
import toolLimit from "./toolLimit";
import visibility from "./visibility";
import turnControl, { TurnControl } from "./turnControl";

/** What an operation group gets inside the service: the service and the state the groups share. */
export type GroupContext = {
  service: ServiceApi;
  sessions: Sessions;
  turnControl: TurnControl;
  models: ModelList;
};

export type OperationGroup = OperationDeclaration & {
  /** Registers each declared method exactly once. */
  register(context: GroupContext): void | Promise<void>;
};

const OPERATION_GROUPS: Readonly<Record<keyof typeof OPERATIONS, OperationGroup>> = {
  turnControl,
  sendOnce,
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
  structuredOutput,
  btw,
  toolHooks,
  toolLimit,
  visibility,
  modelRequests,
  resourceUsage,
  stepHooks,
};

/** The service module of the sessions, with the built-in operation groups and `extraGroups`. */
export function sessionMethods(extraGroups: readonly OperationGroup[] = []): ServiceModule {
  const groups = [...Object.values(OPERATION_GROUPS), ...extraGroups];
  const capabilities = piBareCapabilities(extraGroups);
  return async (service) => {
    await copyEngineExtensions(service.stateDir);
    const catalogue = await SessionCatalogue.open(service);
    const models = new ModelList(service);
    // A failure here reaches no one: whoever needs the models next asks again
    models.list().catch(() => {});
    service.onStop(() => models.close());
    const sessions = new Sessions(service, catalogue, models);

    service.registerMethod(SESSION_METHODS.harnesses, async () => [
      { id: PI_BARE_HARNESS, label: "Pi", capabilities, models: await models.list() },
    ]);
    service.registerMethod(SESSION_METHODS.createSession, (input) => sessions.createSession(input));
    service.registerMethod(SESSION_METHODS.getSession, (input) => sessions.getSession(input.id));
    service.registerMethod(SESSION_METHODS.list, (input) => sessions.list(input));
    service.registerMethod(SESSION_METHODS.transcript, (input) => sessions.transcript(input.id, input));
    service.registerMethod(SESSION_METHODS.currentCursor, (input) => service.currentCursor(input.id));

    const context: GroupContext = { service, sessions, turnControl: new TurnControl(service, sessions), models };
    for (const group of groups) await registerGroup(group, context);
    // Registered last, so it takes in what the sessions and groups still change while they stop.
    service.onStop(() => catalogue.close());
  };
}

/** Registers `group`, refusing a method it does not declare and one it declares but leaves out. */
async function registerGroup(group: OperationGroup, context: GroupContext): Promise<void> {
  const declared: string[] = Object.values(group.methods);
  const registered: string[] = [];
  const service: ServiceApi = {
    ...context.service,
    registerMethod: (method, handler) => {
      if (!declared.includes(method)) throw new Error(`An operation group registers ${method}, which it does not declare`);
      context.service.registerMethod(method, handler);
      registered.push(method);
    },
  };
  await group.register({ ...context, service });
  const unregistered = declared.filter((method) => !registered.includes(method));
  if (unregistered.length > 0) throw new Error(`An operation group declares ${unregistered.join(", ")} but does not register them`);
}
