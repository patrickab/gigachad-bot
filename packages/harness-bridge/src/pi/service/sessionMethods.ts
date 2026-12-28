// Registers the methods of the Pi sessions and of every operation group with the service.
import { SessionCatalogue } from "../catalogue";
import { PI_BARE_HARNESS } from "../definition";
import { copyEngineExtensions } from "../launch";
import { OPERATIONS, piBareCapabilities, SESSION_METHODS, type OperationDeclaration } from "../wire/operations";
import btw from "./btw";
import checkpoints from "./checkpoints";
import commands from "./commands";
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
import toolHooks from "./toolHooks";
import toolLimit from "./toolLimit";
import visibility from "./visibility";
import turnControl, { TurnControl } from "./turnControl";

/** What an operation group works with inside the service. */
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

type GroupName = keyof typeof OPERATIONS;
type GroupWithoutMethods = {
  [Name in GroupName]: keyof (typeof OPERATIONS)[Name]["methods"] extends never ? Name : never;
}[GroupName];

/** A group without a method is listed only when it does something inside the service. */
const OPERATION_GROUPS: Readonly<
  Record<Exclude<GroupName, GroupWithoutMethods>, OperationGroup> & Partial<Record<GroupWithoutMethods, OperationGroup>>
> = {
  turnControl,
  sendOnce,
  liveProgress,
  dialogs,
  commands,
  modelSwitch,
  contextUsage,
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
    models.list().catch((error: unknown) => console.error("The models could not be loaded at the service's start:", error));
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
    // Registered last, so it takes in what the sessions and groups still change while they stop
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
