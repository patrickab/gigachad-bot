// The operations a Pi service answers, declared once for both sides: per operation group its service methods, each with
// its input and output type, and the capabilities `pi-bare` has because of it.
// - The client's call (`client.ts`) and the service's registration (`service/server.ts`) take their types from the
//   method, so a side that was not adapted to a changed shape is a type error. Such a change raises `PROTOCOL_VERSION`
//   (`protocol.ts`), since a running service may still answer the old shape
// - A group's handlers are the module of the same name under `service/`, a missing one is a type error; that every
//   declared method gets a handler is checked when the service registers the group (`service/sessionMethods.ts`)
// - A group may declare no method: its capabilities then cover what other operations serve
// - A method of its own exists for what an older service would ignore as an unknown field, so that one rejects
//   `outdated` instead: `STEP_HOOK_METHODS.createSession`, `TOOL_LIMIT_METHODS`, `moveSessionReadOnly`,
//   `injectContextOnce`, `SEND_ONCE_METHODS`, the `WithConnectors` pair of `SET_AGENT_METHODS`, `VISIBILITY_METHODS`
// - The inputs and outputs are those of the `Engine` operation of the same name unless noted
// Loaded into every program that connects: imports nothing of the service.
import type {
  AgentDefinition,
  BtwResult,
  Capability,
  Checkpoint,
  CheckpointId,
  ContextBreakdown,
  ContextUsage,
  Cursor,
  DialogAnswer,
  DialogRequest,
  Harness,
  HarnessCommand,
  HarnessId,
  ImageId,
  InjectedContext,
  InjectResult,
  JsonSchema,
  ModelId,
  ModelRequest,
  Page,
  PendingMessage,
  ResourceUsage,
  RunStep,
  SearchMatch,
  SendOnceResult,
  SessionId,
  SessionSummary,
  SessionVisibility,
  StepDecision,
  ThinkingLevel,
  ToolCallRequest,
  ToolDecision,
  TranscriptItem,
  TurnId,
  TurnResult,
  TurnUsage,
  UserContent,
} from "harness-bridge";

import { serviceMethod, type ServiceMethod } from "./protocol";

export type SessionInput = { id: SessionId };

/** A page of a session's list, by the offset cursor the service pages by. */
export type SessionPageInput = { id: SessionId; cursor?: Cursor; limit?: number };

/** A harness as it crosses the wire: its capabilities as an array. */
export type WireHarness = Omit<Harness, "capabilities"> & { capabilities: Capability[] };

/** What a session with a `beforeTool` hook is created with. */
export type ToolGate = { alsoTools: string[] };

export type CreateSessionInput = {
  agent: AgentDefinition;
  harness: HarnessId;
  model: ModelId;
  thinking?: ThinkingLevel;
  workspace: string;
  title?: string;
  /** The gate of a session created with `beforeTool`; absent for an ungated one. */
  toolGate?: ToolGate;
  /** Set for a session created with `afterStep`. */
  hasStepHook?: boolean;
  visibility?: SessionVisibility;
};

export type ListOptions = { workspace?: string; archived?: boolean; pinned?: boolean; visibility?: SessionVisibility; cursor?: Cursor; limit?: number };

/** What the sessions themselves answer, in no operation group. */
export const SESSION_METHODS = {
  harnesses: serviceMethod<null, WireHarness[]>("pi.harnesses"),
  createSession: serviceMethod<CreateSessionInput, SessionSummary>("sessions.create"),
  getSession: serviceMethod<SessionInput, SessionSummary>("sessions.get"),
  list: serviceMethod<ListOptions, Page<SessionSummary>>("sessions.list"),
  transcript: serviceMethod<SessionPageInput, Page<TranscriptItem>>("sessions.transcript"),
  /** The position of now in the session's events, for the run hooks; no `Engine` operation offers it. */
  currentCursor: serviceMethod<SessionInput, Cursor>("sessions.currentCursor"),
};

export type WireImage = Extract<UserContent, { type: "image" }>;

/** A message as it crosses the wire: its text parts joined, its image parts as they are. */
export type WireMessage = { text: string; images: WireImage[] };

export type Delivery = "send" | "steer" | "queue";

export type SendInput = WireMessage & { id: SessionId; delivery?: Delivery; outputSchema?: JsonSchema };

/** `message`: the id of a pending message. */
export type PendingInput = { id: SessionId; message: string };

export const TURN_CONTROL_METHODS = {
  send: serviceMethod<SendInput, TurnId>("turns.send"),
  awaitTurn: serviceMethod<{ turn: TurnId }, TurnResult>("turns.await"),
  sessionUsage: serviceMethod<SessionInput, TurnUsage>("turns.sessionUsage"),
  interrupt: serviceMethod<SessionInput, void>("turns.interrupt"),
  pendingMessages: serviceMethod<SessionInput, PendingMessage[]>("turns.pending"),
  takeBackPending: serviceMethod<PendingInput, UserContent[]>("turns.takeBackPending"),
  steerPending: serviceMethod<PendingInput, void>("turns.steerPending"),
};

/** `key`: the caller's own id of the message, unique in the session. */
export const SEND_ONCE_METHODS = {
  sendOnce: serviceMethod<WireMessage & { id: SessionId; key: string }, SendOnceResult>("turns.sendOnce"),
  sentTurn: serviceMethod<{ id: SessionId; key: string }, TurnId | null>("turns.sentTurn"),
};

export const DIALOG_METHODS = {
  pendingDialogs: serviceMethod<SessionInput, DialogRequest[]>("dialogs.pending"),
  answerDialog: serviceMethod<{ requestId: string; answer: DialogAnswer }, void>("dialogs.answer"),
};

export type RunCommandInput = { id: SessionId; name: string; args?: string };

export const COMMAND_METHODS = {
  commands: serviceMethod<SessionInput, HarnessCommand[]>("commands.list"),
  runCommand: serviceMethod<RunCommandInput, TurnId | null>("commands.run"),
};

export type SetModelInput = { id: SessionId; model?: ModelId; thinking?: ThinkingLevel };

export const MODEL_SWITCH_METHODS = {
  setModel: serviceMethod<SetModelInput, SessionSummary>("sessions.setModel"),
};

export const CONTEXT_USAGE_METHODS = {
  contextUsage: serviceMethod<SessionInput, ContextUsage>("context.usage"),
  contextBreakdown: serviceMethod<SessionInput, ContextBreakdown>("context.breakdown"),
};

/** The `Engine` operation `injectContext`, without and with a `key`. */
export const INJECTED_CONTEXT_METHODS = {
  injectContext: serviceMethod<SessionInput & InjectedContext, InjectResult>("context.inject"),
  injectContextOnce: serviceMethod<SessionInput & InjectedContext & { key: string }, InjectResult>("context.injectOnce"),
};

export type SetAgentInput = { id: SessionId; agent: AgentDefinition };

/**
 * The `WithConnectors` pair is `createSession` and `setAgent` of a definition with an `McpServer` that has `signIn` or
 * `isOnDemand`, whatever else it holds; inputs and outputs as without one.
 */
export const SET_AGENT_METHODS = {
  setAgent: serviceMethod<SetAgentInput, void>("sessions.setAgent"),
  createSessionWithConnectors: serviceMethod<CreateSessionInput, SessionSummary>("sessions.createWithConnectors"),
  setAgentWithConnectors: serviceMethod<SetAgentInput, void>("sessions.setAgentWithConnectors"),
};

/**
 * `createSession` and `setAgent` of a definition that limits tools; inputs and outputs as without a limit. The
 * `WithServerTools` pair is for one with an MCP server listing `tools`, with or without a `toolLimit`.
 */
export const TOOL_LIMIT_METHODS = {
  createSession: serviceMethod<CreateSessionInput, SessionSummary>("sessions.createWithToolLimit"),
  setAgent: serviceMethod<SetAgentInput, void>("sessions.setAgentWithToolLimit"),
  createSessionWithServerTools: serviceMethod<CreateSessionInput, SessionSummary>("sessions.createWithServerTools"),
  setAgentWithServerTools: serviceMethod<SetAgentInput, void>("sessions.setAgentWithServerTools"),
};

export type MoveSessionInput = { id: SessionId; workspace: string };

/** The `Engine` operation `moveSession`, without and with `readOnly`. */
export const MOVE_SESSION_METHODS = {
  moveSession: serviceMethod<MoveSessionInput, SessionSummary>("sessions.moveSession"),
  moveSessionReadOnly: serviceMethod<MoveSessionInput, SessionSummary>("sessions.moveSessionReadOnly"),
};

export const IMAGE_METHODS = {
  image: serviceMethod<{ id: ImageId }, Uint8Array>("sessions.image"),
};

/** Closes the session's Pi process when no turn runs; only tests call it. */
export const LIFECYCLE_METHODS = {
  closeIdleProcess: serviceMethod<SessionInput, void>("lifecycle.closeIdleProcess"),
};

/** `after`: the version of the last answer the caller read; without it the call answers at once. */
export type RunUsageQuery = { id: SessionId; after?: string };

/** The latest usage update of a session's turns. */
export type RunUsageReport = { turn: TurnId; run: TurnUsage; context: ContextUsage };

export type RunUsagePoll = {
  version: string;
  /** `null` until a turn of the session made an update in this service. */
  report: RunUsageReport | null;
  isTurnRunning: boolean;
};

/** Long-polled for the `onUsage` hook. */
export const RUN_USAGE_METHODS = {
  next: serviceMethod<RunUsageQuery, RunUsagePoll>("runUsage.next"),
};

export const MARK_METHODS = {
  archive: serviceMethod<{ id: SessionId; archived: boolean }, void>("sessions.archive"),
  pin: serviceMethod<{ id: SessionId; pinned: boolean }, void>("sessions.pin"),
};

/**
 * `createSession` and `fork` of a hidden session and `list` with `visibility`, whatever else they are given; inputs and
 * outputs as without it.
 */
export const VISIBILITY_METHODS = {
  setVisibility: serviceMethod<{ id: SessionId; visibility: SessionVisibility }, void>("sessions.setVisibility"),
  createHiddenSession: serviceMethod<CreateSessionInput, SessionSummary>("sessions.createHidden"),
  forkHidden: serviceMethod<ForkInput, SessionSummary>("sessions.forkHidden"),
  listByVisibility: serviceMethod<ListOptions, Page<SessionSummary>>("sessions.listByVisibility"),
};

export const RENAME_METHODS = {
  rename: serviceMethod<{ id: SessionId; title: string }, void>("sessions.rename"),
};

export type SearchInput = { query: string; workspace?: string; sessions?: SessionId[]; limit?: number };

export const SEARCH_METHODS = {
  search: serviceMethod<SearchInput, SearchMatch[]>("sessions.search"),
};

export type RewindInput = { id: SessionId; checkpoint: CheckpointId; restoreFiles?: boolean };

export type RemoveTurnInput = { id: SessionId; turn: TurnId; dryRun?: boolean; restoreFiles?: boolean };

export const CHECKPOINT_METHODS = {
  checkpoints: serviceMethod<SessionInput, Checkpoint[]>("checkpoints.list"),
  rewind: serviceMethod<RewindInput, void>("checkpoints.rewind"),
  removeTurn: serviceMethod<RemoveTurnInput, TurnId[]>("checkpoints.removeTurn"),
};

/** Without `checkpoint` the fork is of the whole session. */
export type ForkInput = { id: SessionId; checkpoint?: CheckpointId; visibility?: SessionVisibility };

export const FORK_METHODS = {
  fork: serviceMethod<ForkInput, SessionSummary>("sessions.fork"),
};

export const SESSION_DELETION_METHODS = {
  deleteSession: serviceMethod<SessionInput, void>("sessions.delete"),
  requireDeletable: serviceMethod<SessionInput, void>("sessions.requireDeletable"),
};

export type BtwInput = WireMessage & { id: SessionId; outputSchema?: JsonSchema };

export const BTW_METHODS = {
  btw: serviceMethod<BtwInput, BtwResult>("sessions.btw"),
};

/** `deciding`: the request ids of the asks the caller is deciding now, which it is not offered again. */
export type NextAskInput = { id: SessionId; deciding: string[] };

/** A call waiting for its decision. */
export type ToolCallAsk = { requestId: string; call: ToolCallRequest };

/** What `runHooks.ts` calls for `beforeTool`; `nextCall` answers `null` when no call came within the long poll. */
export const TOOL_HOOK_METHODS = {
  isGated: serviceMethod<SessionInput, boolean>("toolHooks.isGated"),
  nextCall: serviceMethod<NextAskInput, ToolCallAsk | null>("toolHooks.next"),
  decide: serviceMethod<{ requestId: string; decision: ToolDecision }, void>("toolHooks.decide"),
};

/** A step waiting for its decision. */
export type StepAsk = { requestId: string; step: RunStep };

/** What `runHooks.ts` calls for `afterStep`; `nextStep` answers `null` when no step came within the long poll. */
export const STEP_HOOK_METHODS = {
  createSession: serviceMethod<CreateSessionInput, SessionSummary>("stepHooks.createSession"),
  isHooked: serviceMethod<SessionInput, boolean>("stepHooks.isHooked"),
  nextStep: serviceMethod<NextAskInput, StepAsk | null>("stepHooks.next"),
  decide: serviceMethod<{ requestId: string; decision: StepDecision }, void>("stepHooks.decide"),
};

export const MODEL_REQUEST_METHODS = {
  modelRequests: serviceMethod<SessionPageInput, Page<ModelRequest>>("sessions.modelRequests"),
};

export const RESOURCE_USAGE_METHODS = {
  resourceUsage: serviceMethod<SessionInput, ResourceUsage | null>("sessions.resourceUsage"),
};

export type OperationDeclaration = {
  /** What `pi-bare` declares because of this group. */
  capabilities: readonly Capability[];
  /** The service methods the group answers. */
  methods: Readonly<Record<string, ServiceMethod<never, unknown>>>;
};

/** The built-in operation groups. */
export const OPERATIONS = {
  turnControl: { capabilities: ["steer", "queue"], methods: TURN_CONTROL_METHODS },
  sendOnce: { capabilities: [], methods: SEND_ONCE_METHODS },
  liveProgress: { capabilities: ["liveProgress"], methods: {} },
  dialogs: { capabilities: ["dialogs", "statusItems"], methods: DIALOG_METHODS },
  commands: { capabilities: ["commands"], methods: COMMAND_METHODS },
  modelSwitch: { capabilities: ["modelSwitch"], methods: MODEL_SWITCH_METHODS },
  contextUsage: { capabilities: ["contextUsage"], methods: CONTEXT_USAGE_METHODS },
  contextEdits: { capabilities: ["contextFold", "contextPrune"], methods: {} },
  injectedContext: { capabilities: ["injectContext", "idleContext"], methods: INJECTED_CONTEXT_METHODS },
  setAgent: { capabilities: [], methods: SET_AGENT_METHODS },
  moveSession: { capabilities: [], methods: MOVE_SESSION_METHODS },
  images: { capabilities: ["images"], methods: IMAGE_METHODS },
  lifecycle: { capabilities: [], methods: LIFECYCLE_METHODS },
  runUsage: { capabilities: [], methods: RUN_USAGE_METHODS },
  marks: { capabilities: ["archive", "pin"], methods: MARK_METHODS },
  visibility: { capabilities: ["visibility"], methods: VISIBILITY_METHODS },
  rename: { capabilities: ["rename"], methods: RENAME_METHODS },
  search: { capabilities: ["search"], methods: SEARCH_METHODS },
  checkpoints: { capabilities: ["checkpoints"], methods: CHECKPOINT_METHODS },
  fork: { capabilities: ["fork"], methods: FORK_METHODS },
  sessionDeletion: { capabilities: ["delete"], methods: SESSION_DELETION_METHODS },
  structuredOutput: { capabilities: ["structuredOutput"], methods: {} },
  btw: { capabilities: ["btw", "handoff"], methods: BTW_METHODS },
  toolHooks: { capabilities: ["toolHooks"], methods: TOOL_HOOK_METHODS },
  toolLimit: { capabilities: ["toolLimit"], methods: TOOL_LIMIT_METHODS },
  modelRequests: { capabilities: ["modelRequests"], methods: MODEL_REQUEST_METHODS },
  resourceUsage: { capabilities: ["resourceUsage"], methods: RESOURCE_USAGE_METHODS },
  stepHooks: { capabilities: ["stepHooks"], methods: STEP_HOOK_METHODS },
} satisfies Record<string, OperationDeclaration>;

/** The capabilities of `pi-bare` with the built-in groups and `extraGroups`. */
export function piBareCapabilities(extraGroups: readonly OperationDeclaration[] = []): Capability[] {
  return [...new Set([...Object.values(OPERATIONS), ...extraGroups].flatMap((group) => group.capabilities))];
}

/** Every method a service with the built-in groups and `extraGroups` answers, besides the core ones. */
export function servedMethods(extraGroups: readonly OperationDeclaration[] = []): string[] {
  const groups: OperationDeclaration[] = [...Object.values(OPERATIONS), ...extraGroups];
  return [SESSION_METHODS, ...groups.map((group) => group.methods)].flatMap((methods) => Object.values(methods));
}

/** The result of a turn without an end that no process runs any more. */
export const TURN_LEFT_WITHOUT_END: TurnResult = {
  status: "failed",
  reason: "error",
  message: "The turn ended without a result: its Pi process is gone",
};
