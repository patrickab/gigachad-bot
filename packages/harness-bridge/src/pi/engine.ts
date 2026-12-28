// The `Engine` of the Pi engine, on one connection to the Pi service (`client.ts`).
// - Every operation of specifications 139 and 140 is delegated to a service method of a fixed name: the session
//   methods (`SESSION_METHODS`) and those of the operation groups, all declared with their input and output in `wire/operations.ts`
// - `capabilities` is the union of the built-in operation groups' declarations (`piBareCapabilities`); every
//   operation a group serves is called as it is, a method an older running service lacks rejects `outdated` there
//   (`client.ts`)
// - A listing's `skip` crosses the wire as the offset cursor the service pages by, so a running service from before
//   the option serves it too
// - `send` joins the text parts of the message into Pi's prompt and passes its image parts and output schema through
// - `events` of a session scope rejects `not_found` for an unknown session at its first `next()`; the service's event
//   log knows no sessions, so the check is a `getSession` made beside the subscription. Its iteration ends right after
//   the session's `session.deleted`, here, since the wire has no frame that ends one
// - Run hooks are this connection's (`runHooks.ts`): `createSession`'s `hooks`, `attachHooks`, ended by `close`;
//   they act through this engine's own operations
import {
  EngineError,
  type AgentDefinition,
  type Capability,
  type Checkpoint,
  type BtwResult,
  type HandoffResult,
  type CheckpointId,
  type ContextBreakdown,
  type ContextUsage,
  type Cursor,
  type DialogAnswer,
  type DialogRequest,
  type Engine,
  type EngineEvent,
  type Harness,
  type HarnessCommand,
  type ImageId,
  type InjectedContext,
  type InjectResult,
  type Json,
  type JsonSchema,
  type ModelId,
  type ModelRequest,
  type Page,
  type PageOptions,
  type PendingMessage,
  type ResourceUsage,
  type RunHooks,
  type SearchMatch,
  type SendOnceResult,
  type SessionId,
  type SessionSummary,
  type SessionVisibility,
  type ThinkingLevel,
  type TranscriptItem,
  type TurnId,
  type TurnResult,
  type TurnUsage,
  type UserContent,
} from "harness-bridge";

import type { ServiceClient } from "./client";
import { ConnectionRunHooks } from "./runHooks";
import {
  BTW_METHODS,
  CHECKPOINT_METHODS,
  COMMAND_METHODS,
  CONTEXT_USAGE_METHODS,
  DIALOG_METHODS,
  FORK_METHODS,
  IMAGE_METHODS,
  INJECTED_CONTEXT_METHODS,
  MARK_METHODS,
  MODEL_REQUEST_METHODS,
  MODEL_SWITCH_METHODS,
  MOVE_SESSION_METHODS,
  piBareCapabilities,
  RENAME_METHODS,
  RESOURCE_USAGE_METHODS,
  SEARCH_METHODS,
  SEND_ONCE_METHODS,
  SESSION_DELETION_METHODS,
  SESSION_METHODS,
  SET_AGENT_METHODS,
  STEP_HOOK_METHODS,
  TOOL_LIMIT_METHODS,
  VISIBILITY_METHODS,
  TURN_CONTROL_METHODS,
  type CreateSessionInput,
  type ListOptions,
  type SetAgentInput,
  type WireMessage,
} from "./wire/operations";
import type { ServiceMethod } from "./wire/protocol";

type SendInput = {
  message: UserContent[];
  delivery?: "send" | "steer" | "queue";
  outputSchema?: JsonSchema;
};

export class PiEngine implements Engine {
  readonly capabilities: ReadonlySet<Capability> = new Set(piBareCapabilities());
  private readonly runHooks: ConnectionRunHooks;

  constructor(private readonly connection: ServiceClient) {
    this.runHooks = new ConnectionRunHooks(this, connection);
  }

  events(scope: { session: SessionId } | { all: true }, from?: Cursor): AsyncIterable<EngineEvent> {
    const events = this.connection.events(scope, from);
    if (!("session" in scope)) return events;
    return endingAtDeletion(afterSessionCheck(events, this.getSession(scope.session)));
  }

  close(): Promise<void> {
    this.runHooks.close();
    return this.connection.close();
  }

  async harnesses(): Promise<Harness[]> {
    const harnesses = await this.connection.call(SESSION_METHODS.harnesses, null);
    return harnesses.map((harness) => ({ ...harness, capabilities: new Set(harness.capabilities) }));
  }

  createSession(input: CreateSessionInput & { hooks?: RunHooks }): Promise<SessionSummary> {
    const { hooks, ...session } = input;
    return this.runHooks.createHookedSession(hooks, (hookSetup) => {
      const method =
        session.visibility === "hidden"
          ? VISIBILITY_METHODS.createHiddenSession
          : createSessionMethod(session.agent, hookSetup.hasStepHook);
      return this.connection.call(method, { ...session, ...hookSetup });
    });
  }

  attachHooks(id: SessionId, hooks: RunHooks): Promise<void> {
    return this.runHooks.attach(id, hooks);
  }

  getSession(id: SessionId): Promise<SessionSummary> {
    return this.connection.call(SESSION_METHODS.getSession, { id });
  }

  list(opts: ListOptions = {}): Promise<Page<SessionSummary>> {
    const method = opts.visibility === undefined ? SESSION_METHODS.list : VISIBILITY_METHODS.listByVisibility;
    return this.connection.call(method, opts);
  }

  search(query: string, opts: { workspace?: string; sessions?: SessionId[]; limit?: number } = {}): Promise<SearchMatch[]> {
    return this.connection.call(SEARCH_METHODS.search, { query, ...opts });
  }

  archive(id: SessionId, archived: boolean): Promise<void> {
    return this.connection.call(MARK_METHODS.archive, { id, archived });
  }

  pin(id: SessionId, pinned: boolean): Promise<void> {
    return this.connection.call(MARK_METHODS.pin, { id, pinned });
  }

  setVisibility(id: SessionId, visibility: SessionVisibility): Promise<void> {
    return this.connection.call(VISIBILITY_METHODS.setVisibility, { id, visibility });
  }

  rename(id: SessionId, title: string): Promise<void> {
    return this.connection.call(RENAME_METHODS.rename, { id, title });
  }

  async send(id: SessionId, { message, delivery, outputSchema }: SendInput): Promise<TurnId> {
    return this.connection.call(TURN_CONTROL_METHODS.send, { id, ...wireMessageOf(message), delivery, outputSchema });
  }

  async sendOnce(id: SessionId, { message, key }: { message: UserContent[]; key: string }): Promise<SendOnceResult> {
    return this.connection.call(SEND_ONCE_METHODS.sendOnce, { id, ...wireMessageOf(message), key });
  }

  sentTurn(id: SessionId, key: string): Promise<TurnId | null> {
    return this.connection.call(SEND_ONCE_METHODS.sentTurn, { id, key });
  }

  async btw(id: SessionId, input: { message: UserContent[]; outputSchema?: JsonSchema }): Promise<BtwResult> {
    const { message, outputSchema } = input;
    return this.connection.call(BTW_METHODS.btw, { id, ...wireMessageOf(message), outputSchema });
  }

  async handoff(id: SessionId, input: { schema: JsonSchema; message?: UserContent[] }): Promise<HandoffResult> {
    const message = input.message ?? [{ type: "text", text: HANDOFF_REQUEST }];
    const result = await this.btw(id, { message, outputSchema: input.schema });
    if (result.status === "failed") return result;
    // A completed answer to a schema always holds its value.
    return { status: "completed", output: result.output as Json, usage: result.usage };
  }

  interrupt(id: SessionId): Promise<void> {
    return this.connection.call(TURN_CONTROL_METHODS.interrupt, { id });
  }

  awaitTurn(turn: TurnId): Promise<TurnResult> {
    return this.connection.call(TURN_CONTROL_METHODS.awaitTurn, { turn });
  }

  sessionUsage(id: SessionId): Promise<TurnUsage> {
    return this.connection.call(TURN_CONTROL_METHODS.sessionUsage, { id });
  }

  async transcript(id: SessionId, opts: PageOptions = {}): Promise<Page<TranscriptItem>> {
    return this.connection.call(SESSION_METHODS.transcript, { id, ...wirePageOf(opts) });
  }

  async modelRequests(id: SessionId, opts: PageOptions = {}): Promise<Page<ModelRequest>> {
    return this.connection.call(MODEL_REQUEST_METHODS.modelRequests, { id, ...wirePageOf(opts) });
  }

  resourceUsage(id: SessionId): Promise<ResourceUsage | null> {
    return this.connection.call(RESOURCE_USAGE_METHODS.resourceUsage, { id });
  }

  image(id: ImageId): Promise<Uint8Array> {
    return this.connection.call(IMAGE_METHODS.image, { id });
  }

  contextUsage(id: SessionId): Promise<ContextUsage> {
    return this.connection.call(CONTEXT_USAGE_METHODS.contextUsage, { id });
  }

  checkpoints(id: SessionId): Promise<Checkpoint[]> {
    return this.connection.call(CHECKPOINT_METHODS.checkpoints, { id });
  }

  rewind(id: SessionId, checkpoint: CheckpointId, opts: { restoreFiles?: boolean } = {}): Promise<void> {
    return this.connection.call(CHECKPOINT_METHODS.rewind, { id, checkpoint, ...opts });
  }

  fork(id: SessionId, checkpoint?: CheckpointId, opts: { visibility?: SessionVisibility } = {}): Promise<SessionSummary> {
    const method = opts.visibility === "hidden" ? VISIBILITY_METHODS.forkHidden : FORK_METHODS.fork;
    return this.connection.call(method, { id, checkpoint, ...opts });
  }

  setModel(id: SessionId, input: { model?: ModelId; thinking?: ThinkingLevel }): Promise<SessionSummary> {
    return this.connection.call(MODEL_SWITCH_METHODS.setModel, { id, ...input });
  }

  commands(id: SessionId): Promise<HarnessCommand[]> {
    return this.connection.call(COMMAND_METHODS.commands, { id });
  }

  runCommand(id: SessionId, input: { name: string; args?: string }): Promise<TurnId | null> {
    return this.connection.call(COMMAND_METHODS.runCommand, { id, ...input });
  }

  pendingDialogs(id: SessionId): Promise<DialogRequest[]> {
    return this.connection.call(DIALOG_METHODS.pendingDialogs, { id });
  }

  answerDialog(requestId: string, answer: DialogAnswer): Promise<void> {
    return this.connection.call(DIALOG_METHODS.answerDialog, { requestId, answer });
  }

  deleteSession(id: SessionId): Promise<void> {
    return this.connection.call(SESSION_DELETION_METHODS.deleteSession, { id });
  }

  requireDeletable(id: SessionId): Promise<void> {
    return this.connection.call(SESSION_DELETION_METHODS.requireDeletable, { id });
  }

  pendingMessages(id: SessionId): Promise<PendingMessage[]> {
    return this.connection.call(TURN_CONTROL_METHODS.pendingMessages, { id });
  }

  takeBackPending(id: SessionId, message: string): Promise<UserContent[]> {
    return this.connection.call(TURN_CONTROL_METHODS.takeBackPending, { id, message });
  }

  steerPending(id: SessionId, message: string): Promise<void> {
    return this.connection.call(TURN_CONTROL_METHODS.steerPending, { id, message });
  }

  removeTurn(
    id: SessionId,
    turn: TurnId,
    opts: { dryRun?: boolean; restoreFiles?: boolean } = {},
  ): Promise<TurnId[]> {
    return this.connection.call(CHECKPOINT_METHODS.removeTurn, { id, turn, ...opts });
  }

  contextBreakdown(id: SessionId): Promise<ContextBreakdown> {
    return this.connection.call(CONTEXT_USAGE_METHODS.contextBreakdown, { id });
  }

  setAgent(id: SessionId, agent: AgentDefinition): Promise<void> {
    const method = setAgentMethod(agent);
    return this.connection.call(method, { id, agent });
  }

  moveSession(id: SessionId, workspace: string, opts: { readOnly?: boolean } = {}): Promise<SessionSummary> {
    const method = opts.readOnly === true ? MOVE_SESSION_METHODS.moveSessionReadOnly : MOVE_SESSION_METHODS.moveSession;
    return this.connection.call(method, { id, workspace });
  }

  injectContext(id: SessionId, input: InjectedContext): Promise<InjectResult> {
    const { key } = input;
    if (key === undefined) return this.connection.call(INJECTED_CONTEXT_METHODS.injectContext, { id, ...input });
    return this.connection.call(INJECTED_CONTEXT_METHODS.injectContextOnce, { id, ...input, key });
  }
}

/** A method of its own for what an older service would ignore, so it rejects `outdated` instead. */
function createSessionMethod(agent: AgentDefinition, hasStepHook: boolean): ServiceMethod<CreateSessionInput, SessionSummary> {
  if (hasConnectorServer(agent)) return SET_AGENT_METHODS.createSessionWithConnectors;
  if (hasServerToolList(agent)) return TOOL_LIMIT_METHODS.createSessionWithServerTools;
  if (hasStepHook) return STEP_HOOK_METHODS.createSession;
  return agent.toolLimit === undefined ? SESSION_METHODS.createSession : TOOL_LIMIT_METHODS.createSession;
}

function setAgentMethod(agent: AgentDefinition): ServiceMethod<SetAgentInput, void> {
  if (hasConnectorServer(agent)) return SET_AGENT_METHODS.setAgentWithConnectors;
  if (hasServerToolList(agent)) return TOOL_LIMIT_METHODS.setAgentWithServerTools;
  return agent.toolLimit === undefined ? SET_AGENT_METHODS.setAgent : TOOL_LIMIT_METHODS.setAgent;
}

function hasConnectorServer(agent: AgentDefinition): boolean {
  return agent.mcpServers.some((server) => server.signIn !== undefined || server.isOnDemand === true);
}

function hasServerToolList(agent: AgentDefinition): boolean {
  return agent.mcpServers.some((server) => server.tools !== undefined);
}

const HANDOFF_REQUEST =
  "Hand off your work now: the complete result of your last task, for a reader who has not seen this conversation.";

/** The page as the service takes it: `skip` as the cursor it stands for. */
function wirePageOf({ skip, ...page }: PageOptions): { cursor?: Cursor; limit?: number } {
  if (skip === undefined) return page;
  const isCount = Number.isInteger(skip) && skip >= 0;
  if (!isCount || page.cursor !== undefined) {
    throw new EngineError("invalid_input", `A page takes a cursor or a skip of 0 or more, got skip ${skip} and cursor ${page.cursor}`);
  }
  return { ...page, cursor: String(skip) as Cursor };
}

/** A message's texts, one per line, and its images; `invalid_input` for one that holds neither. */
function wireMessageOf(message: UserContent[]): WireMessage {
  const images = message.filter((part) => part.type === "image");
  const text = message.flatMap((part) => (part.type === "text" ? [part.text] : [])).join("\n");
  if (text === "" && images.length === 0) throw new EngineError("invalid_input", "The message holds no text");
  return { text, images };
}

/** `events` of one session, done right after its `session.deleted`. */
function endingAtDeletion(events: AsyncIterable<EngineEvent>): AsyncIterable<EngineEvent> {
  return {
    [Symbol.asyncIterator]: () => {
      const iterator = events[Symbol.asyncIterator]();
      let isDeleted = false;
      const end = async (): Promise<IteratorResult<EngineEvent>> => {
        await iterator.return?.();
        return { done: true, value: undefined };
      };
      return {
        next: async () => {
          if (isDeleted) return end();
          const step = await iterator.next();
          isDeleted = !step.done && step.value.type === "session.deleted";
          return step;
        },
        return: end,
      };
    },
  };
}

/**
 * `events`, whose first `next()` rejects `not_found` when `sessionCheck` does; the check delays no event's
 * subscription. Any other failure of the check is the connection's, which the iteration reports itself (done after
 * `close`, `unavailable` for a lost connection).
 */
function afterSessionCheck(events: AsyncIterable<EngineEvent>, sessionCheck: Promise<unknown>): AsyncIterable<EngineEvent> {
  const failure = sessionCheck.then(
    () => null,
    (error: unknown) => (error instanceof EngineError && error.code === "not_found" ? error : null),
  );
  return {
    [Symbol.asyncIterator]: () => {
      const iterator = events[Symbol.asyncIterator]();
      let isChecked = false;
      const end = async (): Promise<IteratorResult<EngineEvent>> =>
        (await iterator.return?.()) ?? { done: true, value: undefined };
      return {
        next: async () => {
          if (!isChecked) {
            const error = await failure;
            isChecked = true;
            if (error !== null) {
              await end();
              throw error;
            }
          }
          return iterator.next();
        },
        return: end,
      };
    },
  };
}
